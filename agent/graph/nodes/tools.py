"""ToolNode 执行层及结果汇总，保留重复调用保护和完整的调用结果配对。"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from agent.errors import ToolError
from agent.graph.nodes.common import Deps, over_budget
from agent.graph.state import AgentState, note
from agent.graph.verification import collect_submission_candidate, workspace_locked_tools
from agent.memory.governance import run_governance, run_scope
from agent.observability.events import EventType
from agent.observability.tracing import redact
from agent.policy.risk import RiskPolicy, classify
from agent.tools.filesystem import file_intent
from agent.tools.knowledge import submission_already_recorded
from agent.types import ToolResult
from agent.utils import fingerprint, truncate

MAX_REPEATED_CALL = 2
_FILE_WRITES = {"write_file", "edit_file", "append_file"}
_INTENT_TOOLS = _FILE_WRITES | {
    "submit_result", "remember", "run_command", "run_python", "run_tests",
}
_PREFERENCE_CHANGED = "user preference changed since tool call; request fresh approval"


def _preference_subject(call: dict[str, Any]) -> str | None:
    if call["name"] != "remember" or call["args"].get("kind") != "preference":
        return None
    return str(call["args"].get("subject") or "").strip() or None


def _active_preference_id(subject: str, deps: Deps) -> str | None:
    governed = run_governance(deps.ctx)
    return (governed.active_user_preference_id(scope=run_scope(deps.ctx), subject=subject)
            if governed is not None else None)


def preference_approval_targets(message: AIMessage, deps: Deps) -> dict[str, str | None]:
    """Bind each preference call to the user record visible before the checkpoint."""
    return {call["id"]: _active_preference_id(subject, deps)
            for call in message.tool_calls
            if (subject := _preference_subject(call)) is not None}


def _preference_binding_error(call: dict[str, Any], state: AgentState, deps: Deps) -> str | None:
    subject = _preference_subject(call)
    if subject is None:
        return None
    targets = state.get("preference_approval_targets", {})
    if call["id"] not in targets:
        return "preference approval target missing from checkpoint"
    if _active_preference_id(subject, deps) != targets[call["id"]]:
        return _PREFERENCE_CHANGED
    return None


def approval(state: AgentState, deps: Deps) -> AgentState:
    """Classify calls and pause for consent; never invoke a tool here."""
    message = state["messages"][-1]
    if not isinstance(message, AIMessage):
        raise TypeError("approval requires an AIMessage")
    policy = RiskPolicy(
        timeout_threshold_s=deps.settings.shell_timeout,
        disk_quota_bytes=deps.settings.max_file_bytes,
        sensitive_files_masked=not bool(deps.ctx.workspace.sensitive_files()),
    )
    refusals: dict[str, str] = {}
    deadline = state.get("approval_deadline_at")
    for call in message.tool_calls:
        binding_error = _preference_binding_error(call, state, deps)
        if binding_error is not None:
            refusals[call["id"]] = binding_error
            deps.bus.emit(
                EventType.RISK_DECISION, call_id=call["id"], tool=call["name"],
                level="deny", reasons=[binding_error],
            )
            if state.get("preference_approval_targets", {}).get(call["id"]) is not None:
                deps.bus.emit(
                    EventType.APPROVAL_RESOLVED, call_id=call["id"],
                    tool=call["name"], decision="denied", reason=binding_error,
                    expires_at=deadline,
                )
            continue
        call_policy = policy
        if _preference_subject(call) is not None:
            call_policy = replace(policy, overrides_user_preference=(
                state["preference_approval_targets"][call["id"]] is not None
            ))
        risk = classify(call["name"], call["args"], deps.ctx.workspace.root, call_policy)
        deps.bus.emit(
            EventType.RISK_DECISION, call_id=call["id"], tool=call["name"],
            level=risk.level, reasons=list(risk.reasons),
        )
        if risk.level == "deny":
            refusals[call["id"]] = "; ".join(risk.reasons)
        elif risk.level == "approve":
            if deadline is not None and time.time() >= deadline:
                refusals[call["id"]] = "approval expired"
                deps.bus.emit(
                    EventType.APPROVAL_RESOLVED, call_id=call["id"],
                    tool=call["name"], decision="expired",
                    reason=refusals[call["id"]], expires_at=deadline,
                )
                continue
            deps.bus.emit(
                EventType.APPROVAL_REQUESTED, call_id=call["id"],
                tool=call["name"], level=risk.level,
                reasons=list(risk.reasons), expires_at=deadline,
            )
            decision = interrupt({
                "call_id": call["id"], "tool": call["name"], "args": call["args"],
                "risk": {"level": risk.level, "reasons": list(risk.reasons)},
                "expires_at": deadline,
            })
            if not isinstance(decision, dict) or decision.get("approved") is not True:
                reason = (
                    decision.get("reason", "denied by reviewer")
                    if isinstance(decision, dict) else "invalid approval response"
                )
                refusals[call["id"]] = str(reason)
            deps.bus.emit(
                EventType.APPROVAL_RESOLVED, call_id=call["id"],
                tool=call["name"],
                decision="denied" if call["id"] in refusals else "approved",
                reason=refusals.get(call["id"]), expires_at=deadline,
            )
    return AgentState(approval_refusals=refusals)


class ToolExecutionNode:
    """逐个调用标准 ToolNode，保证写文件、执行测试等有依赖的工具顺序执行。"""

    def __init__(self, deps: Deps) -> None:
        self.d = deps
        self.node = ToolNode(workspace_locked_tools(deps.tools, deps.ctx), handle_tool_errors=True)

    def _intent_path(self) -> Path:
        identity = f"{self.d.ctx.run_id}\0{self.d.ctx.workspace.root}"
        suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return self.d.settings.trace_dir / f"tool-intents-{suffix}.jsonl"

    def _append_intent(self, record: dict[str, Any]) -> None:
        path = self._intent_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _intent_history(self, call: dict[str, Any]) -> tuple[dict | None, dict | None]:
        path = self._intent_path()
        if not path.exists():
            return None, None
        key = hashlib.sha256(fingerprint(call["name"], call["args"]).encode()).hexdigest()
        pre = post = None
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # an interrupted final append is not a committed intent
                if record.get("call_id") != call["id"] or record.get("key") != key:
                    continue
                if record.get("phase") == "pre":
                    pre, post = record, None
                elif record.get("phase") == "post":
                    post = record
        return pre, post

    def _intent_base(self, call: dict[str, Any]) -> dict[str, Any]:
        key = hashlib.sha256(fingerprint(call["name"], call["args"]).encode()).hexdigest()
        return {"run_id": self.d.ctx.run_id, "call_id": call["id"],
                "tool": call["name"], "key": key}

    def _recover_intent(
        self, call: dict[str, Any], state: AgentState,
    ) -> tuple[ToolResult | None, bool]:
        """Return a recovered result, or whether an executable pre-record exists."""
        tool = call["name"]
        if tool not in _INTENT_TOOLS:
            return None, False
        base = self._intent_base(call)
        pre, post = self._intent_history(call)
        if post is not None:
            if tool in _FILE_WRITES and pre is not None:
                effect = pre["effect"]
                target = self.d.ctx.workspace.resolve(effect["path"])
                current = (
                    hashlib.sha256(target.read_bytes()).hexdigest(), target.stat().st_size
                ) if target.exists() else (None, None)
                after = (effect["expected_after_digest"], effect["expected_after_length"])
                if current != after:
                    confirmation = interrupt({
                        "kind": "unknown_side_effect", "call_id": call["id"], "tool": tool,
                        "reason": "file changed after recorded execution",
                    })
                    reason = (
                        "unknown_side_effect acknowledged; no automatic retry"
                        if isinstance(confirmation, dict)
                        and confirmation.get("acknowledged") is True
                        else "unknown_side_effect requires human confirmation"
                    )
                    return self._refused(call, reason), False
            return ToolResult.model_validate(post["result"]), False
        if pre is not None:
            if tool in _FILE_WRITES:
                effect = pre["effect"]
                target = self.d.ctx.workspace.resolve(effect["path"])
                current = (
                    hashlib.sha256(target.read_bytes()).hexdigest(), target.stat().st_size
                ) if target.exists() else (None, None)
                after = (effect["expected_after_digest"], effect["expected_after_length"])
                before = (effect["before_digest"], effect["before_length"])
                if current == after:
                    result = ToolResult(
                        call_id=call["id"], tool=tool, ok=True,
                        content=f"{tool} already applied; recovered from intent log",
                    )
                    self._append_intent({**base, "phase": "post", "result": result.model_dump()})
                    return result, False
                if current == before:
                    return None, True
            elif tool == "submit_result" and submission_already_recorded(
                self.d.ctx, state.get("submission"), call["args"],
            ):
                result = ToolResult(
                    call_id=call["id"], tool=tool, ok=True,
                    content="candidate already recorded; recovered from intent log",
                )
                self._append_intent({**base, "phase": "post", "result": result.model_dump()})
                return result, False
            elif tool == "submit_result":
                return None, True  # only replaces a graph/scratch candidate
            confirmation = interrupt({
                "kind": "unknown_side_effect", "call_id": call["id"], "tool": tool,
                "reason": "execution started but no durable result was recorded",
            })
            reason = (
                "unknown_side_effect acknowledged; no automatic retry"
                if isinstance(confirmation, dict) and confirmation.get("acknowledged") is True
                else "unknown_side_effect requires human confirmation"
            )
            result = self._refused(call, reason)
            self._append_intent({**base, "phase": "post", "result": result.model_dump()})
            return result, False
        effect = None
        if tool in _FILE_WRITES:
            try:
                effect = file_intent(self.d.ctx, tool, call["args"])
            except (KeyError, OSError, ToolError, ValueError):
                return None, False  # ordinary tool validation reports the error
        self._append_intent({**base, "phase": "pre", "effect": effect})
        return None, True

    def __call__(
        self, state: AgentState, runtime: Runtime | None = None
    ) -> AgentState:
        message = state["messages"][-1]
        if not isinstance(message, AIMessage):
            raise TypeError("the tools node requires an AIMessage")
        seen = dict(state.get("seen_calls", {}))
        messages: list[AnyMessage] = []
        results: list[ToolResult] = []
        reason = over_budget(state, self.d.settings, check_iterations=False)
        refusals = state.get("approval_refusals", {})
        for raw_call in message.tool_calls:
            call: dict[str, Any] = dict(raw_call)
            started = time.perf_counter()
            key = fingerprint(call["name"], call["args"])
            # A test rerun against changed files is a new attempt. Keep the
            # ordinary cumulative guard for writes and command tools.
            if call["name"] == "run_tests":
                key = f"{key}:workspace_version={state.get('workspace_version', 0)}"
            seen[key] = seen.get(key, 0) + 1
            self.d.bus.emit(
                EventType.TOOL_CALLED,
                call_id=call["id"],
                tool=call["name"],
                arguments=call["args"],
            )
            if call["id"] in refusals:
                result = self._refused(call, refusals[call["id"]])
            elif binding_error := _preference_binding_error(call, state, self.d):
                result = self._refused(call, binding_error)
            elif reason:
                result = self._refused(call, reason)
            elif seen[key] > MAX_REPEATED_CALL and call["name"] != "submit_result":
                error = (
                    f"You have already made this identical call to {call['name']} "
                    f"{seen[key] - 1} times. Change the approach or explain what is blocking you."
                )
                self.d.bus.emit(EventType.WARNING, message=error)
                result = self._refused(call, error)
            else:
                try:
                    recovered, logged = self._recover_intent(call, state)
                except OSError as exc:
                    recovered, logged = self._refused(call, f"intent log unavailable: {exc}"), False
                if recovered is not None:
                    result = recovered
                else:
                    # 每个调用独立交给 ToolNode，绝不截掉模型返回的其余调用。
                    try:
                        output = self.node.invoke(
                            {"messages": [AIMessage(content="", tool_calls=[raw_call])]},
                            runtime=runtime if runtime is not None else Runtime(),
                        )
                    finally:
                        watcher = self.d.ctx.scratch.get("workspace_watcher")
                        if watcher is not None:
                            change = watcher.scan()
                            if self.d.ctx.on_files_changed is not None:
                                self.d.ctx.on_files_changed(change)
                    tool_message = output["messages"][0]
                    artifact = tool_message.artifact
                    if isinstance(artifact, dict) and "ok" in artifact:
                        result = ToolResult.model_validate({
                            **artifact,
                            "call_id": call["id"],
                            "tool": call["name"],
                        })
                    else:
                        content = str(tool_message.content)
                        result = ToolResult(
                            call_id=call["id"], tool=call["name"],
                            ok=tool_message.status != "error",
                            content=content if tool_message.status != "error" else "",
                            error=content if tool_message.status == "error" else None,
                        )
                    if logged:
                        try:
                            self._append_intent({
                                **self._intent_base(call), "phase": "post",
                                "result": redact(result.model_dump(mode="json")),
                            })
                        except OSError as exc:
                            result = self._refused(
                                call, f"intent log unavailable after execution: {exc}",
                            )
            result.duration_ms = int((time.perf_counter() - started) * 1000)
            results.append(result)
            # 注册表会返回 ok=False；明确同步到 ToolMessage.status，避免把失败当成功。
            messages.append(ToolMessage(
                content=result.truncated(),
                name=result.tool,
                tool_call_id=result.call_id,
                status="success" if result.ok else "error",
                artifact=result.model_dump(),
            ))
            self.d.bus.emit(
                EventType.TOOL_RESULT,
                call_id=result.call_id,
                tool_call_id=result.call_id,
                tool=result.tool,
                ok=result.ok,
                duration_ms=result.duration_ms,
                exit_code=result.metadata.get("exit_code"),
                evidence_id=result.metadata.get("evidence_id"),
                preview=truncate(
                    redact(result.content if result.ok else (result.error or "")), 600,
                ),
            )
            if result.tool == "remember" and result.ok:
                self.d.bus.emit(EventType.MEMORY_WRITE, text=call["args"].get("text", ""))
        return AgentState(messages=messages, last_results=results, seen_calls=seen)

    @staticmethod
    def _refused(call: dict[str, Any], error: str) -> ToolResult:
        return ToolResult(
            call_id=call["id"], tool=call["name"], ok=False, error=error
        )

    def collect_results(self, state: AgentState) -> AgentState:
        results = state.get("last_results", [])
        candidate = collect_submission_candidate(self.d.ctx, state)
        return AgentState(
            **candidate,
            history=note(
                state,
                "; ".join(
                    f"{r.tool} -> {'ok' if r.ok else 'error: ' + truncate(r.error or '', 120)}"
                    for r in results
                ),
            ),
        )
