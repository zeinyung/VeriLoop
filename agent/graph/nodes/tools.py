"""ToolNode 执行层及结果汇总，保留重复调用保护和完整的调用结果配对。"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.messages.tool import ToolCall as MessageToolCall
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError

from agent.context.archive import OutputArchive, sanitize_output
from agent.context.budget import estimate_tokens
from agent.context.tokenizer import official_counter
from agent.errors import ToolError
from agent.graph.nodes.approval import (
    required_tool_call_id,
    submission_batch_error,
    submission_blocks_tools,
)
from agent.graph.nodes.common import Deps
from agent.graph.nodes.recovery import record_tool_batch, terminal_reason
from agent.graph.state import AgentState, note
from agent.graph.verification import (
    READ_EVIDENCE_TOOLS,
    collect_submission_candidate,
    workspace_locked_tools,
)
from agent.llm.deepseek_client import DeepSeekClient
from agent.observability.events import EventType
from agent.observability.tracing import redact
from agent.tool_failures import (
    attempt_digest,
    guard_key,
    legacy_failure,
    make_failure,
    strategy_scope,
)
from agent.tools.filesystem import file_intent
from agent.tools.knowledge import submission_already_recorded
from agent.types import Recoverability, RecoveryWindow, ToolFailure, ToolResult
from agent.utils import fingerprint, truncate

MAX_REPEATED_CALL = 2
_FILE_WRITES = {"write_file", "edit_file", "append_file"}
_INTENT_TOOLS = _FILE_WRITES | {
    "submit_result",
    "remember",
    "run_command",
    "run_python",
    "run_tests",
}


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

    def _intent_history(
        self,
        call: MessageToolCall,
    ) -> tuple[dict | None, dict | None]:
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
                if record.get("call_id") != required_tool_call_id(call) or record.get("key") != key:
                    continue
                if record.get("phase") == "pre":
                    pre, post = record, None
                elif record.get("phase") == "post":
                    post = record
        return pre, post

    def _can_replay_submission(self, message: AIMessage, state: AgentState) -> bool:
        if (
            state.get("submission_accepted", False)
            or state.get("finished", False)
            or state.get("submission") is not None
            or self.d.ctx.scratch.get("submitted") is None
            or self.d.ctx.scratch.get("submission_accepted")
            or len(message.tool_calls) != 1
            or message.tool_calls[0]["name"] != "submit_result"
        ):
            return False
        call = message.tool_calls[0]
        pre, post = self._intent_history(call)
        return post is not None or (
            pre is not None
            and submission_already_recorded(self.d.ctx, state.get("submission"), call["args"])
        )

    def _intent_base(self, call: MessageToolCall) -> dict[str, Any]:
        key = hashlib.sha256(fingerprint(call["name"], call["args"]).encode()).hexdigest()
        return {
            "run_id": self.d.ctx.run_id,
            "call_id": required_tool_call_id(call),
            "tool": call["name"],
            "key": key,
        }

    def _intent_phase(self, call: MessageToolCall) -> str:
        path = self._intent_path()
        if not path.exists():
            return "none"
        key = hashlib.sha256(fingerprint(call["name"], call["args"]).encode()).hexdigest()
        phase = "none"
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("key") == key and record.get("phase") in {"pre", "post"}:
                    phase = record["phase"]
        return phase

    def _context_token(self, call: MessageToolCall, state: AgentState) -> str:
        tool = call["name"]
        if tool in _FILE_WRITES:
            path = call["args"].get("path")
            try:
                before = (
                    self._file_state(self.d.ctx.workspace.resolve(path)) if path else (None, None)
                )
            except (OSError, ToolError, ValueError):
                before = (None, None)
            return f"file:{before[0]}:{before[1]}:{self._intent_phase(call)}"
        if tool in {
            "run_tests",
            "run_python",
            "run_command",
            "list_dir",
            "read_file",
            "find_files",
            "grep",
        }:
            return f"workspace:{state.get('workspace_version', 0)}"
        if tool in {"search_knowledge", "recall"}:
            return "knowledge"
        return "intent" if tool in {"remember", "submit_result"} else "default"

    @staticmethod
    def _strategy_scope(state: AgentState) -> str:
        plan = state.get("plan")
        step = plan.current if plan else None
        return strategy_scope(
            plan.revision if plan else 0,
            step.id if step else None,
            state.get("recovery_epoch", 0),
        )

    @staticmethod
    def _file_state(target: Path) -> tuple[str | None, int | None]:
        if not target.exists():
            return None, None
        return hashlib.sha256(target.read_bytes()).hexdigest(), target.stat().st_size

    def _unstructured_failure(self, call: MessageToolCall, message: str) -> ToolFailure:
        if call["name"] not in self.d.tool_names:
            return make_failure(
                "unknown_tool",
                "change_approach",
                "tool_node",
                stable_fields={"tool": call["name"]},
                execution_attempted=False,
            )
        try:
            spec = self.d.registry.get(call["name"])
            spec.args_model(**call["args"])
        except ValidationError as exc:
            issues = [
                {"location": list(error["loc"]), "type": error["type"]} for error in exc.errors()
            ]
            return make_failure(
                "invalid_arguments",
                "change_arguments",
                "tool_node",
                stable_fields={"tool": call["name"], "issues": issues},
                execution_attempted=False,
            )
        return legacy_failure(message, tool=call["name"])

    def _recover_intent(
        self,
        call: MessageToolCall,
        state: AgentState,
    ) -> tuple[ToolResult | None, bool]:
        """Return a recovered result, or whether an executable pre-record exists."""
        tool = call["name"]
        call_id = required_tool_call_id(call)
        if tool not in _INTENT_TOOLS:
            return None, False
        base = self._intent_base(call)
        pre, post = self._intent_history(call)
        if post is not None:
            if tool in _FILE_WRITES and pre is not None:
                effect = pre["effect"]
                target = self.d.ctx.workspace.resolve(effect["path"])
                current = self._file_state(target)
                after = (effect["expected_after_digest"], effect["expected_after_length"])
                if current != after:
                    confirmation = interrupt(
                        {
                            "kind": "unknown_side_effect",
                            "call_id": call_id,
                            "tool": tool,
                            "reason": "file changed after recorded execution",
                        }
                    )
                    reason = (
                        "unknown_side_effect acknowledged; no automatic retry"
                        if isinstance(confirmation, dict)
                        and confirmation.get("acknowledged") is True
                        else "unknown_side_effect requires human confirmation"
                    )
                    return self._refused(call, reason), False
            result = ToolResult.model_validate(post["result"])
            result.metadata = {**result.metadata, "execution_attempted": False}
            return result, False
        if pre is not None:
            if tool in _FILE_WRITES:
                effect = pre["effect"]
                target = self.d.ctx.workspace.resolve(effect["path"])
                current = self._file_state(target)
                after = (effect["expected_after_digest"], effect["expected_after_length"])
                before = (effect["before_digest"], effect["before_length"])
                if current == after:
                    result = ToolResult(
                        call_id=call_id,
                        tool=tool,
                        ok=True,
                        content=f"{tool} already applied; recovered from intent log",
                        metadata={"execution_attempted": False},
                    )
                    self._append_intent({**base, "phase": "post", "result": result.model_dump()})
                    return result, False
                if current == before:
                    return None, True
            elif tool == "submit_result" and submission_already_recorded(
                self.d.ctx,
                state.get("submission"),
                call["args"],
            ):
                result = ToolResult(
                    call_id=call_id,
                    tool=tool,
                    ok=True,
                    content="candidate already recorded; recovered from intent log",
                    metadata={"execution_attempted": False},
                )
                self._append_intent({**base, "phase": "post", "result": result.model_dump()})
                return result, False
            elif tool == "submit_result":
                return None, True  # only replaces a graph/scratch candidate
            confirmation = interrupt(
                {
                    "kind": "unknown_side_effect",
                    "call_id": call_id,
                    "tool": tool,
                    "reason": "execution started but no durable result was recorded",
                }
            )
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

    def __call__(self, state: AgentState, runtime: Runtime | None = None) -> AgentState:
        if not self.d.ctx.run_id:
            # Direct graph/node callers predate run-scoped archives. State is the
            # authority; Agent.run already supplies the same identity to both.
            self.d.ctx.run_id = state["run_id"]
        self.d.ctx.scratch["context_sources"] = dict(state.get("context_sources", {}))
        message = state["messages"][-1]
        if not isinstance(message, AIMessage):
            raise TypeError("the tools node requires an AIMessage")
        reason = terminal_reason(state, self.d.settings, check_iterations=False)
        if reason is not None:
            return self._batch_refusal(
                message,
                reason,
                error_type="terminal_refusal",
                reason_code="run_already_terminal",
            )
        if submission_blocks_tools(state, self.d.ctx.scratch.get("submitted")):
            try:
                replay = self._can_replay_submission(message, state)
            except OSError as exc:
                return self._batch_refusal(
                    message,
                    f"submission intent log unavailable: {exc}",
                    error_type="intent_log_unavailable",
                    reason_code="submission_replay",
                )
            if not replay:
                return self._batch_refusal(
                    message,
                    "tool calls are closed for the submitted result",
                    error_type="submission_closed",
                    reason_code="submitted_result",
                )
        batch_error = submission_batch_error(message.tool_calls)
        if batch_error is not None:
            return self._batch_refusal(
                message,
                batch_error,
                error_type="invalid_tool_batch",
                reason_code="submission_order",
            )
        attempts = dict(state.get("call_attempts", {}))
        messages: list[AnyMessage] = []
        results: list[ToolResult] = []
        text_count = estimate_tokens
        if (
            isinstance(self.d.llm, DeepSeekClient)
            and self.d.settings.context_counting == "official"
        ):
            text_count = official_counter(self.d.settings.context_tokenizer_dir).text_tokens
        archive = OutputArchive(self.d.settings, self.d.ctx.run_id, text_count)
        refusals = state.get("approval_refusals", {})
        window = state.get("recovery_window")
        if window is not None and not isinstance(window, RecoveryWindow):
            window = RecoveryWindow.model_validate(window)
        scope = self._strategy_scope(state)
        for call in message.tool_calls:
            call_id = required_tool_call_id(call)
            started = time.perf_counter()
            digest = attempt_digest(call["name"], call["args"])
            key = guard_key(scope, self._context_token(call, state), digest)
            attempts[key] = attempts.get(key, 0) + 1
            while len(attempts) > self.d.settings.max_call_attempt_scopes:
                attempts.pop(next(iter(attempts)))
            self.d.bus.emit(
                EventType.TOOL_CALLED,
                call_id=call_id,
                tool=call["name"],
                attempt_digest=digest,
            )
            if call_id in refusals:
                result = self._refused(
                    call,
                    refusals[call_id],
                    error_type="approval_denied",
                    recoverability="stop",
                )
            elif (
                window is not None
                and digest == window.baseline_attempt_digest
                and not window.allow_same_attempt
            ):
                result = self._refused(
                    call,
                    "The recovery decision requires a changed call or approach.",
                    error_type="recovery_constraint",
                    recoverability="change_arguments",
                )
            elif attempts[key] > MAX_REPEATED_CALL and call["name"] != "submit_result":
                error = (
                    f"You have already made this identical call to {call['name']} "
                    f"{attempts[key] - 1} times in this execution context. "
                    "Change the approach or explain what is blocking you."
                )
                self.d.bus.emit(EventType.WARNING, message=error)
                result = self._refused(
                    call,
                    error,
                    error_type="repeat_guard",
                    recoverability="change_approach",
                )
            else:
                try:
                    recovered, logged = self._recover_intent(call, state)
                except OSError as exc:
                    recovered, logged = (
                        self._refused(
                            call,
                            f"intent log unavailable: {exc}",
                            error_type="intent_log_unavailable",
                            recoverability="retry_same",
                            counts_toward_streak=True,
                        ),
                        False,
                    )
                if recovered is not None:
                    result = recovered
                else:
                    # 每个调用独立交给 ToolNode，绝不截掉模型返回的其余调用。
                    try:
                        output = self.node.invoke(
                            {"messages": [AIMessage(content="", tool_calls=[call])]},
                            runtime=runtime if runtime is not None else Runtime(),
                        )
                    finally:
                        watcher = self.d.ctx.scratch.get("workspace_watcher")
                        if watcher is not None:
                            change = watcher.scan(full=True)
                            if self.d.ctx.on_files_changed is not None:
                                self.d.ctx.on_files_changed(change)
                    tool_message = output["messages"][0]
                    artifact = tool_message.artifact
                    if isinstance(artifact, dict) and "ok" in artifact:
                        result = ToolResult.model_validate(
                            {
                                **artifact,
                                "call_id": call_id,
                                "tool": call["name"],
                            }
                        )
                    else:
                        content = str(tool_message.content)
                        result = ToolResult(
                            call_id=call_id,
                            tool=call["name"],
                            ok=tool_message.status != "error",
                            content=content if tool_message.status != "error" else "",
                            error=content if tool_message.status == "error" else None,
                            failure=(
                                self._unstructured_failure(call, content)
                                if tool_message.status == "error"
                                else None
                            ),
                        )
                    watcher = self.d.ctx.scratch.get("workspace_watcher")
                    if watcher is not None:
                        result.metadata = {
                            **result.metadata,
                            "workspace_version": watcher.workspace_version,
                            "workspace_digest": watcher.workspace_digest,
                        }
                    if logged:
                        try:
                            result = archive.store(result)
                            self._append_intent(
                                {
                                    **self._intent_base(call),
                                    "phase": "post",
                                    "result": result.model_dump(mode="json")
                                    if result.metadata.get("context_output")
                                    else sanitize_output(result.model_dump(mode="json")),
                                }
                            )
                        except OSError as exc:
                            result = self._refused(
                                call,
                                f"intent log unavailable after execution: {exc}",
                                error_type="intent_log_unavailable",
                                recoverability="retry_same",
                                counts_toward_streak=True,
                            )
            result = archive.store(result)
            result.duration_ms = int((time.perf_counter() - started) * 1000)
            if result.metadata.get("context_output"):
                reference = result.metadata["context_output"]
                catalog = self.d.ctx.scratch.setdefault("context_sources", {})
                catalog[reference["source_id"]] = reference
            results.append(result)
            # 注册表会返回 ok=False；明确同步到 ToolMessage.status，避免把失败当成功。
            messages.append(
                ToolMessage(
                    content=result.truncated(),
                    name=result.tool,
                    tool_call_id=result.call_id,
                    status="success" if result.ok else "error",
                    artifact=result.model_dump(),
                )
            )
            self.d.bus.emit(
                EventType.TOOL_RESULT,
                call_id=result.call_id,
                tool_call_id=result.call_id,
                tool=result.tool,
                ok=result.ok,
                duration_ms=result.duration_ms,
                exit_code=result.metadata.get("exit_code"),
                evidence_id=result.metadata.get("evidence_id"),
                error_type=result.failure.error_type if result.failure else None,
                failure_digest=result.failure.failure_digest if result.failure else None,
                recoverability=result.failure.recoverability if result.failure else None,
                execution_attempted=(
                    result.failure.execution_attempted if result.failure else None
                ),
                counts_toward_streak=(
                    result.failure.counts_toward_streak if result.failure else None
                ),
                preview=truncate(redact(result.content), 600) if result.ok else "",
            )
        return AgentState(
            messages=messages,
            last_results=results,
            context_sources=dict(self.d.ctx.scratch.get("context_sources", {})),
            call_attempts=attempts,
            seen_calls=state.get("seen_calls", {}),
        )

    def _batch_refusal(
        self,
        message: AIMessage,
        reason: str,
        *,
        error_type: str,
        reason_code: str,
    ) -> AgentState:
        """为已发出的每个调用生成失败结果，且不执行任何副作用。"""
        calls = list(message.tool_calls)
        results = [
            ToolResult(
                call_id=required_tool_call_id(call),
                tool=call["name"],
                ok=False,
                error=reason,
                failure=make_failure(
                    error_type,
                    "stop",
                    "tool_node",
                    stable_fields={"reason": reason_code},
                    execution_attempted=False,
                    counts_toward_streak=False,
                ),
            )
            for call in calls
        ]
        for call, result in zip(calls, results, strict=True):
            failure = result.failure
            assert failure is not None
            self.d.bus.emit(
                EventType.TOOL_CALLED,
                call_id=call["id"],
                tool=call["name"],
                attempt_digest=attempt_digest(call["name"], call["args"]),
            )
            self.d.bus.emit(
                EventType.TOOL_RESULT,
                call_id=result.call_id,
                tool_call_id=result.call_id,
                tool=result.tool,
                ok=False,
                duration_ms=0,
                exit_code=None,
                evidence_id=None,
                error_type=failure.error_type,
                failure_digest=failure.failure_digest,
                recoverability=failure.recoverability,
                execution_attempted=False,
                counts_toward_streak=False,
                preview="",
            )
        return AgentState(
            last_results=results,
            messages=[
                ToolMessage(
                    content=reason,
                    tool_call_id=result.call_id,
                    name=result.tool,
                    status="error",
                    artifact=result.model_dump(),
                )
                for result in results
            ],
        )

    @staticmethod
    def _refused(
        call: MessageToolCall,
        error: str,
        *,
        error_type: str = "execution_refused",
        recoverability: Recoverability = "change_approach",
        counts_toward_streak: bool = False,
    ) -> ToolResult:
        return ToolResult(
            call_id=required_tool_call_id(call),
            tool=call["name"],
            ok=False,
            error=error,
            failure=make_failure(
                error_type,
                recoverability,
                "tool_node",
                stable_fields={"tool": call["name"], "error_type": error_type},
                execution_attempted=False,
                counts_toward_streak=counts_toward_streak,
            ),
        )

    def collect_results(self, state: AgentState) -> AgentState:
        results = state.get("last_results", [])
        candidate = collect_submission_candidate(self.d.ctx, state)
        updates = AgentState(
            **candidate,
            history=note(
                state,
                "; ".join(
                    f"{r.tool} -> {'ok' if r.ok else 'error: ' + truncate(r.error or '', 120)}"
                    for r in results
                ),
            ),
        )
        updates["successful_reads"] = state.get("successful_reads", 0) + sum(
            result.ok and result.tool in READ_EVIDENCE_TOOLS for result in results
        )
        updates["successful_write_tool"] = state.get("successful_write_tool", False) or any(
            result.ok and result.tool in _FILE_WRITES for result in results
        )
        updates["code_tool_used"] = state.get("code_tool_used", False) or any(
            result.tool in {"run_command", "run_python", "run_tests", "remember"}
            for result in results
        )
        proposed = self.d.ctx.scratch.pop("proposed_checks", None)
        if proposed is not None:
            from agent.checks import ProposedCheck

            updates["proposed_checks"] = [ProposedCheck.model_validate(item) for item in proposed]
            updates["confirmed_checks"] = []
            updates["confirmed_checks_digest"] = None
        tracking = record_tool_batch(state, history_limit=self.d.settings.failure_history_limit)
        before = state.get("recovery_window")
        if before is not None and not isinstance(before, RecoveryWindow):
            before = RecoveryWindow.model_validate(before)
        after = tracking.get("recovery_window", before)
        if before is not None and after is None:
            self.d.bus.emit(
                EventType.RECOVERY_WINDOW,
                action="closed",
                recovery_epoch=before.recovery_epoch,
                reason="related tool succeeded",
            )
        elif after is not None and after.exhausted and not getattr(before, "exhausted", False):
            self.d.bus.emit(
                EventType.RECOVERY_WINDOW,
                action="exhausted",
                recovery_epoch=after.recovery_epoch,
                corrections_remaining=after.corrections_remaining,
                executions_remaining=after.executions_remaining,
            )
        elif (
            before is not None
            and after is not None
            and (
                after.corrections_remaining != before.corrections_remaining
                or after.executions_remaining != before.executions_remaining
            )
        ):
            self.d.bus.emit(
                EventType.RECOVERY_WINDOW,
                action="consumed",
                recovery_epoch=after.recovery_epoch,
                corrections_remaining=after.corrections_remaining,
                executions_remaining=after.executions_remaining,
            )
        updates.update(tracking)
        return updates
