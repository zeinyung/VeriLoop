"""ToolNode 执行层及结果汇总，保留重复调用保护和完整的调用结果配对。"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from agent.graph.nodes.common import Deps, over_budget
from agent.graph.state import AgentState, note
from agent.graph.verification import collect_submission_candidate, workspace_locked_tools
from agent.observability.events import EventType
from agent.observability.tracing import redact
from agent.policy.risk import RiskPolicy, classify
from agent.types import ToolResult
from agent.utils import fingerprint, truncate

MAX_REPEATED_CALL = 2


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
        risk = classify(call["name"], call["args"], deps.ctx.workspace.root, policy)
        if risk.level == "deny":
            refusals[call["id"]] = "; ".join(risk.reasons)
        elif risk.level == "approve":
            if deadline is not None and time.time() >= deadline:
                refusals[call["id"]] = "approval expired"
                continue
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
    return AgentState(approval_refusals=refusals)


class ToolExecutionNode:
    """逐个调用标准 ToolNode，保证写文件、执行测试等有依赖的工具顺序执行。"""

    def __init__(self, deps: Deps) -> None:
        self.d = deps
        self.node = ToolNode(workspace_locked_tools(deps.tools, deps.ctx), handle_tool_errors=True)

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
            seen[key] = seen.get(key, 0) + 1
            self.d.bus.emit(
                EventType.TOOL_CALLED,
                call_id=call["id"],
                tool=call["name"],
                arguments=call["args"],
            )
            if call["id"] in refusals:
                result = self._refused(call, refusals[call["id"]])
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
                    result = ToolResult(
                        call_id=call["id"],
                        tool=call["name"],
                        ok=tool_message.status != "error",
                        content=str(tool_message.content) if tool_message.status != "error" else "",
                        error=str(tool_message.content) if tool_message.status == "error" else None,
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
