"""工具风险分级与人工审批；本节点只作决策，不执行工具。"""

from __future__ import annotations

import time

from langchain_core.messages import AIMessage
from langchain_core.messages.tool import ToolCall as MessageToolCall
from langgraph.types import interrupt

from agent.graph.nodes.common import Deps
from agent.graph.nodes.recovery import terminal_reason
from agent.graph.state import AgentState
from agent.graph.strategy import CONTROL_TOOLS
from agent.observability.events import EventType
from agent.policy.risk import RiskPolicy, classify


def required_tool_call_id(call: MessageToolCall) -> str:
    """Return the protocol ID required to pair a tool call with its result."""
    call_id = call["id"]
    if not call_id:
        raise TypeError("tool call requires a non-empty matching call ID")
    return call_id


def submission_batch_error(
    calls: list[MessageToolCall], *, planned_checks: bool = False
) -> str | None:
    if len(calls) > 1 and any(c["name"] in CONTROL_TOOLS for c in calls):
        return "control request must be the only tool call in a batch"
    if planned_checks and any(call["name"] == "propose_goal_checks" for call in calls):
        return "CheckPlanner proposes acceptance checks after submission"
    if len({required_tool_call_id(call) for call in calls}) != len(calls):
        return "duplicate tool call ID in batch"
    positions = [index for index, call in enumerate(calls) if call["name"] == "submit_result"]
    if len(positions) > 1:
        return "submit_result may appear only once in a tool batch"
    if positions and positions[0] != len(calls) - 1:
        return "submit_result must be the last tool call in a tool batch"
    return None


def submission_blocks_tools(state: AgentState, pending: object) -> bool:
    return state.get("submission") is not None or pending is not None


def approval(state: AgentState, deps: Deps) -> AgentState:
    """Classify calls and pause for consent; never invoke a tool here."""
    message = state["messages"][-1]
    if not isinstance(message, AIMessage):
        raise TypeError("approval requires an AIMessage")
    replay_shape = (
        not state.get("submission_accepted", False)
        and not state.get("finished", False)
        and state.get("submission") is None
        and deps.ctx.scratch.get("submitted") is not None
        and not deps.ctx.scratch.get("submission_accepted")
        and len(message.tool_calls) == 1
        and message.tool_calls[0]["name"] == "submit_result"
    )
    if submission_blocks_tools(state, deps.ctx.scratch.get("submitted")) and not replay_shape:
        return AgentState(
            approval_refusals={
                required_tool_call_id(call): "tool calls are closed for the submitted result"
                for call in message.tool_calls
            }
        )
    batch_error = submission_batch_error(
        message.tool_calls, planned_checks=bool(state.get("acceptance_criteria"))
    )
    if batch_error is not None:
        return AgentState(
            approval_refusals={
                required_tool_call_id(call): batch_error for call in message.tool_calls
            }
        )
    policy = RiskPolicy(
        timeout_threshold_s=deps.settings.shell_timeout,
        disk_quota_bytes=deps.settings.max_file_bytes,
        sensitive_files_masked=not bool(deps.ctx.workspace.sensitive_files()),
    )
    refusals: dict[str, str] = {}
    deadline = state.get("approval_deadline_at")
    for call in message.tool_calls:
        call_id = required_tool_call_id(call)
        risk = classify(call["name"], call["args"], deps.ctx.workspace.root, policy)
        deps.bus.emit(
            EventType.RISK_DECISION,
            call_id=call_id,
            tool=call["name"],
            level=risk.level,
            reasons=list(risk.reasons),
        )
        if risk.level == "deny":
            refusals[call_id] = "; ".join(risk.reasons)
        elif risk.level == "approve":
            if deadline is not None and time.time() >= deadline:
                refusals[call_id] = "approval expired"
                deps.bus.emit(
                    EventType.APPROVAL_RESOLVED,
                    call_id=call_id,
                    tool=call["name"],
                    decision="expired",
                    reason=refusals[call_id],
                    expires_at=deadline,
                )
                continue
            deps.bus.emit(
                EventType.APPROVAL_REQUESTED,
                call_id=call_id,
                tool=call["name"],
                level=risk.level,
                reasons=list(risk.reasons),
                expires_at=deadline,
            )
            decision = interrupt(
                {
                    "call_id": call_id,
                    "tool": call["name"],
                    "args": call["args"],
                    "risk": {"level": risk.level, "reasons": list(risk.reasons)},
                    "expires_at": deadline,
                }
            )
            if not isinstance(decision, dict) or decision.get("approved") is not True:
                reason = (
                    decision.get("reason", "denied by reviewer")
                    if isinstance(decision, dict)
                    else "invalid approval response"
                )
                refusals[call_id] = str(reason)
            deps.bus.emit(
                EventType.APPROVAL_RESOLVED,
                call_id=call_id,
                tool=call["name"],
                decision="denied" if call_id in refusals else "approved",
                reason=refusals.get(call_id),
                expires_at=deadline,
            )
    return AgentState(approval_refusals=refusals)


class ApprovalNode:
    """在硬终止状态前短路审批，其余调用交给审批策略。"""

    def __init__(self, deps: Deps) -> None:
        self.d = deps

    def __call__(self, state: AgentState) -> AgentState:
        if terminal_reason(state, self.d.settings, check_iterations=False):
            return AgentState(approval_refusals={})
        return approval(state, self.d)


__all__ = [
    "ApprovalNode",
    "approval",
    "required_tool_call_id",
    "submission_batch_error",
    "submission_blocks_tools",
]
