"""工具风险分级与人工审批；本节点只作决策，不执行工具。"""

from __future__ import annotations

import time

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall as MessageToolCall
from langgraph.types import interrupt

from agent.graph.nodes.common import Deps
from agent.graph.nodes.recovery import terminal_reason
from agent.graph.state import AgentState
from agent.graph.strategy import CONTROL_TOOLS
from agent.graph.verification import scan_submission_workspace
from agent.observability.events import EventType
from agent.policy.approval import ApprovalRecord, binding, capture, current_policy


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


def prepare_approvals(
    message: AIMessage, deps: Deps, deadline: float | None
) -> list[ApprovalRecord]:
    """Freeze the interrupt order and conditions in the checkpoint preceding approval."""
    if submission_batch_error(message.tool_calls):
        return []
    policy = current_policy(deps.ctx)
    digest = None

    def workspace_digest() -> str:
        nonlocal digest
        if digest is None:
            digest = scan_submission_workspace(deps.ctx).snapshot.workspace_digest
        return digest

    return [
        capture(deps.ctx, call, policy, deadline, workspace_digest) for call in message.tool_calls
    ]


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
    records = [record.copy() for record in state.get("approval_batch", [])]
    # LangGraph resumes interrupts positionally. Never change their order or
    # reconstruct the original conditions from the filesystem during replay.
    if len(records) != len(message.tool_calls) or any(
        record["digest"] != binding(deps.ctx, call) or record["call_id"] != call["id"]
        for record, call in zip(records, message.tool_calls, strict=True)
    ):
        return AgentState(
            approval_batch=[],
            approval_refusals={
                required_tool_call_id(call): "approval snapshot missing or changed"
                for call in message.tool_calls
            },
        )
    previous = {m.tool_call_id for m in state["messages"][:-1] if isinstance(m, ToolMessage)}
    refusals: dict[str, str] = {}
    for call, record in zip(message.tool_calls, records, strict=True):
        call_id = required_tool_call_id(call)
        deadline = record["expires_at"]
        deps.bus.emit(
            EventType.RISK_DECISION,
            call_id=call_id,
            tool=call["name"],
            level=record["level"],
            reasons=record["reasons"],
        )
        if record["level"] == "deny":
            refusals[call_id] = "; ".join(record["reasons"])
        elif record["level"] == "approve":
            if call_id in previous:
                refusals[call_id] = "approval call ID already used"
                continue
            if deadline is None or time.time() >= deadline:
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
                level=record["level"],
                reasons=record["reasons"],
                expires_at=deadline,
            )
            decision = interrupt(
                {
                    "call_id": call_id,
                    "tool": call["name"],
                    "args": call["args"],
                    "risk": {"level": record["level"], "reasons": record["reasons"]},
                    "preview": record.get("preview", {}),
                    "expires_at": deadline,
                }
            )
            if (
                isinstance(decision, dict)
                and decision.get("approval_id", f"{deps.ctx.run_id}:{call_id}")
                != f"{deps.ctx.run_id}:{call_id}"
            ):
                refusals[call_id] = "approval response mismatched"
            elif not isinstance(decision, dict) or decision.get("approved") is not True:
                reason = (
                    decision.get("reason", "denied by reviewer")
                    if isinstance(decision, dict)
                    else "invalid approval response"
                )
                refusals[call_id] = str(reason)
            else:
                record["approved"] = True
            deps.bus.emit(
                EventType.APPROVAL_RESOLVED,
                call_id=call_id,
                tool=call["name"],
                decision="denied" if call_id in refusals else "approved",
                reason=refusals.get(call_id),
                expires_at=deadline,
            )
    return AgentState(approval_batch=records, approval_refusals=refusals)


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
