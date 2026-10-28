"""工具风险分级与人工审批；本节点只作决策，不执行工具。"""

from __future__ import annotations

import time
from dataclasses import replace

from langchain_core.messages import AIMessage
from langchain_core.messages.tool import ToolCall as MessageToolCall
from langgraph.types import interrupt

from agent.graph.nodes.common import Deps
from agent.graph.nodes.recovery import terminal_reason
from agent.graph.state import AgentState
from agent.memory.governance import run_governance, run_scope
from agent.observability.events import EventType
from agent.policy.risk import RiskPolicy, classify

_PREFERENCE_CHANGED = "user preference changed since tool call; request fresh approval"


def required_tool_call_id(call: MessageToolCall) -> str:
    """Return the protocol ID required to pair a tool call with its result."""
    call_id = call["id"]
    if not call_id:
        raise TypeError("tool call requires a non-empty matching call ID")
    return call_id


def _preference_subject(call: MessageToolCall) -> str | None:
    if call["name"] != "remember" or call["args"].get("kind") != "preference":
        return None
    return str(call["args"].get("subject") or "").strip() or None


def _active_preference_id(subject: str, deps: Deps) -> str | None:
    governed = run_governance(deps.ctx)
    return (
        governed.active_user_preference_id(scope=run_scope(deps.ctx), subject=subject)
        if governed is not None
        else None
    )


def preference_approval_targets(
    message: AIMessage, deps: Deps
) -> dict[str, str | None]:
    """Bind each preference call to the user record visible before the checkpoint."""
    targets: dict[str, str | None] = {}
    for call in message.tool_calls:
        subject = _preference_subject(call)
        if subject is not None:
            targets[required_tool_call_id(call)] = _active_preference_id(subject, deps)
    return targets


def preference_binding_error(
    call: MessageToolCall, state: AgentState, deps: Deps
) -> str | None:
    subject = _preference_subject(call)
    if subject is None:
        return None
    targets = state.get("preference_approval_targets", {})
    call_id = required_tool_call_id(call)
    if call_id not in targets:
        return "preference approval target missing from checkpoint"
    if _active_preference_id(subject, deps) != targets[call_id]:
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
        call_id = required_tool_call_id(call)
        binding_error = preference_binding_error(call, state, deps)
        if binding_error is not None:
            refusals[call_id] = binding_error
            deps.bus.emit(
                EventType.RISK_DECISION,
                call_id=call_id,
                tool=call["name"],
                level="deny",
                reasons=[binding_error],
            )
            if state.get("preference_approval_targets", {}).get(call_id) is not None:
                deps.bus.emit(
                    EventType.APPROVAL_RESOLVED,
                    call_id=call_id,
                    tool=call["name"],
                    decision="denied",
                    reason=binding_error,
                    expires_at=deadline,
                )
            continue
        call_policy = policy
        if _preference_subject(call) is not None:
            call_policy = replace(
                policy,
                overrides_user_preference=(
                    state["preference_approval_targets"][call_id] is not None
                ),
            )
        risk = classify(call["name"], call["args"], deps.ctx.workspace.root, call_policy)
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
    "preference_approval_targets",
    "required_tool_call_id",
]
