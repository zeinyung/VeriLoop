"""在图中流转的状态。

LangGraph 将同一个字典交给每个节点，并合并各节点的返回值，因此这里定义了
节点之间的完整契约。刻意保持扁平和朴素：它可以直接序列化进追踪记录，
而无法打印的状态也就无法调试。
"""

from __future__ import annotations

from typing import Annotated, Any, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from agent.checks import CheckOutcome, ProposedCheck, ReviewRecord
from agent.graph.replan_policy import ReplanTrigger
from agent.graph.strategy import ActiveStrategy, select_strategy
from agent.graph.verification_types import (
    CheckSpec,
    CompletionDecision,
    ProgressSignal,
    RecoveryDecision,
    VerificationResult,
)
from agent.policy.approval import ApprovalRecord
from agent.types import (
    FailureRecord,
    FailureStreak,
    Observation,
    Plan,
    RecoveryWindow,
    RetrievedChunk,
    RunStatus,
    ToolResult,
    Usage,
)


class ReplanSnapshot(TypedDict):
    """策略上一轮已消费的位置；不复用累计调用或无工具轮数字段。"""

    iteration: int
    step_id: str | None
    step_evidence_version: int
    evidence_count: int
    evidence_ids: list[str]
    workspace_version: int
    step_progress_version: int
    success_tool_seq: int
    stagnant_rounds: int


class CachedRecovery(TypedDict):
    decision: RecoveryDecision
    reason: str
    give_up_suggested: bool
    context_digest: NotRequired[str]
    judged_round: NotRequired[int]
    plan_request: NotRequired[dict[str, Any]]


class SelfTest(TypedDict):
    """Last snapshot credited for exploration, never a VerificationResult."""

    version: int
    digest: str
    passed: bool


class AgentState(TypedDict, total=False):
    run_id: str
    task: str

    # Ground 收集来源快照；模型边界复核后重建兼容文本和引用列表。
    context: str  # retrieved_chunks 的派生投影，不是来源有效性的依据。
    retrieved_chunks: list[RetrievedChunk]
    memories: str
    memory_fact_ids: list[str]
    context_resources: dict[str, Any]
    context_sources: dict[str, dict[str, Any]]
    context_state: dict[str, Any]
    citations: list[str]

    plan: Plan
    messages: Annotated[list[AnyMessage], add_messages]

    last_results: list[ToolResult]
    approval_batch: NotRequired[list[ApprovalRecord]]
    approval_refusals: dict[str, str]
    approval_deadline_at: float | None
    memory_event_ids: list[str]
    completion: CompletionDecision | None
    submission_accepted: bool
    submission_revalidation_pending: bool
    last_observation: Observation | None
    history: list[str]

    workspace_version: int
    workspace_digest: str
    initial_workspace_files: dict[str, str] | None
    workspace_files: dict[str, str]
    successful_reads: int
    successful_write_tool: bool
    code_tool_used: bool
    evidence: list[VerificationResult]
    evidence_version: int
    submission: dict[str, Any] | None
    required_checks: list[CheckSpec]
    trusted_run: dict[str, Any]
    active_strategy: ActiveStrategy
    strategy_switch_count: int
    strategy_reason: str
    pending_upgrade: str | None
    upgrade_request: dict[str, Any] | None
    last_upgrade_decision: dict[str, Any]
    step_request: dict[str, Any] | None
    step_review: dict[str, Any]
    review_feedback: str
    switch_announced: bool
    acceptance_criteria: dict[str, str]
    rejected_proposal: str | None
    proposal_feedback: str | None
    proposed_checks: list[ProposedCheck]
    confirmed_checks: list[ProposedCheck]
    confirmed_checks_digest: str | None
    review: ReviewRecord | None
    checklist_results: list[CheckOutcome]
    deadline_at: float | None

    replan_reasons: list[str]
    recovery_decision: RecoveryDecision | None
    recovery_judgements: list[str]
    progress: ProgressSignal
    self_test: SelfTest | None
    rejected_submission_version: int | None
    progress_read_fingerprints: list[str]
    progress_round: int
    progress_step_id: str | None
    progress_evidence_ids: list[str]
    progress_test_snapshots: dict[str, dict[str, list[str]]]
    diagnostic_signatures: list[str]
    consecutive_failures: dict[str, int]
    failure_history: list[FailureRecord]
    open_failures: dict[str, dict[str, Any]]
    exploration_facts: list[str]
    exploration_used: int
    verification_grace_round: int
    credited_self_test: bool
    failure_streaks: dict[str, FailureStreak]
    call_attempts: dict[str, int]
    recovery_scope_version: int
    recovery_epoch: int
    recovery_window: RecoveryWindow | None
    last_failure_signature: str
    step_progress_version: int
    files_changed_since_step: bool
    last_success_tool_seq: int
    digest_history: list[str]
    replan_snapshot: ReplanSnapshot | None
    recovery_trigger: ReplanTrigger | None
    recovery_results: list[ToolResult]
    recovery_cache: dict[str, CachedRecovery]
    recovery_reason: str
    give_up_suggested: bool
    no_progress_streak: int
    oscillation_streak: int
    terminal_round: int
    terminal_digest_count: int
    terminal_workspace_version: int
    tool_outcome_round: int
    program_stop_reason: str | None
    hard_deny: bool
    environment_error: str | None
    consecutive_ooms: int

    iterations: int
    replans: int
    idle_turns: int
    seen_calls: dict[str, int]

    usage: Usage
    status: RunStatus
    summary: str
    artifacts: list[str]
    error: str | None
    finished: bool
    run_ended: bool
    usage_receipt_count: int


def initial_state(
    run_id: str,
    task: str,
    *,
    trusted_run: dict[str, Any] | None = None,
) -> AgentState:
    active: ActiveStrategy
    if (trusted_run or {}).get("strategy_version") == 2:
        active, reason = "react", "default_react"
    else:
        active, reason = select_strategy(
            task, (trusted_run or {}).get("requested_strategy", "legacy")
        )
    return AgentState(
        active_strategy=active,
        strategy_switch_count=0,
        strategy_reason=reason,
        pending_upgrade=None,
        run_id=run_id,
        task=task,
        context="",
        retrieved_chunks=[],
        memories="",
        memory_fact_ids=[],
        context_sources={},
        context_state={},
        citations=[],
        messages=[],
        last_results=[],
        approval_refusals={},
        approval_deadline_at=None,
        memory_event_ids=[],
        completion=None,
        submission_accepted=False,
        submission_revalidation_pending=False,
        last_observation=None,
        history=[],
        workspace_version=0,
        workspace_digest="",
        initial_workspace_files=None,
        workspace_files={},
        successful_reads=0,
        successful_write_tool=False,
        code_tool_used=False,
        evidence=[],
        evidence_version=0,
        submission=None,
        required_checks=[],
        trusted_run=trusted_run or {},
        proposed_checks=[],
        confirmed_checks=[],
        confirmed_checks_digest=None,
        review=None,
        checklist_results=[],
        deadline_at=None,
        replan_reasons=[],
        recovery_decision=None,
        recovery_judgements=[],
        progress=ProgressSignal(),
        progress_read_fingerprints=[],
        progress_round=0,
        progress_step_id=None,
        progress_evidence_ids=[],
        progress_test_snapshots={},
        diagnostic_signatures=[],
        consecutive_failures={},
        failure_history=[],
        failure_streaks={},
        call_attempts={},
        recovery_scope_version=2,
        recovery_epoch=0,
        recovery_window=None,
        last_failure_signature="",
        step_progress_version=0,
        files_changed_since_step=False,
        last_success_tool_seq=0,
        digest_history=[],
        replan_snapshot=None,
        recovery_trigger=None,
        recovery_results=[],
        recovery_cache={},
        recovery_reason="",
        give_up_suggested=False,
        no_progress_streak=0,
        oscillation_streak=0,
        terminal_round=0,
        terminal_digest_count=0,
        terminal_workspace_version=0,
        tool_outcome_round=0,
        program_stop_reason=None,
        hard_deny=False,
        environment_error=None,
        consecutive_ooms=0,
        iterations=0,
        replans=0,
        idle_turns=0,
        seen_calls={},
        usage=Usage(),
        status=RunStatus.QUEUED,
        summary="",
        artifacts=[],
        error=None,
        finished=False,
        run_ended=False,
        usage_receipt_count=0,
    )


def note(state: AgentState, line: str) -> list[str]:
    """在不修改输入状态的情况下，向人类可读的运行日志追加一行。"""
    return [*state.get("history", []), line]


def merge_usage(state: AgentState, usage: Usage) -> Usage:
    return state.get("usage", Usage()) + usage


def step_requires_submission(description: str, expected_tool: str | None) -> bool:
    """识别计划中必须实际调用 submit_result 的最终交付步骤。"""
    return expected_tool == "submit_result" or "submit_result" in description.lower()


def plan_requires_submission(plan: Plan | None) -> bool:
    return bool(
        plan
        and any(
            step_requires_submission(step.description, step.expected_tool) for step in plan.steps
        )
    )


def as_dict(state: AgentState) -> dict[str, Any]:
    plan = state.get("plan")
    completion = state.get("completion")
    review = state.get("review")
    replan_snapshot = state.get("replan_snapshot")
    return {
        "run_id": state.get("run_id"),
        "task": state.get("task"),
        "requested_strategy": state.get("trusted_run", {}).get("requested_strategy", "legacy"),
        "active_strategy": state.get("active_strategy", "legacy"),
        "strategy_switch_count": state.get("strategy_switch_count", 0),
        "strategy_reason": state.get("strategy_reason", "manual"),
        "status": getattr(state.get("status"), "value", state.get("status")),
        "iterations": state.get("iterations", 0),
        "replans": state.get("replans", 0),
        "plan": plan.model_dump(mode="json") if plan else None,
        "history": state.get("history", []),
        "summary": state.get("summary", ""),
        "artifacts": state.get("artifacts", []),
        "usage": state.get("usage", Usage()).model_dump(),
        "error": state.get("error"),
        "completion": completion.model_dump(mode="json") if completion is not None else None,
        "memory_event_ids": state.get("memory_event_ids", []),
        "workspace_version": state.get("workspace_version", 0),
        "workspace_digest": state.get("workspace_digest", ""),
        "initial_workspace_files": state.get("initial_workspace_files"),
        "workspace_files": state.get("workspace_files", {}),
        "successful_reads": state.get("successful_reads", 0),
        "successful_write_tool": state.get("successful_write_tool", False),
        "code_tool_used": state.get("code_tool_used", False),
        "evidence": [item.model_dump(mode="json") for item in state.get("evidence", [])],
        "evidence_version": state.get("evidence_version", 0),
        "submission": state.get("submission"),
        "submission_revalidation_pending": state.get("submission_revalidation_pending", False),
        "required_checks": [
            item.model_dump(mode="json") for item in state.get("required_checks", [])
        ],
        "proposed_checks": [
            item.model_dump(mode="json", exclude_defaults=True)
            for item in state.get("proposed_checks", [])
        ],
        "confirmed_checks": [
            item.model_dump(mode="json", exclude_defaults=True)
            for item in state.get("confirmed_checks", [])
        ],
        "confirmed_checks_digest": state.get("confirmed_checks_digest"),
        "review": review.model_dump(mode="json") if review is not None else None,
        "checklist_results": [
            item.model_dump(mode="json") for item in state.get("checklist_results", [])
        ],
        "deadline_at": state.get("deadline_at"),
        "replan_reasons": state.get("replan_reasons", []),
        "recovery_decision": getattr(state.get("recovery_decision"), "value", None),
        "recovery_judgements": state.get("recovery_judgements", []),
        "progress": state.get("progress", ProgressSignal()).model_dump(mode="json"),
        "progress_read_fingerprints": state.get("progress_read_fingerprints", []),
        "progress_round": state.get("progress_round", 0),
        "progress_step_id": state.get("progress_step_id"),
        "progress_evidence_ids": state.get("progress_evidence_ids", []),
        "progress_test_snapshots": state.get("progress_test_snapshots", {}),
        "diagnostic_signatures": state.get("diagnostic_signatures", []),
        "failure_history": [
            (
                item if isinstance(item, FailureRecord) else FailureRecord.model_validate(item)
            ).model_dump(mode="json")
            for item in state.get("failure_history", [])
        ],
        "failure_streaks": {
            key: (
                item if isinstance(item, FailureStreak) else FailureStreak.model_validate(item)
            ).model_dump(mode="json")
            for key, item in state.get("failure_streaks", {}).items()
        },
        "call_attempts": state.get("call_attempts", {}),
        "recovery_scope_version": state.get("recovery_scope_version", 1),
        "recovery_epoch": state.get("recovery_epoch", 0),
        "recovery_window": (
            (
                state["recovery_window"]
                if isinstance(state["recovery_window"], RecoveryWindow)
                else RecoveryWindow.model_validate(state["recovery_window"])
            ).model_dump(mode="json")
            if state.get("recovery_window") is not None
            else None
        ),
        # Legacy checkpoint fields remain exportable but no longer drive decisions.
        "consecutive_failures": state.get("consecutive_failures", {}),
        "last_failure_signature": state.get("last_failure_signature", ""),
        "step_progress_version": state.get("step_progress_version", 0),
        "files_changed_since_step": state.get("files_changed_since_step", False),
        "last_success_tool_seq": state.get("last_success_tool_seq", 0),
        "digest_history": state.get("digest_history", []),
        "replan_snapshot": dict(replan_snapshot) if replan_snapshot is not None else None,
        "recovery_trigger": (
            vars(state["recovery_trigger"]) if state.get("recovery_trigger") else None
        ),
        "recovery_results": [
            result.model_dump(mode="json") for result in state.get("recovery_results", [])
        ],
        "recovery_cache": {
            key: {**item, "decision": item["decision"].value}
            for key, item in state.get("recovery_cache", {}).items()
        },
        "recovery_reason": state.get("recovery_reason", ""),
        "give_up_suggested": state.get("give_up_suggested", False),
        "no_progress_streak": state.get("no_progress_streak", 0),
        "oscillation_streak": state.get("oscillation_streak", 0),
        "terminal_round": state.get("terminal_round", 0),
        "terminal_digest_count": state.get("terminal_digest_count", 0),
        "terminal_workspace_version": state.get("terminal_workspace_version", 0),
        "tool_outcome_round": state.get("tool_outcome_round", 0),
        "program_stop_reason": state.get("program_stop_reason"),
        "hard_deny": state.get("hard_deny", False),
        "environment_error": state.get("environment_error"),
        "consecutive_ooms": state.get("consecutive_ooms", 0),
    }
