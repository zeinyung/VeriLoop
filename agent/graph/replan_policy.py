"""R1–R6 确定性触发策略：纯函数，无 IO，不选择恢复动作或终止运行。"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from agent.graph.plan_progress import attempted_step
from agent.graph.strategy import cursor_plan
from agent.graph.verification_progress import has_effective_progress
from agent.graph.verification_types import ProgressSignal, VerificationResult
from agent.observability.tracing import redact_text
from agent.tool_failures import (
    attempt_digest,
    legacy_failure,
    scoped_family_key,
    strategy_scope,
    tool_family,
)
from agent.types import FailureRecord, FailureStreak, ToolCall, ToolResult, Verdict

if TYPE_CHECKING:
    from agent.graph.state import AgentState, ReplanSnapshot

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplanTrigger:
    """需要重新评估的事实；trigger_key 不携带工具参数原文。"""

    rule: Literal["R1", "R2", "R3", "R4", "R5", "R6"]
    priority: int
    trigger_key: str
    reason: str


def validate_scope_version(version: object) -> int:
    if type(version) is not int or version not in (1, 2):
        raise ValueError("unknown recovery scope version")
    return version


def recovery_scope(state: AgentState) -> str:
    epoch = state.get("recovery_epoch", 0)
    if validate_scope_version(state.get("recovery_scope_version", 1)) == 2:
        return f"runtime:e{epoch}"
    # Legacy guard keys are one-way hashes. Keep their exact inputs until run end.
    plan = cursor_plan(state)
    step = attempted_step(plan, state.get("last_observation"))
    return strategy_scope(plan.revision if plan else 0, step.id if step else None, epoch)


def _failure_detail(state: AgentState, call: ToolCall, result: ToolResult) -> dict:
    excerpt = result.metadata.get("diagnostic_excerpt")
    if excerpt and result.metadata.get("context_output"):
        source_id = result.metadata["context_output"]["source_id"]
        detail = f"source_id={source_id}\n{excerpt}"[:600]
    else:
        text = redact_text(result.error or result.content)
        lines = [
            s.strip()[:180]
            for s in text.splitlines()
            if re.search(r"assert |Error|FAILED|\.py:\d+|^E +", s)
        ]
        detail = "\n".join(lines[-6:])[-600:] or text[-300:]
    origin = "unknown"
    if call.name == "run_tests":
        match = re.search(r"([\w./-]+\.py)(?=:)", detail)
        if match:
            path = match[1].removeprefix("./")
            snapshot = state.get("trusted_run", {}).get("protected_tests", {})
            if path in snapshot.get("dynamic", {}).get("initial", {}):
                origin = "protected"
            elif path in (state.get("initial_workspace_files") or {}):
                origin = "existing"
            elif path in state.get("workspace_files", {}):
                origin = "new, author unknown"
    return {
        "tool": call.name,
        "detail": detail,
        "origin": origin,
        "target": redact_text(str(call.arguments.get("target", "")))[:150]
        if call.name == "run_tests"
        else "",
        "version": result.metadata.get("workspace_version", state.get("workspace_version", 0)),
        "iteration": state.get("iterations", 0),
    }


def record_tool_outcomes(
    state: AgentState,
    calls: Sequence[ToolCall],
    results: Sequence[ToolResult],
    *,
    history_limit: int = 20,
) -> AgentState:
    """Pair one batch by call ID and update digest-only consecutive sequences."""
    plan = cursor_plan(state)
    step = plan.current if plan else None
    route = state.get("plan")
    revision = route.revision if route else 0
    epoch = state.get("recovery_epoch", 0)
    scope = recovery_scope(state)
    streaks = {
        key: value if isinstance(value, FailureStreak) else FailureStreak.model_validate(value)
        for key, value in state.get("failure_streaks", {}).items()
    }
    history = list(state.get("failure_history", []))
    open_failures = dict(state.get("open_failures", {}))
    window = state.get("recovery_window")
    if window is not None:
        window = window.model_copy(deep=True)
    arguments = {call.id: call for call in calls}
    consumed: set[str] = set()
    for result in results:
        call = arguments.get(result.call_id)
        if call is None or call.name != result.tool or result.call_id in consumed:
            continue
        consumed.add(result.call_id)
        if result.metadata.get("replayed"):
            continue
        family = tool_family(call.name)
        key = scoped_family_key(scope, family)
        digest = attempt_digest(call.name, call.arguments)
        if result.ok:
            if result.metadata.get("execution_attempted") is False:
                continue
            if call.name != "run_tests" or (
                result.metadata.get("self_test")
                and result.metadata.get("execution_attempted") is True
                and result.metadata.get("workspace_digest")
                and result.metadata.get("workspace_before")
                == result.metadata.get("workspace_digest")
            ):
                open_failures.pop(digest, None)
            streaks.pop(key, None)
            if (
                window is not None
                and family == window.baseline_tool_family
                and (
                    call.name != "run_tests" or window.baseline_attempt_digest not in open_failures
                )
            ):
                window = None
            elif (
                window is not None
                and family not in {"workspace_read", "knowledge_read"}
                and result.metadata.get("execution_attempted", True)
            ):
                window.executions_remaining = max(0, window.executions_remaining - 1)
                window.exhausted |= window.executions_remaining == 0
            continue
        failure = result.failure or legacy_failure(result.error or "unknown error", tool=call.name)
        if not failure.counts_toward_streak:
            if window is not None and not failure.execution_attempted:
                window.corrections_remaining = max(0, window.corrections_remaining - 1)
                window.exhausted |= window.corrections_remaining == 0
            continue
        open_failures.pop(digest, None)
        detail = _failure_detail(state, call, result)
        before = result.metadata.get("workspace_before")
        if (
            state.get("trusted_run", {}).get("progress_version") == 3
            and call.name == "run_tests"
            and failure.execution_attempted
            and failure.error_type == "command_failed"
            and before
            and before == result.metadata.get("workspace_digest")
        ):
            detail["tested_digest"] = before
        open_failures[digest] = detail
        previous = streaks.get(key)
        streak = FailureStreak(
            tool_family=family,
            last_tool=call.name,
            last_attempt_digest=digest,
            attempt_count=(previous.attempt_count + 1)
            if previous is not None and previous.last_attempt_digest == digest
            else 1,
            last_failure_digest=failure.failure_digest,
            root_count=(previous.root_count + 1)
            if previous is not None
            and previous.last_failure_digest == failure.failure_digest
            else 1,
            error_type=failure.error_type,
            recoverability=failure.recoverability,
        )
        streaks[key] = streak
        history.append(
            FailureRecord(
                tool=call.name,
                tool_family=family,
                attempt_digest=digest,
                failure_digest=failure.failure_digest,
                error_type=failure.error_type,
                recoverability=failure.recoverability,
                plan_revision=revision,
                step_id=step.id if step else None,
                recovery_epoch=epoch,
                workspace_version=state.get("workspace_version", 0),
                iteration=state.get("iterations", 0),
                execution_attempted=failure.execution_attempted,
            )
        )
        if window is not None:
            if failure.execution_attempted and family not in {"workspace_read", "knowledge_read"}:
                window.executions_remaining = max(0, window.executions_remaining - 1)
            elif not failure.execution_attempted:
                window.corrections_remaining = max(0, window.corrections_remaining - 1)
            # Exhaustion is sticky for this epoch, including multi-call batches.
            window.exhausted |= bool(
                streak.root_count >= 2
                or window.corrections_remaining == 0
                or window.executions_remaining == 0
            )
    return {
        "failure_history": history[-history_limit:],
        "open_failures": {
            record.attempt_digest: open_failures[record.attempt_digest]
            for record in history[-history_limit:]
            if record.attempt_digest in open_failures
        },
        "failure_streaks": streaks,
        "recovery_window": window,
        "consecutive_failures": {},
    }


def _snapshot(state: AgentState) -> ReplanSnapshot:
    """只推算当前轮快照；调用者在 evaluate 后显式 record_round 才消费该轮。"""
    previous = state.get("replan_snapshot")
    iteration = state.get("iterations", 0)
    if previous is not None and iteration <= previous["iteration"]:
        return previous.copy()
    plan = cursor_plan(state)
    step = attempted_step(plan, state.get("last_observation"))
    step_id = step.id if step else None
    same_step = previous is not None and previous["step_id"] == step_id
    evidence_count = len(state.get("evidence", []))
    evidence_ids = list(dict.fromkeys(item.id for item in state.get("evidence", [])))
    evidence_version = state.get("evidence_version", 0)
    success_seq = state.get("last_success_tool_seq", 0)
    quiet = iteration > 0 and not has_effective_progress(state.get("progress", ProgressSignal()))
    stagnant = (previous["stagnant_rounds"] if previous else 0) + 1 if quiet else 0
    if iteration == state.get("terminal_round", 0):
        # The runtime counter also includes prose turns that bypass Completion.
        stagnant = state.get("no_progress_streak", 0)
    return {
        "iteration": iteration,
        "step_id": step_id,
        "step_evidence_version": (
            previous["step_evidence_version"]
            if previous is not None and same_step
            else evidence_version
        ),
        "evidence_count": evidence_count,
        "evidence_ids": evidence_ids,
        "workspace_version": state.get("workspace_version", 0),
        "step_progress_version": state.get("step_progress_version", 0),
        "success_tool_seq": success_seq,
        "stagnant_rounds": stagnant,
    }


def _fresh_evidence(state: AgentState) -> list[VerificationResult]:
    previous = state.get("replan_snapshot")
    consumed = set(previous.get("evidence_ids", [])) if previous else set()
    fresh: list[VerificationResult] = []
    for item in state.get("evidence", []):
        if item.id in consumed:
            continue
        consumed.add(item.id)
        fresh.append(item)
    return fresh


def record_round(state: AgentState) -> AgentState:
    """evaluate 后提交纯状态增量；同一轮重复消费幂等，不修改输入。"""
    snapshot = _snapshot(state)
    signature = state.get("last_failure_signature", "")
    fresh = _fresh_evidence(state)
    if fresh:
        failures = [item for item in fresh if item.status == "failed" and not item.agent_initiated]
        signature = failures[-1].failure_signature if failures else ""
    return {"replan_snapshot": snapshot, "last_failure_signature": signature}


def _select(state: AgentState, repeated_failure_threshold: int = 2) -> ReplanTrigger | None:
    if state.get("finished", False):
        return None
    plan = cursor_plan(state)
    step = attempted_step(plan, state.get("last_observation"))
    step_id = step.id if step else "no-step"
    observation = state.get("last_observation")
    if state.get("active_strategy", "legacy") != "legacy":
        observation = None
    if observation is not None and observation.verdict is Verdict.REPLAN:
        return ReplanTrigger("R5", 1, f"R5:{step_id}", "observer requested reassessment")
    previous = state.get("replan_snapshot")
    for latest in _fresh_evidence(state):
        signature = latest.failure_signature
        if (
            latest.status == "failed"
            and not latest.agent_initiated
            and signature
            and signature == state.get("last_failure_signature", "")
        ):
            return ReplanTrigger(
                "R3", 2, f"R3:{signature}", "new evidence repeats the same failure"
            )
    signal = state.get("progress", ProgressSignal())
    history = state.get("digest_history", [])
    if (
        signal.oscillating_changes
        and signal.newly_passing_tests == 0
        and len(history) >= 3
        and history[-3]
        and history[-2]
        and history[-3] == history[-1]
        and history[-3] != history[-2]
    ):
        digest = hashlib.sha256("\0".join(sorted({history[-3], history[-2]})).encode()).hexdigest()
        return ReplanTrigger(
            "R6", 2, f"R6:{digest}", "protected contents cycle without improvement"
        )
    window = state.get("recovery_window")
    if window is not None and window.exhausted:
        return ReplanTrigger(
            "R1",
            3,
            f"R1:window:{window.recovery_epoch}",
            "recovery window exhausted without resolving the failure",
        )
    scope = recovery_scope(state)
    scoped_streaks = state.get("failure_streaks", {})
    for key in sorted(scoped_streaks):
        if not key.startswith(scope + ":"):
            continue
        streak = scoped_streaks[key]
        current = (
            streak if isinstance(streak, FailureStreak) else FailureStreak.model_validate(streak)
        )
        if current.attempt_count >= repeated_failure_threshold:
            return ReplanTrigger(
                "R1",
                3,
                f"R1:attempt:{current.last_attempt_digest}:e{state.get('recovery_epoch', 0)}",
                "identical tool attempt failed repeatedly",
            )
        if current.root_count >= repeated_failure_threshold:
            return ReplanTrigger(
                "R1",
                3,
                f"R1:root:{current.last_failure_digest}:e{state.get('recovery_epoch', 0)}",
                "the same tool failure root cause repeated",
            )
    if (
        step is not None
        and step.attempts >= 3
        and previous is not None
        and previous["step_id"] == step.id
        and state.get("evidence_version", 0) <= previous["step_evidence_version"]
    ):
        return ReplanTrigger(
            "R2", 4, f"R2:{step.id}", "step retried without evidence version progress"
        )
    if not signal.buffered and _snapshot(state)["stagnant_rounds"] >= 2:
        return ReplanTrigger("R4", 5, "R4:runtime", "two rounds without productive progress")
    return None


def evaluate(
    state: AgentState, repeated_failure_threshold: int = 2
) -> ReplanTrigger | None:
    """按 R5 > R3/R6 > R1 > R2 > R4 选取；同级稳定选 R3，第三次只抑制。"""
    trigger = _select(state, repeated_failure_threshold)
    if trigger is not None and state.get("replan_reasons", []).count(trigger.trigger_key) < 2:
        return trigger
    return None


def suppressed_trigger(
    state: AgentState, repeated_failure_threshold: int = 2
) -> ReplanTrigger | None:
    """返回被抑制的事实供未来路由发事件；策略自身不执行 IO 或降级绕过抑制。"""
    trigger = _select(state, repeated_failure_threshold)
    if trigger is not None and state.get("replan_reasons", []).count(trigger.trigger_key) >= 2:
        return trigger
    return None
