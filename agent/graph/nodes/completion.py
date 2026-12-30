"""可信完成门、重规划触发与最终检查节点。"""

from __future__ import annotations

import logging
import time

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from agent.checks import ProposedCheck, checks_digest
from agent.graph.nodes.common import Deps
from agent.graph.nodes.recovery import record_terminal_round, terminal_reason
from agent.graph.nodes.reviewer import mapped_checks
from agent.graph.plan_progress import reopen_step
from agent.graph.replan_policy import evaluate, record_round, suppressed_trigger
from agent.graph.state import AgentState, merge_usage
from agent.graph.strategy import cursor_plan
from agent.graph.verification import CompletionGate, exclusive_workspace
from agent.graph.verification_progress import progress_from_tools
from agent.graph.verification_types import CompletionDecision
from agent.memory.runtime import MemoryRuntime
from agent.observability.events import EventType
from agent.types import RunStatus, Verdict

log = logging.getLogger(__name__)


class CompletionNodes:
    def __init__(
        self,
        deps: Deps,
        gate: CompletionGate,
        *,
        memory_runtime: MemoryRuntime | None,
        gate_enabled: bool,
        replan_enabled: bool,
    ) -> None:
        self.d = deps
        self.gate = gate
        self.memory_runtime = memory_runtime
        self.gate_enabled = gate_enabled
        self.replan_enabled = replan_enabled

    def completion(self, state: AgentState) -> AgentState:
        confirmation = self._confirm_proposal(state)
        if confirmation.get("proposal_feedback"):
            return confirmation
        if confirmation:
            state = AgentState(**{**state, **confirmation})
        self.gate.use_confirmed_checks(
            state.get("confirmed_checks", []), state.get("confirmed_checks_digest")
        )
        plan = state.get("plan")
        observation = state.get("last_observation")
        results = list(state.get("last_results", []))
        # Older checkpoints collected tool batches before progress was tracked here.
        # Recover the signal without charging the batch or its failure budget twice.
        backfill = AgentState()
        if "progress_read_fingerprints" not in state and results:
            backfill = progress_from_tools(state, results)
            state = AgentState(**{**state, **backfill})
        if self.gate_enabled:
            has_candidate = bool(
                state.get("submission") or self.d.ctx.scratch.get("submitted")
            )
            updates = self._evaluate_with_capture(
                state,
                execute=has_candidate and all(result.ok for result in results),
            )
            updates = AgentState(**{**backfill, **updates})
            if updates.get("submission_revalidation_pending"):
                updates.update(confirmation)
                return updates
        else:
            # P8-1 消融基线（组 A/C）：不执行可信检查，只按 P1-3 之前的
            # “观察者判定完成或计划走完”语义收尾，结论固定为 unverified。
            finished = bool(
                (observation is not None and observation.verdict is Verdict.FINISH)
                or (plan is not None and plan.complete)
            )
            updates = AgentState(
                completion=CompletionDecision(
                    allowed=finished,
                    status="unverified",
                    reasons=["evidence gate disabled (ablation baseline)"],
                    evidence_ids=[],
                )
            )
            if finished:
                updates["finished"] = True
                updates["status"] = RunStatus.SUCCEEDED

        # 策略需要原始本批结果，但返回通道仍遵循 gate 的清空结果。
        current = AgentState(**{**state, **updates, "last_results": results})
        terminal = record_terminal_round(
            current, no_progress_rounds=self.d.settings.no_progress_rounds
        )
        updates.update(terminal)
        if terminal and (signal := current.get("progress")):
            self.d.bus.emit(
                EventType.PROGRESS_EVALUATED,
                iteration=current["iterations"],
                diagnostic=signal.new_diagnostic_evidence,
                read_only=signal.read_only_progress,
                workspace=signal.workspace_progress,
                first_self_test_pass=signal.first_self_test_pass,
                newly_passing_tests=signal.newly_passing_tests,
                no_progress_streak=terminal["no_progress_streak"],
                exploration=signal.exploration,
                buffered=terminal["progress"].buffered,
                exploration_used=terminal["exploration_used"],
                verification_grace=(
                    terminal.get("verification_grace_round") == current["iterations"]
                ),
            )
        if current.get("finished") and current.get("recovery_window"):
            updates["recovery_window"] = None
        current.update(updates)
        current["last_results"] = results
        updates["recovery_trigger"] = None
        updates["recovery_results"] = list(results)
        observation = current.get("last_observation")
        if observation is not None and observation.verdict is Verdict.GIVE_UP:
            updates["give_up_suggested"] = True
        stop = terminal_reason(current, self.d.settings)
        if not current.get("finished") and stop:
            updates["program_stop_reason"] = stop
        elif not current.get("finished") and self.replan_enabled:
            threshold = self.d.settings.repeated_failure_threshold
            trigger = evaluate(current, threshold)
            suppressed = suppressed_trigger(current, threshold)
            if suppressed is not None:
                updates["give_up_suggested"] = True
                self.d.bus.emit(
                    EventType.REPLAN_SUPPRESSED,
                    trigger_key=suppressed.trigger_key,
                    rule=suppressed.rule,
                    reason="trigger limit reached",
                    trigger_count=current.get("replan_reasons", []).count(
                        suppressed.trigger_key
                    ),
                    give_up_suggested=True,
                    workspace_version=current.get("workspace_version", 0),
                )
            elif trigger is not None:
                updates["recovery_trigger"] = trigger
                updates["replan_reasons"] = [
                    *current.get("replan_reasons", []),
                    trigger.trigger_key,
                ]
        # evaluate 必须先于 record_round；否则本轮新证据会被提前消费。
        updates.update(record_round(current))
        updates.update(confirmation)
        return updates

    def _confirm_proposal(self, state: AgentState) -> AgentState:
        proposed = state.get("proposed_checks", [])
        if not proposed:
            return AgentState()
        digest = checks_digest(state["run_id"], proposed)
        if digest == state.get("confirmed_checks_digest"):
            return AgentState()

        def rejection(reason: str) -> AgentState:
            if state.get("acceptance_criteria"):
                return AgentState(
                    **waited,
                    rejected_proposal=digest,
                    proposal_feedback=reason or "rejected",
                    program_stop_reason="Acceptance proposal rejected twice"
                    if state.get("rejected_proposal")
                    else None,
                )
            return AgentState(
                **waited,
                proposed_checks=[],
                messages=[
                    HumanMessage(
                        content=f"Acceptance proposal rejected: {reason}. "
                        "Revise and propose it again."
                    )
                ],
            )

        response = interrupt(
            {
                "kind": "checklist_confirmation",
                "call_id": f"checks-{digest[:16]}",
                "tool": "propose_goal_checks",
                "args": {
                    "criteria": state.get("acceptance_criteria", {}),
                    "checks": [
                        check.model_dump(mode="json", exclude_defaults=True) for check in proposed
                    ],
                },
                "risk": {"level": "approve", "reasons": ["confirm acceptance criteria"]},
                "expires_at": None,
                "wait_started_at": time.time(),
            }
        )
        approval_id = f"{state['run_id']}:checks-{digest[:16]}"
        waited = AgentState()
        if isinstance(response, dict) and response.get("approval_id") == approval_id:
            wait_started = response.get("wait_started_at")
            deadline = state.get("deadline_at")
            if (
                isinstance(wait_started, (int, float))
                and not isinstance(wait_started, bool)
                and deadline is not None
                and deadline > wait_started
            ):
                waited["deadline_at"] = deadline + max(0.0, time.time() - wait_started)
        if (
            not isinstance(response, dict)
            or response.get("approved") is not True
            or response.get("approval_id") != approval_id
        ):
            reason = (
                response.get("reason", "rejected")
                if isinstance(response, dict) else "rejected"
            )
            return rejection(str(reason))
        try:
            approved = [ProposedCheck.model_validate(item)
                        for item in response.get("checks", proposed)]
            if state.get("acceptance_criteria"):
                approved = mapped_checks(state, approved)
            if not approved:
                raise ValueError("confirmed checklist cannot be empty")
        except (TypeError, ValueError, ValidationError) as exc:
            if state.get("acceptance_criteria"):
                return rejection("Invalid acceptance confirmation. Check IDs and argv.")
            return rejection(f"Invalid acceptance confirmation: {exc}")
        updates = AgentState(
            **waited,
            proposed_checks=approved,
            rejected_proposal=None,
            confirmed_checks=approved,
            confirmed_checks_digest=checks_digest(state["run_id"], approved),
        )
        return updates

    def finalize(self, state: AgentState) -> AgentState:
        if not self.gate_enabled:
            # 消融基线没有可信检查可跑；halt/finished 的状态已由前面的节点定好。
            return AgentState()
        return self._evaluate_with_capture(state, final=True)

    def _evaluate_with_capture(
        self, state: AgentState, *, execute: bool = False, final: bool = False,
    ) -> AgentState:
        """Keep acceptance and optional memory capture in one workspace lease."""
        with exclusive_workspace(self.d.ctx):
            candidate = state.get("submission")
            updates = self.gate.evaluate(state, execute=execute, final=final)
            if candidate and "submission" in updates and updates["submission"] is None:
                restored = reopen_step(cursor_plan(state), candidate.get("step_id"), rejected=True)
                if restored is not None:
                    updates["plan"] = restored
            if self.memory_runtime is None or updates.get("submission_revalidation_pending"):
                return updates
            try:
                runtime = self.memory_runtime.process(state.get("memory_event_ids", []))
            except Exception as exc:  # noqa: BLE001 - memory failure must not alter task completion
                log.warning("memory capture failed: %s", exc)
                if self.d.ctx.events is not None:
                    self.d.ctx.events.emit(
                        EventType.WARNING,
                        message=f"memory_capture_failed: {type(exc).__name__}: {exc}",
                    )
                return updates
            updates["memory_event_ids"] = list(runtime.processed_event_ids)
            updates["usage"] = merge_usage(
                AgentState(**{**state, **updates}), runtime.usage
            )
            if self.d.ctx.events is not None:
                self.d.ctx.events.emit(
                    EventType.MEMORY_CAPTURE_RECORDED,
                    status=runtime.status,
                    job_id=runtime.job_id,
                    candidates=runtime.candidates,
                    watermark_advanced=runtime.advanced,
                    detail=runtime.detail[:200],
                )
            return updates
