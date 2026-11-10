"""可信完成门、重规划触发与最终检查节点。"""

from __future__ import annotations

from agent.graph.nodes.common import Deps
from agent.graph.nodes.recovery import record_terminal_round, terminal_reason
from agent.graph.replan_policy import evaluate, record_round, suppressed_trigger
from agent.graph.state import AgentState
from agent.graph.verification import CompletionDecision, CompletionGate
from agent.observability.events import EventType
from agent.types import RunStatus, StepStatus, Verdict


class CompletionNodes:
    def __init__(
        self,
        deps: Deps,
        gate: CompletionGate,
        *,
        gate_enabled: bool,
        replan_enabled: bool,
    ) -> None:
        self.d = deps
        self.gate = gate
        self.gate_enabled = gate_enabled
        self.replan_enabled = replan_enabled

    def completion(self, state: AgentState) -> AgentState:
        plan = state.get("plan")
        observation = state.get("last_observation")
        results = list(state.get("last_results", []))
        if self.gate_enabled:
            updates = self.gate.evaluate(
                state,
                execute=bool(plan and plan.complete)
                and all(result.ok for result in results),
            )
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
        updates.update(record_terminal_round(current))
        current.update(updates)
        current["last_results"] = results
        window = current.get("recovery_window")
        signal = current.get("progress")
        progressed = bool(
            signal
            and (
                signal.new_diagnostic_evidence
                or signal.completed_step
                or signal.newly_passing_tests > 0
                or signal.read_only_progress
            )
        )
        if window is not None and (
            progressed or (observation is not None and observation.step_satisfied)
        ):
            updates["recovery_window"] = None
            current["recovery_window"] = None
            self.d.bus.emit(
                EventType.RECOVERY_WINDOW,
                action="closed",
                recovery_epoch=window.recovery_epoch,
                reason="effective progress",
            )
        updates["recovery_trigger"] = None
        updates["recovery_results"] = list(results)
        observation = current.get("last_observation")
        if observation is not None and observation.step_id and current.get("plan"):
            attempted = next(
                (
                    step
                    for step in current["plan"].steps
                    if step.id == observation.step_id
                ),
                None,
            )
            if attempted is not None and attempted.status is StepStatus.FAILED:
                # Observer 已推进游标；策略仍评估刚尝试的步骤，不修改真实计划。
                policy_plan = current["plan"].model_copy(deep=True)
                for step in policy_plan.steps:
                    if step.id == attempted.id:
                        step.status = StepStatus.ACTIVE
                current["plan"] = policy_plan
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
        return updates

    def finalize(self, state: AgentState) -> AgentState:
        if not self.gate_enabled:
            # 消融基线没有可信检查可跑；halt/finished 的状态已由前面的节点定好。
            return AgentState()
        return self.gate.evaluate(state, final=True)
