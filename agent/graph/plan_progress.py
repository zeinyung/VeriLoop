"""Plan-only transitions. A cursor never grants runtime or acceptance permissions."""

from __future__ import annotations

from agent.types import Observation, Plan, Step, StepStatus, ToolResult
from agent.utils import truncate

VERIFICATION_TOOLS = {"run_tests", "run_python", "run_command"}


def start_attempt(current: Plan | None) -> Plan | None:
    if current is None or current.current is None:
        return current
    plan = current.model_copy(deep=True)
    step = plan.current
    if step is not None:
        step.status = StepStatus.ACTIVE
        step.attempts += 1
    return plan


def attempted_step(plan: Plan | None, observation: Observation | None) -> Step | None:
    """Keep a third failed attempt visible after Plan.current has advanced."""
    if plan is None:
        return None
    if observation and observation.step_id:
        for step in plan.steps:
            if step.id == observation.step_id and step.status is StepStatus.FAILED:
                return step
    return plan.current


def reopen_step(plan: Plan | None, step_id: str | None, *, rejected: bool) -> Plan | None:
    if not plan or not step_id:
        return None
    expected = StepStatus.DONE if rejected else StepStatus.FAILED
    for index, step in enumerate(plan.steps):
        if step.id == step_id and step.status is expected:
            restored = plan.model_copy(deep=True)
            target = restored.steps[index]
            target.status = StepStatus.PENDING if rejected else StepStatus.ACTIVE
            if rejected:
                target.notes = "candidate rejected; correct and resubmit"
            return restored
    return None


def observed_plan(
    current: Plan,
    observation: Observation,
    results: list[ToolResult],
    *,
    legacy_adjacent: bool = False,
) -> Plan:
    plan = current.model_copy(deep=True)
    step = plan.current
    all_ok = all(result.ok for result in results)
    if step is not None:
        if observation.step_satisfied:
            step.status = StepStatus.DONE
            step.notes = truncate(observation.summary, 160)
            # 仅旧快照和冻结实验保留原推断。同名工具可能针对完全不同的目标。
            if not legacy_adjacent:
                return plan
            successful_tools = {r.tool for r in results if r.ok}
            next_step = plan.current
            if (
                next_step is not None
                and next_step.expected_tool in VERIFICATION_TOOLS
                and next_step.expected_tool in successful_tools
            ):
                next_step.status = StepStatus.DONE
                next_step.notes = "covered by the preceding verified tool result"
        elif not all_ok and step.attempts >= 3:
            step.status = StepStatus.FAILED
            step.notes = "failed three times"
    return plan
