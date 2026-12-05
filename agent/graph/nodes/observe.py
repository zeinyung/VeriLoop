"""独立观察本轮全部结果。工具失败、无有效判断时都不能推进步骤。"""

from langchain_core.messages import AIMessage, ToolMessage

from agent import prompts
from agent.context.archive import OutputArchive
from agent.graph.nodes.common import ModelNode
from agent.graph.state import (
    AgentState,
    merge_usage,
    note,
    step_requires_submission,
)
from agent.graph.verification_progress import progress_from_observation
from agent.llm.structured import ObservationOutput
from agent.observability.events import EventType
from agent.types import Observation, Plan, RunStatus, StepStatus, ToolResult, Verdict
from agent.utils import build_failure_brief, evidence_context_status, truncate

VERIFICATION_TOOLS = {"run_tests", "run_python", "run_command"}


def recent_tool_facts(state: AgentState, current_ids: set[str]) -> list[str]:
    """Bounded prior tool outcomes, taken from recorded messages rather than model prose."""
    calls = {
        call["id"]: call
        for message in state.get("messages", [])
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    }
    facts: list[str] = []
    for message in state.get("messages", []):
        if not isinstance(message, ToolMessage) or message.tool_call_id in current_ids:
            continue
        artifact = message.artifact
        if not isinstance(artifact, dict) or artifact.get("call_id") != message.tool_call_id:
            continue
        try:
            result = ToolResult.model_validate(artifact)
        except ValueError:
            continue
        call = calls.get(message.tool_call_id)
        target = call["args"].get("path") if call and call["name"] == result.tool else None
        label = f"{result.tool} {target}" if isinstance(target, str) else result.tool
        facts.append(f"{label} ({'succeeded' if result.ok else 'failed'}): {result.truncated(500)}")
    return facts[-8:]


class ObserveNode(ModelNode):
    def __call__(self, state: AgentState) -> AgentState:
        results = [
            OutputArchive(self.d.settings, self.d.ctx.run_id).hydrate(r)
            for r in state.get("last_results", [])
        ]
        if not results:
            return AgentState(status=RunStatus.ACTING)
        plan = state["plan"].model_copy(deep=True)
        step = plan.current
        all_ok = all(result.ok for result in results)
        submitted = any(r.tool == "submit_result" and r.ok for r in results)
        prior_verified = [
            f"{item.check_id}: {item.status} "
            f"[{evidence_context_status(item, state)}; "
            f"workspace_version={item.workspace_version}; evidence_id={item.id}]"
            for item in state.get("evidence", [])
            if not item.agent_initiated
        ]
        prior_facts = recent_tool_facts(state, {r.call_id for r in results})
        failure_brief = build_failure_brief(state)
        tool_output = "\n\n".join(
            f"TOOL {r.tool} call_id={r.call_id} ({'succeeded' if r.ok else 'failed'}) "
            f"workspace_version={r.metadata.get('workspace_version')} "
            f"error_type={r.failure.error_type if r.failure else None}\n{r.truncated(3000)}"
            for r in results
        )
        decision, usage = self._call_structured(
            system=prompts.OBSERVER,
            user=prompts.observer_user(
                step.description if step else state["task"],
                ", ".join(r.tool for r in results),
                all_ok,
                tool_output,
                prior_verified,
                prior_facts,
                failure_brief,
            )
            + f"\n\nORIGINAL TASK AND CONSTRAINTS\n{state['task']}",
            label="observe",
            output_model=ObservationOutput,
            schema_name="observation",
        )
        observation = self._observation_from(decision, step.id if step else None, results)
        # 此处只识别实际提交步骤；是否通过可信检查、是否完成由 gate 决定。
        submission_ready = (
            submitted and all_ok and self._prior_steps_complete(plan, step.id if step else None)
        )
        if submitted:
            observation.step_satisfied = submission_ready
            observation.verdict = Verdict.FINISH if submission_ready else Verdict.CONTINUE
            if submission_ready:
                observation.evidence = prior_verified[-6:]
                observation.concerns = []
        elif step is not None and step_requires_submission(step.description, step.expected_tool):
            # 最终步骤明确要求提交时，额外测试再成功也不能冒充提交动作。
            observation.step_satisfied = False
            observation.verdict = Verdict.CONTINUE
        if step is not None:
            if observation.step_satisfied:
                step.status = StepStatus.DONE
                step.notes = truncate(observation.summary, 160)
                # Actor 可能在“创建”步骤中直接运行产物。若紧邻的下一步明确要求
                # 同一种验证工具，这一份已被 Observer 接受的结果也覆盖该步骤，
                # 不应强迫模型为了推进游标再重复执行一次。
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
        self.d.bus.emit(
            EventType.OBSERVATION,
            summary=observation.summary,
            verdict=observation.verdict.value,
            step_satisfied=observation.step_satisfied,
            concerns=observation.concerns,
        )
        updates = AgentState(
            plan=plan,
            last_observation=observation,
            usage=merge_usage(state, usage),
            status=RunStatus.OBSERVING,
            history=note(state, f"observed: {truncate(observation.summary, 160)}"),
        )
        updates.update(progress_from_observation(state, observation, results))
        return updates

    @staticmethod
    def _prior_steps_complete(plan: Plan, current_step_id: str | None) -> bool:
        """除当前提交步骤外，计划中的所有步骤都必须已经完成。"""
        if current_step_id is None:
            return plan.complete
        found = False
        for step in plan.steps:
            if step.id == current_step_id:
                found = True
            elif step.status not in (StepStatus.DONE, StepStatus.SKIPPED):
                return False
        return found

    @staticmethod
    def _observation_from(
        output: ObservationOutput, step_id: str | None, results: list[ToolResult]
    ) -> Observation:
        verdict = Verdict(output.verdict)
        satisfied = output.step_satisfied and all(r.ok for r in results)
        # 模型声称结束也不能越过工具失败或缺少证据的代码级约束。
        if verdict is Verdict.FINISH and not satisfied:
            verdict = Verdict.CONTINUE
        return Observation(
            step_id=step_id,
            summary=output.summary,
            step_satisfied=satisfied,
            verdict=verdict,
            evidence=output.evidence,
            concerns=output.concerns,
        )
