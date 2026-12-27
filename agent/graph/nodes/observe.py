"""独立观察本轮全部结果。工具失败、无有效判断时都不能推进步骤。"""

from agent import prompts
from agent.context.archive import OutputArchive
from agent.graph.control_evidence import control_evidence, current
from agent.graph.nodes.common import ModelNode, recent_tool_facts
from agent.graph.plan_progress import observed_plan
from agent.graph.state import (
    AgentState,
    merge_usage,
    note,
    step_requires_submission,
)
from agent.graph.verification import scan_submission_workspace
from agent.graph.verification_progress import FILE_WRITES
from agent.graph.verification_types import ProgressSignal
from agent.llm.structured import ObservationOutput
from agent.observability.events import EventType
from agent.types import Observation, Plan, RunStatus, StepStatus, ToolResult, Verdict
from agent.utils import build_failure_brief, evidence_context_status, truncate


def _cited_inputs(
    state: AgentState, results: list[ToolResult]
) -> tuple[list[str], str, dict[str, ToolResult]]:
    """Use the same run-local numbering as StepReview, including skipped slots."""
    index = control_evidence(state)
    visible: dict[str, ToolResult] = {}
    batch = {r.call_id: r for r in state["last_results"]}

    def render(result: ToolResult, limit: int) -> str:
        key = result.call_id
        path = result.metadata.get("source_path")
        target = f" {path}" if path else ""
        header = f"TOOL {result.tool}{target}"
        if not result.ok:
            kind = result.failure.error_type if result.failure else None
            return f"{header} (failed) error_type={kind}\n{result.truncated(limit)}"
        label = index.labels.get(key)
        record = index.records.get(key)
        if not label or record is None or (key in batch and batch[key] != record):
            return f"{header} (unavailable; recheck result)"
        file_result = result.tool in FILE_WRITES or result.tool == "read_file"
        if (file_result and not record.metadata.get("source_path")) or not current(state, record):
            return f"{header} ({label} stale or unverifiable; recheck result)"
        visible[label] = record
        return f"{header} (succeeded) [evidence_id={label}]\n{result.truncated(limit)}"

    history = [r for key, r in index.records.items() if key not in batch]
    prior = [render(r, 500) for r in history[-8:]]
    output = "\n\n".join(render(r, 3000) for r in results)
    return prior, output, visible


class ObserveNode(ModelNode):
    def _workspace_view(self, state: AgentState) -> AgentState:
        # Leave the checkpoint baseline intact for completion's progress comparison.
        if self.d.ctx.scratch.get("workspace_watcher") is None:
            return state
        change = scan_submission_workspace(self.d.ctx)
        view = state.copy()
        view["workspace_version"] = change.workspace_version
        view["workspace_digest"] = change.snapshot.workspace_digest
        view["workspace_files"] = dict(change.snapshot.digests)
        return view

    def __call__(self, state: AgentState) -> AgentState:
        results = [
            OutputArchive(self.d.settings, self.d.ctx.run_id).hydrate(r)
            for r in state.get("last_results", [])
        ]
        if not results or not state.get("plan"):
            return AgentState(status=RunStatus.ACTING, last_observation=None)
        plan = state["plan"]
        step = plan.current
        all_ok = all(result.ok for result in results)
        submitted = any(r.tool == "submit_result" and r.ok for r in results)
        cited = state.get("trusted_run", {}).get("observer_version", 1) == 2
        visible: dict[str, ToolResult] = {}
        if cited:
            state = self._workspace_view(state)
            prior_facts, tool_output, visible = _cited_inputs(state, results)
        else:
            prior_facts = recent_tool_facts(state, {r.call_id for r in results})
            tool_output = "\n\n".join(
                f"TOOL {r.tool} call_id={r.call_id} ({'succeeded' if r.ok else 'failed'}) "
                f"workspace_version={r.metadata.get('workspace_version')} "
                f"error_type={r.failure.error_type if r.failure else None}\n{r.truncated(3000)}"
                for r in results
            )
        prior_verified = [
            f"{item.check_id}: {item.status} "
            f"[{evidence_context_status(item, state)}; "
            f"workspace_version={item.workspace_version}; evidence_id={item.id}]"
            for item in state.get("evidence", [])
            if not item.agent_initiated
        ]
        failure_brief = build_failure_brief(state)
        decision, usage = self._call_structured(
            system=prompts.CITING_OBSERVER if cited else prompts.OBSERVER,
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
        submission_step = step is not None and step_requires_submission(
            step.description, step.expected_tool
        )
        feedback = ""
        if submitted:
            # Early submission goes to the gate, but cannot prove an unrelated open step.
            submission_ready = (
                all_ok
                and (not cited or step is None or submission_step)
                and self._prior_steps_complete(plan, step.id if step else None)
            )
            observation.step_satisfied = submission_ready
            observation.verdict = Verdict.FINISH if submission_ready else Verdict.CONTINUE
            if submission_ready:
                observation.evidence = prior_verified[-6:]
                observation.concerns = []
        elif submission_step:
            # 最终步骤明确要求提交时，额外测试再成功也不能冒充提交动作。
            observation.step_satisfied = False
            observation.verdict = Verdict.CONTINUE
        elif cited and observation.step_satisfied:
            refs = observation.evidence
            if not refs:
                feedback = "Missing step evidence. Check the current target before proceeding."
            elif any(ref not in visible for ref in refs):
                feedback = "Invalid or stale step evidence. Recheck the relevant files or tests."
            else:
                latest = self._workspace_view(state)
                if not all(current(latest, visible[ref]) for ref in refs):
                    feedback = "Step evidence changed during observation. Recheck the target."
            if feedback:
                observation.step_satisfied = False
                observation.evidence = []
                observation.summary = feedback
                observation.concerns.append(feedback)
                if observation.verdict is Verdict.FINISH:
                    observation.verdict = Verdict.CONTINUE
        plan = observed_plan(plan, observation, results, legacy_adjacent=not cited)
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
        if feedback:
            updates["review_feedback"] = feedback
        updates["progress"] = state.get("progress", ProgressSignal()).model_copy(
            update={"completed_step": step is not None and observation.step_satisfied}
        )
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
