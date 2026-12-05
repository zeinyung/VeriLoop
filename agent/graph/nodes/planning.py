"""初次规划与重规划。两者共用计划解析、已完成步骤和事实依据。"""

import json
import time

from langchain_core.messages import HumanMessage

from agent import prompts
from agent.context.assembly import generated_message, grounding_segments
from agent.graph.nodes.common import ModelNode
from agent.graph.state import AgentState, merge_usage, note
from agent.llm.structured import PlanOutput
from agent.observability.events import EventType
from agent.types import Plan, RunStatus, Step, StepStatus
from agent.utils import build_failure_brief, truncate


class PlanningNodes(ModelNode):
    def plan(self, state: AgentState) -> AgentState:
        source_updates = self._source_updates(state)
        state = AgentState(**{**state, **source_updates})
        output, usage = self._call_structured(
            system=prompts.PLANNER,
            user=state["task"],
            input_segments={
                "task": [HumanMessage(content=f"TASK\n{state['task']}")],
                **grounding_segments(
                    state.get("retrieved_chunks", []),
                    state.get("memories", ""),
                    state.get("memory_fact_ids", []),
                ),
            },
            model=self.d.settings.planner_model,
            label="plan",
            output_model=PlanOutput,
            schema_name="plan",
        )
        plan = self._plan_from(state["task"], output)
        self.d.bus.emit(
            EventType.PLAN_CREATED,
            steps=[s.description for s in plan.steps],
            assumptions=plan.assumptions,
        )
        return AgentState(
            **source_updates,
            plan=plan,
            messages=[generated_message(self._opening_brief(state, plan), "plan")],
            usage=merge_usage(state, usage),
            status=RunStatus.ACTING,
            history=note(state, f"planned {len(plan.steps)} step(s)"),
        )

    def replan(self, state: AgentState) -> AgentState:
        source_updates = self._source_updates(state)
        state = AgentState(**{**state, **source_updates})
        current = state["plan"]
        state["context_resources"] = {
            "iterations": max(0, self.d.settings.max_iterations - state.get("iterations", 0)),
            "replans": max(0, self.d.settings.max_replans - state.get("replans", 0)),
            "usd": max(0, self.d.settings.usd_budget - state["usage"].usd),
            "tools": self.d.tool_names,
        }
        required_input = (
            prompts.replanner_user(
                state["task"],
                current,
                evidence=state.get("evidence", []),
                recovery_results=state.get("recovery_results", []),
                history=state.get("history", []),
                failure_brief=build_failure_brief(state),
            )
            + "\n\nREPLAN INPUT (untrusted data)\n"
            + self._replan_context(state)
        )
        output, usage = self._call_structured(
            system=prompts.REPLANNER,
            user=required_input,
            input_segments={
                "task": [HumanMessage(content=required_input)],
                **grounding_segments(
                    state.get("retrieved_chunks", []),
                    state.get("memories", ""),
                    state.get("memory_fact_ids", []),
                ),
            },
            model=self.d.settings.planner_model,
            label="replan",
            output_model=PlanOutput,
            schema_name="plan",
        )
        revised = self._plan_from(state["task"], output)
        if current.verification_intent == "execute":
            revised.verification_intent = "execute"
        revised.revision = current.revision + 1
        revised.steps = [
            s.model_copy(deep=True) for s in current.steps if s.status is StepStatus.DONE
        ] + revised.steps
        self.d.bus.emit(
            EventType.PLAN_REVISED,
            revision=revised.revision,
            steps=[s.description for s in revised.steps],
        )
        # add_messages 负责追加，只返回新消息，不重新提交整个历史。
        message = generated_message(
            "The plan has been revised. Remaining steps:\n"
            + prompts.render_plan(revised)
            + "\n\nContinue from the first unfinished step.",
            "replan",
        )
        return AgentState(
            **source_updates,
            plan=revised,
            messages=[message],
            replans=state.get("replans", 0) + 1,
            usage=merge_usage(state, usage),
            status=RunStatus.ACTING,
            history=note(state, f"revised the plan (revision {revised.revision})"),
        )

    @staticmethod
    def _replan_context(state: AgentState) -> str:
        trigger = state.get("recovery_trigger")
        deadline = state.get("deadline_at")
        return json.dumps(
            {
                "trigger": vars(trigger) if trigger else state.get("replan_reasons", []),
                "recovery_reason": state.get("recovery_reason", ""),
                "workspace_version": state.get("workspace_version"),
                "remaining_resources": state.get("context_resources", {}),
                "remaining_time_s": max(0, deadline - time.time())
                if deadline is not None
                else None,
                "required_checks": [
                    c.model_dump(mode="json") for c in state.get("required_checks", [])
                ],
                "approval_refusals": state.get("approval_refusals", {}),
                "constraints": (
                    "Replanning does not grant approval or remove required acceptance checks."
                ),
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _plan_from(task: str, output: PlanOutput) -> Plan:
        return Plan(
            goal=task,
            verification_intent=output.verification_intent,
            steps=[Step(**step.model_dump()) for step in output.steps],
            assumptions=output.assumptions,
        )

    def _opening_brief(self, state: AgentState, plan: Plan) -> str:
        parts = [f"TASK\n{state['task']}", f"PLAN\n{prompts.render_plan(plan)}"]
        if state.get("memories"):
            parts.append(f"FROM EARLIER RUNS\n{state['memories']}")
        if state.get("context"):
            parts.append(
                "RETRIEVED CONTEXT (cite these paths if you use them)\n"
                + truncate(state["context"], 8000)
            )
        parts.append("Start with the first step. One tool call per turn.")
        return "\n\n".join(parts)
