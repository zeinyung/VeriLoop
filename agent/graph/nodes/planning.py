"""初次规划与重规划。两者共用计划解析、已完成步骤和事实依据。"""

from langchain_core.messages import HumanMessage

from agent import prompts
from agent.graph.nodes.common import ModelNode
from agent.graph.state import AgentState, merge_usage, note
from agent.llm.base import LLMResponse
from agent.observability.events import EventType
from agent.types import Plan, RunStatus, Step, StepStatus
from agent.utils import parse_json_object, truncate


class PlanningNodes(ModelNode):
    def plan(self, state: AgentState) -> AgentState:
        response = self._call(
            system=prompts.PLANNER,
            user=prompts.planner_user(
                state["task"], state.get("context", ""), state.get("memories", "")
            ),
            model=self.d.settings.planner_model,
            label="plan",
        )
        plan = self._parse_plan(state["task"], response)
        self.d.bus.emit(
            EventType.PLAN_CREATED,
            steps=[s.description for s in plan.steps],
            assumptions=plan.assumptions,
        )
        return AgentState(
            plan=plan,
            messages=[HumanMessage(content=self._opening_brief(state, plan))],
            usage=merge_usage(state, response.usage),
            status=RunStatus.ACTING,
            history=note(state, f"planned {len(plan.steps)} step(s)"),
        )

    def replan(self, state: AgentState) -> AgentState:
        current = state["plan"]
        response = self._call(
            system=prompts.REPLANNER,
            user=prompts.replanner_user(
                state["task"],
                current,
                evidence=state.get("evidence", []),
                recovery_results=state.get("recovery_results", []),
                history=state.get("history", []),
            ),
            model=self.d.settings.planner_model,
            label="replan",
        )
        revised = self._parse_plan(state["task"], response)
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
        message = HumanMessage(
            content="The plan has been revised. Remaining steps:\n"
            + prompts.render_plan(revised)
            + "\n\nContinue from the first unfinished step."
        )
        return AgentState(
            plan=revised,
            messages=[message],
            replans=state.get("replans", 0) + 1,
            usage=merge_usage(state, response.usage),
            status=RunStatus.ACTING,
            history=note(state, f"revised the plan (revision {revised.revision})"),
        )

    def _parse_plan(self, task: str, response: LLMResponse) -> Plan:
        payload = parse_json_object(response.text)
        if not payload or not isinstance(payload.get("steps"), list):
            self.d.bus.emit(
                EventType.WARNING,
                message="planner did not return usable JSON; falling back to a single step",
            )
            return Plan(
                goal=task,
                steps=[Step(description=task, rationale="planner output was unparseable")],
            )
        steps: list[Step] = []
        for raw in payload["steps"][:8]:
            if isinstance(raw, str):
                steps.append(Step(description=raw))
            elif isinstance(raw, dict) and raw.get("description"):
                steps.append(
                    Step(
                        description=str(raw["description"]),
                        rationale=str(raw.get("rationale", "")),
                        expected_tool=raw.get("expected_tool"),
                    )
                )
        assumptions = [str(a) for a in payload.get("assumptions", []) if a]
        return Plan(
            goal=task, steps=steps or [Step(description=task)], assumptions=assumptions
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
