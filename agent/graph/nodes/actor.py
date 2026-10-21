"""Actor 只请求模型并记录 AIMessage，不再执行工具或拼接供应商消息块。"""

from langchain_core.messages import HumanMessage

from agent import prompts
from agent.graph.nodes.common import ModelNode
from agent.graph.state import AgentState, merge_usage, note
from agent.observability.events import EventType
from agent.types import RunStatus, StepStatus
from agent.utils import truncate

MAX_IDLE_TURNS = 2


class ActorNode(ModelNode):
    def __call__(self, state: AgentState) -> AgentState:
        plan = state["plan"].model_copy(deep=True)
        step = plan.current
        if step is not None:
            step.status = StepStatus.ACTIVE
            step.attempts += 1
        iteration = state.get("iterations", 0) + 1
        self.d.bus.emit(
            EventType.STEP_STARTED,
            step=step.description if step else "(no step)",
            step_id=step.id if step else None,
            iteration=iteration,
        )
        response = self._complete(
            system=prompts.actor_system(str(self.d.ctx.workspace.root)),
            messages=list(state["messages"]),
            tools=self.d.tools,
            label="act",
        )
        if response.text:
            self.d.bus.emit(EventType.THOUGHT, text=truncate(response.text, 1200))
        message = response.as_message()
        updates = AgentState(
            iterations=iteration,
            usage=merge_usage(state, response.usage),
            status=RunStatus.ACTING,
            plan=plan,
            messages=[message],
            last_results=[],
            submission_accepted=False,
        )
        if message.tool_calls:
            updates["idle_turns"] = 0
            return updates
        idle = state.get("idle_turns", 0) + 1
        updates["idle_turns"] = idle
        if idle >= MAX_IDLE_TURNS:
            updates["summary"] = response.text
            updates["history"] = note(
                state, "stopped calling tools without verified completion"
            )
            return updates
        updates["messages"] = [
            message,
            HumanMessage(
                content="You did not call a tool. If the task is finished, call submit_result "
                "with what you did and how you verified it. Otherwise call the next tool."
            ),
        ]
        updates["history"] = note(state, "no tool call - nudged the agent back to the plan")
        return updates
