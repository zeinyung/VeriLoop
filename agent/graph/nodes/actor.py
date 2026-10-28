"""Actor 请求模型、记录轮次，并为可能的工具审批建立快照。"""

import time

from langchain_core.messages import HumanMessage

from agent import prompts
from agent.graph.nodes.approval import preference_approval_targets
from agent.graph.nodes.common import ModelNode
from agent.graph.nodes.recovery import record_terminal_round
from agent.graph.state import AgentState, merge_usage, note
from agent.graph.verification import ProgressSignal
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
            updates["approval_deadline_at"] = (
                time.time() + self.d.settings.approval_timeout_s
            )
            updates["preference_approval_targets"] = preference_approval_targets(
                message, self.d
            )
            return updates
        idle = state.get("idle_turns", 0) + 1
        updates["idle_turns"] = idle
        if idle >= MAX_IDLE_TURNS:
            updates["summary"] = response.text
            updates["history"] = note(
                state, "stopped calling tools without verified completion"
            )
        else:
            updates["messages"] = [
                message,
                HumanMessage(
                    content="You did not call a tool. If the task is finished, call submit_result "
                    "with what you did and how you verified it. Otherwise call the next tool."
                ),
            ]
            updates["history"] = note(
                state, "no tool call - nudged the agent back to the plan"
            )

        # Prose 轮不经过 Observer/gate；清空轮次信号，禁止复用旧正进展。
        updates["progress"] = ProgressSignal()
        updates.update(record_terminal_round(AgentState(**{**state, **updates})))
        # 空响应不能抹掉已有摘要；两次 prose 本身不再拥有终止力。
        if not updates.get("summary") and state.get("summary"):
            updates["summary"] = state["summary"]
        return updates
