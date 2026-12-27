"""Actor 请求模型、记录轮次，并为可能的工具审批建立快照。"""

import time

from langchain_core.messages import HumanMessage, ToolMessage

from agent import prompts
from agent.context.act import build_act_segments
from agent.context.archive import OutputArchive, OutputRef
from agent.context.budget import latest_tool_tail
from agent.errors import ToolError
from agent.graph.nodes.approval import prepare_approvals
from agent.graph.nodes.common import ModelNode
from agent.graph.nodes.recovery import record_terminal_round
from agent.graph.plan_progress import start_attempt
from agent.graph.state import AgentState, merge_usage, note
from agent.graph.strategy import CONTROL_TOOLS, cursor_plan
from agent.graph.verification_types import ProgressSignal
from agent.observability.events import EventType
from agent.types import RunStatus
from agent.utils import truncate

MAX_IDLE_TURNS = 2


class ActorNode(ModelNode):
    def __call__(self, state: AgentState) -> AgentState:
        ##重新读取注入的文件片段对应的文件，文件发生变化则去除已改变的片段；根据记忆id重新读取记忆
        source_updates = self._source_updates(state)
        state = AgentState(**{**state, **source_updates})
        # A resume may enter Act directly from the checkpoint after context_prepare.
        for item in latest_tool_tail(list(state["messages"])):
            if isinstance(item, ToolMessage) and isinstance(item.artifact, dict):
                raw = item.artifact.get("metadata", {}).get("context_output")
                if raw:
                    ref = OutputRef.model_validate(raw)
                    if state.get("context_sources", {}).get(ref.source_id) != raw:
                        raise ToolError("context source is not authorized for this run")
                    OutputArchive(self.d.settings, self.d.ctx.run_id).read(ref)
        cursor = cursor_plan(state)
        plan = start_attempt(cursor) if cursor else None
        step = plan.current if plan else None
        iteration = state.get("iterations", 0) + 1
        self.d.bus.emit(
            EventType.STEP_STARTED,
            step=step.description if step else "Act",
            step_id=step.id if step else None,
            iteration=iteration,
        )
        response = self._complete(
            system=prompts.actor_system(
                str(self.d.ctx.workspace.root),
                planned=step is not None,
                check_planner=bool(state.get("acceptance_criteria")),
                fixed_evaluation=state.get("trusted_run", {}).get("fixed_evaluation", False),
            ),
            segments=build_act_segments(
                state, plan or state.get("plan"), self.d.settings, enabled_tools=self.d.tool_names
            ),
            tools=self.d.actor_tools(state),
            label="act",
        )
        if response.text:
            self.d.bus.emit(EventType.THOUGHT, text=truncate(response.text, 1200))
        message = response.as_message()
        updates = AgentState(
            **source_updates,
            iterations=iteration,
            usage=merge_usage(state, response.usage),
            status=RunStatus.ACTING,
            last_observation=None,
            progress=ProgressSignal(),
            messages=[message],
            last_results=[],
            submission_accepted=False,
        )
        if plan is not None and not any(c["name"] in CONTROL_TOOLS for c in message.tool_calls):
            updates["plan"] = plan
        if state.get("review_feedback"):
            updates["review_feedback"] = ""
        if message.tool_calls:
            updates["idle_turns"] = 0
            deadline = time.time() + self.d.settings.approval_timeout_s
            updates["approval_deadline_at"] = deadline
            updates["approval_batch"] = prepare_approvals(message, self.d, deadline)
            return updates
        idle = state.get("idle_turns", 0) + 1
        updates["idle_turns"] = idle
        if idle >= MAX_IDLE_TURNS:
            updates["summary"] = response.text
            updates["history"] = note(state, "stopped calling tools without verified completion")
        else:
            updates["messages"] = [
                message,
                HumanMessage(
                    content="You did not call a tool. If the task is finished, call submit_result "
                    "with what you did and how you verified it. Otherwise call the next tool."
                ),
            ]
            updates["history"] = note(state, "no tool call - requested a tool action")

        # Prose 轮不经过 Observer/gate；清空轮次信号，禁止复用旧正进展。
        updates.update(record_terminal_round(AgentState(**{**state, **updates})))
        # 空响应不能抹掉已有摘要；两次 prose 本身不再拥有终止力。
        if not updates.get("summary") and state.get("summary"):
            updates["summary"] = state["summary"]
        return updates
