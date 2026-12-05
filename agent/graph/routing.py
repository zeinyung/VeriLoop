"""状态图的纯路由规则；不修改状态，也不执行副作用。"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from agent.config import Settings
from agent.graph.nodes.recovery import terminal_reason
from agent.graph.state import AgentState
from agent.graph.verification import CompletionGate
from agent.graph.verification_types import RecoveryDecision


class GraphRoutes:
    def __init__(self, settings: Settings, gate: CompletionGate) -> None:
        self.settings = settings
        self.gate = gate

    def after_start(self, state: AgentState) -> str:
        return "halt" if terminal_reason(state, self.settings) else "ground"

    def before_plan(self, state: AgentState) -> str:
        return "halt" if terminal_reason(state, self.settings) else "plan"

    def before_act(self, state: AgentState) -> str:
        return (
            "halt"
            if terminal_reason(state, self.settings) or state.get("program_stop_reason")
            else "act"
        )

    def after_act(self, state: AgentState) -> str:
        message = state["messages"][-1]
        # 即使模型请求后预算耗尽，也必须先为所有调用生成失败 ToolMessage。
        if isinstance(message, AIMessage) and message.tool_calls:
            return "tools"
        if terminal_reason(state, self.settings):
            return "halt"
        return "act"

    def after_tools(self, state: AgentState) -> str:
        if terminal_reason(state, self.settings, check_iterations=False):
            return "halt"
        return "observe"

    def after_observe(self, state: AgentState) -> str:
        return (
            "halt"
            if terminal_reason(state, self.settings, check_iterations=False)
            else "completion"
        )

    def after_completion(self, state: AgentState) -> str:
        if state.get("finished"):
            return "summarise"
        if terminal_reason(state, self.settings):
            return "halt"
        if state.get("program_stop_reason"):
            return "halt"
        if state.get("submission_revalidation_pending"):
            return "completion"
        if state.get("recovery_trigger") is not None:
            return "recovery_judge"
        return "act"

    def after_recovery(self, state: AgentState) -> str:
        if terminal_reason(state, self.settings):
            return "halt"
        if (
            state.get("recovery_decision") is RecoveryDecision.REPLAN
            and state.get("replans", 0) < self.settings.max_replans
        ):
            return "replan"
        return "act"
