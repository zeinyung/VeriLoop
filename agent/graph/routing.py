"""状态图的纯路由规则；不修改状态，也不执行副作用。"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from agent.config import Settings
from agent.graph.nodes.recovery import record_terminal_round, terminal_reason
from agent.graph.replan_policy import evaluate
from agent.graph.state import AgentState
from agent.graph.strategy import cursor_plan, step_policy
from agent.graph.verification import CompletionGate
from agent.graph.verification_types import RecoveryDecision


class GraphRoutes:
    def __init__(self, settings: Settings, gate: CompletionGate) -> None:
        self.settings = settings
        self.gate = gate

    def after_start(self, state: AgentState) -> str:
        return "halt" if terminal_reason(state, self.settings) else "ground"

    def before_plan(self, state: AgentState) -> str:
        if terminal_reason(state, self.settings):
            return "halt"
        return "act" if state.get("active_strategy") == "react" else "plan"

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
        if terminal_reason(state, self.settings, check_iterations=False) or state.get(
            "program_stop_reason"
        ):
            return "halt"
        if state.get("upgrade_request"):
            return "strategy_decision"
        if step_policy(state):
            if state.get("step_request"):
                return "step_review"
            if (
                state["trusted_run"]["variant"] == "legacy_v2"
                and not state.get("submission")
                and state.get("plan")
                and state["plan"].current
                and state.get("last_results")
            ):
                terminal = record_terminal_round(
                    state, no_progress_rounds=self.settings.no_progress_rounds
                )
                projected = AgentState(**{**state, **terminal})
                trigger = evaluate(projected, self.settings.repeated_failure_threshold)
                if (
                    trigger
                    and trigger.rule in ("R2", "R4")
                    and not terminal_reason(projected, self.settings)
                ):
                    return "step_review"
            return self.after_observe(state)
        return "observe" if cursor_plan(state) is not None else self.after_observe(state)

    def after_observe(self, state: AgentState) -> str:
        if terminal_reason(state, self.settings, check_iterations=False) or state.get(
            "program_stop_reason"
        ):
            return "halt"
        if (
            state.get("acceptance_criteria")
            and state.get("submission")
            and not state.get("submission_revalidation_pending")
            and all(r.ok for r in state.get("last_results", []))
        ):
            return "check_planner"
        return "completion"

    def after_completion(self, state: AgentState) -> str:
        if state.get("finished"):
            return "summarise"
        if terminal_reason(state, self.settings):
            return "halt"
        if state.get("program_stop_reason"):
            return "halt"
        if state.get("proposal_feedback") and state.get("submission"):
            return "check_planner"
        if state.get("submission_revalidation_pending"):
            return "completion"
        if state.get("recovery_trigger") is not None:
            return "recovery_judge"
        return "act"

    def after_recovery(self, state: AgentState) -> str:
        if terminal_reason(state, self.settings) or state.get("program_stop_reason"):
            return "halt"
        if state.get("upgrade_request"):
            return "strategy_decision"
        if state.get("pending_upgrade"):
            return "plan"
        if (
            state.get("recovery_decision") is RecoveryDecision.REPLAN
            and state.get("active_strategy") != "react"
            and state.get("plan") is not None
            and state.get("replans", 0) < self.settings.max_replans
        ):
            return "replan"
        return "act"
