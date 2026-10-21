"""构建规划、决策、ToolNode 执行、独立观察与重规划的状态图。"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph

from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.actor import MAX_IDLE_TURNS
from agent.graph.nodes.common import over_budget
from agent.graph.state import AgentState, note
from agent.graph.verification import CheckSpec, CompletionGate, build_required_checks
from agent.types import RunStatus, Verdict

__all__ = ["build_graph", "over_budget"]


def build_graph(deps: Deps, *, required_checks: list[CheckSpec] | None = None) -> Any:
    nodes = Nodes(deps)
    settings = deps.settings
    gate = CompletionGate(deps.ctx, required_checks if required_checks is not None
                          else build_required_checks(deps.ctx.workspace.root))

    def completion(state: AgentState) -> AgentState:
        plan = state.get("plan")
        return gate.evaluate(state, execute=bool(plan and plan.complete)
                             and all(result.ok for result in state.get("last_results", [])))

    def finalize(state: AgentState) -> AgentState:
        return gate.evaluate(state, final=True)

    def halt(state: AgentState) -> AgentState:
        reason = over_budget(state, settings) or "the run was stopped"
        return AgentState(
            error=reason, status=RunStatus.ABORTED, history=note(state, f"halted: {reason}")
        )

    def before_act(state: AgentState) -> str:
        return "halt" if over_budget(state, settings) else "act"

    def route_after_act(state: AgentState) -> str:
        message = state["messages"][-1]
        # 即使模型请求后预算耗尽，也必须先为所有调用生成失败 ToolMessage。
        if isinstance(message, AIMessage) and message.tool_calls:
            return "tools"
        if over_budget(state, settings):
            return "halt"
        return "finalize" if state.get("idle_turns", 0) >= MAX_IDLE_TURNS else "act"

    def after_tools(state: AgentState) -> str:
        if over_budget(state, settings, check_iterations=False):
            return "halt"
        return "observe"

    def route_after_completion(state: AgentState) -> str:
        if state.get("finished"):
            return "summarise"
        if over_budget(state, settings):
            return "halt"
        plan = state.get("plan")
        if plan is not None and plan.complete and not any(
            check.required for check in gate.required_checks
        ):
            return "finalize"
        observation = state.get("last_observation")
        if (
            observation is not None
            and observation.verdict is Verdict.REPLAN
            and state.get("replans", 0) < settings.max_replans
        ):
            return "replan"
        return "act"

    graph = StateGraph(AgentState)
    for name, node in (
        ("ground", nodes.ground),
        ("plan", nodes.plan),
        ("replan", nodes.replan),
        ("act", nodes.act),
        ("tools", nodes.tools),
        ("collect_results", nodes.collect_results),
        ("observe", nodes.observe),
        ("completion", completion),
        ("finalize", finalize),
        ("summarise", nodes.summarise),
        ("halt", halt),
    ):
        graph.add_node(name, node)
    graph.set_entry_point("ground")
    graph.add_edge("ground", "plan")
    graph.add_conditional_edges("plan", before_act, {"act": "act", "halt": "halt"})
    graph.add_conditional_edges("replan", before_act, {"act": "act", "halt": "halt"})
    graph.add_edge("tools", "collect_results")
    graph.add_conditional_edges(
        "collect_results", after_tools, {"observe": "observe", "halt": "halt"}
    )
    graph.add_edge("observe", "completion")
    graph.add_edge("halt", "finalize")
    graph.add_edge("finalize", "summarise")
    graph.add_edge("summarise", END)
    graph.add_conditional_edges(
        "act", route_after_act,
        {"tools": "tools", "act": "act", "finalize": "finalize", "halt": "halt"},
    )
    graph.add_conditional_edges(
        "completion", route_after_completion,
        {"act": "act", "replan": "replan", "summarise": "summarise", "halt": "halt",
         "finalize": "finalize"},
    )
    return graph.compile()
