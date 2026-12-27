"""声明状态图的节点与边；节点行为分别位于 ``agent.graph.nodes``。"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime

from agent.checks import TaskContract
from agent.graph.check_runner import build_required_checks
from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.approval import ApprovalNode
from agent.graph.nodes.common import over_budget
from agent.graph.nodes.completion import CompletionNodes
from agent.graph.nodes.context_prepare import ContextPrepareNode
from agent.graph.nodes.decisions import StepReview, StrategyDecision
from agent.graph.nodes.lifecycle import LifecycleNodes
from agent.graph.nodes.recovery import RecoveryNode
from agent.graph.nodes.reviewer import ChecklistReviewer, CheckPlanner
from agent.graph.routing import GraphRoutes
from agent.graph.state import AgentState
from agent.graph.verification import CompletionGate
from agent.graph.verification_types import CheckSpec
from agent.memory.runtime import MemoryRuntime

__all__ = ["build_graph", "over_budget"]


def build_graph(
    deps: Deps,
    *,
    required_checks: list[CheckSpec] | None = None,
    evidence_gate: bool | None = None,
    event_replanning: bool | None = None,
    checkpointer: Any | None = None,
    protected_snapshot: dict[str, object] | None = None,
    contract: TaskContract | None = None,
) -> Any:
    """构建状态图；两个消融因子只供 P8 评测使用，默认跟随配置。"""
    settings = deps.settings
    gate_enabled = settings.evidence_gate if evidence_gate is None else evidence_gate
    replan_enabled = settings.event_replanning if event_replanning is None else event_replanning
    memory_runtime = _memory_runtime(deps)
    gate = CompletionGate(
        deps.ctx,
        required_checks
        if required_checks is not None
        else build_required_checks(deps.ctx.workspace.root),
        reviewer=ChecklistReviewer(deps),
        protected_snapshot=protected_snapshot,
        contract=contract,
    )

    core = Nodes(deps)
    lifecycle = LifecycleNodes(deps)
    completion = CompletionNodes(
        deps,
        gate,
        memory_runtime=memory_runtime,
        gate_enabled=gate_enabled,
        replan_enabled=replan_enabled,
    )
    routes = GraphRoutes(settings, gate)

    graph = StateGraph(AgentState)

    def checkpoint_usage(node: Any, needs_runtime: bool):
        def run(state: AgentState, runtime: Runtime) -> AgentState:
            updates = node(state, runtime=runtime) if needs_runtime else node(state)
            ledger = deps.ctx.scratch.get("usage_ledger")
            if "usage" in updates and ledger is not None:
                updates["usage_receipt_count"] = len(ledger.receipts)
            return updates

        return run

    for name, node in (
        ("start", lifecycle.start),
        ("ground", core.ground),
        ("strategy_decision", StrategyDecision(deps)),
        ("step_review", StepReview(deps)),
        ("plan", core.plan),
        ("replan", core.replan),
        ("act", core.act),
        ("context_prepare", ContextPrepareNode(deps)),
        ("approval", ApprovalNode(deps)),
        ("execute_tools", core.tools),
        ("collect_results", core.collect_results),
        ("observe", core.observe),
        ("check_planner", CheckPlanner(deps)),
        ("completion", completion.completion),
        ("recovery_judge", RecoveryNode(deps)),
        ("finalize", completion.finalize),
        ("summarise", core.summarise),
        ("halt", lifecycle.halt),
    ):
        graph.add_node(name, checkpoint_usage(node, node is core.tools))

    graph.set_entry_point("start")
    graph.add_conditional_edges("start", routes.after_start, {"halt": "halt", "ground": "ground"})
    graph.add_conditional_edges(
        "ground", routes.before_plan, {"plan": "plan", "act": "context_prepare", "halt": "halt"}
    )
    graph.add_conditional_edges(
        "plan", routes.before_act, {"act": "context_prepare", "halt": "halt"}
    )
    graph.add_conditional_edges(
        "replan", routes.before_act, {"act": "context_prepare", "halt": "halt"}
    )
    graph.add_edge("approval", "execute_tools")
    graph.add_conditional_edges(
        "context_prepare", routes.before_act, {"act": "act", "halt": "halt"}
    )
    graph.add_edge("execute_tools", "collect_results")
    graph.add_conditional_edges(
        "collect_results",
        routes.after_tools,
        {
            "strategy_decision": "strategy_decision",
            "step_review": "step_review",
            "observe": "observe",
            "check_planner": "check_planner",
            "completion": "completion",
            "halt": "halt",
        },
    )
    graph.add_conditional_edges(
        "observe",
        routes.after_observe,
        {"check_planner": "check_planner", "completion": "completion", "halt": "halt"},
    )
    graph.add_conditional_edges(
        "check_planner",
        lambda state: "halt" if state.get("program_stop_reason") else "completion",
        {"completion": "completion", "halt": "halt"},
    )
    graph.add_edge("step_review", "completion")
    graph.add_conditional_edges(
        "strategy_decision",
        lambda state: "plan" if state.get("pending_upgrade") else routes.before_act(state),
        {"plan": "plan", "act": "context_prepare", "halt": "halt"},
    )
    graph.add_edge("halt", "finalize")
    graph.add_edge("finalize", "summarise")
    graph.add_edge("summarise", END)
    graph.add_conditional_edges(
        "act",
        routes.after_act,
        {
            "tools": "approval",
            "act": "context_prepare",
            "finalize": "finalize",
            "halt": "halt",
        },
    )
    graph.add_conditional_edges(
        "completion",
        routes.after_completion,
        {
            "check_planner": "check_planner",
            "completion": "completion",
            "act": "context_prepare",
            "recovery_judge": "recovery_judge",
            "summarise": "summarise",
            "halt": "halt",
            "finalize": "finalize",
        },
    )
    graph.add_conditional_edges(
        "recovery_judge",
        routes.after_recovery,
        {
            "act": "context_prepare",
            "strategy_decision": "strategy_decision",
            "plan": "plan",
            "replan": "replan",
            "halt": "halt",
        },
    )
    return graph.compile(checkpointer=checkpointer)


def _memory_runtime(deps: Deps) -> MemoryRuntime | None:
    """自动通道只在配置允许时接线；候选进 inbox，不写 OpenViking。"""
    settings = deps.settings
    if deps.memory is None or settings.memory_capture_mode != "run_end":
        return None
    from agent.memory.inbox import MemoryInbox
    from agent.memory.trace import MemoryTrace

    inbox = MemoryInbox(settings.effective_memory_state_path, max_attempts=2)
    trace = MemoryTrace(
        settings.trace_dir,
        trace_id=deps.ctx.run_id,
        retention_days=settings.memory_trace_retention_days,
    )
    return MemoryRuntime(
        deps.llm,
        deps.ctx,
        deps.bus,
        inbox=inbox,
        trace=trace,
        max_events=settings.memory_max_events,
        model=settings.model,
    )
