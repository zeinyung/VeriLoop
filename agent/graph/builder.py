"""构建规划、决策、ToolNode 执行、独立观察与重规划的状态图。"""

from __future__ import annotations

import json
import time
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, StateGraph

from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.common import over_budget
from agent.graph.nodes.tools import approval as approve_tools
from agent.graph.nodes.tools import preference_approval_targets
from agent.graph.recovery import (
    RecoveryJudge,
    record_terminal_round,
    record_tool_batch,
    terminal_reason,
)
from agent.graph.replan_policy import evaluate, record_round, suppressed_trigger
from agent.graph.state import AgentState, note
from agent.graph.verification import (
    CheckSpec,
    CompletionDecision,
    CompletionGate,
    ProgressSignal,
    RecoveryDecision,
    build_required_checks,
)
from agent.observability.events import EventType
from agent.types import RunStatus, StepStatus, ToolResult, Verdict

__all__ = ["build_graph", "over_budget"]


def build_graph(
    deps: Deps,
    *,
    required_checks: list[CheckSpec] | None = None,
    evidence_gate: bool | None = None,
    event_replanning: bool | None = None,
    checkpointer: Any | None = None,
) -> Any:
    """构建状态图；两个消融因子只供 P8 评测使用，默认跟随配置（全开）。"""
    nodes = Nodes(deps)
    settings = deps.settings
    gate_enabled = settings.evidence_gate if evidence_gate is None else evidence_gate
    replan_enabled = (
        settings.event_replanning if event_replanning is None else event_replanning
    )
    gate = CompletionGate(deps.ctx, required_checks if required_checks is not None
                          else build_required_checks(deps.ctx.workspace.root))
    judge = RecoveryJudge(deps)

    def start(state: AgentState) -> AgentState:
        updates = AgentState(
            deadline_at=(state.get("deadline_at") if state.get("deadline_at") is not None
                         else time.time() + settings.task_timeout)
        )
        watcher = deps.ctx.scratch.get("workspace_watcher")
        if watcher is not None and not state.get("digest_history"):
            updates.update(
                workspace_version=watcher.workspace_version,
                workspace_digest=watcher.workspace_digest,
                digest_history=[watcher.workspace_digest],
            )
        return updates

    def before_plan(state: AgentState) -> str:
        return "halt" if terminal_reason(state, settings) else "plan"

    def collect_results(state: AgentState) -> AgentState:
        return {**nodes.collect_results(state), **record_tool_batch(state)}

    def act(state: AgentState) -> AgentState:
        updates = nodes.act(state)
        message = updates["messages"][0]
        if isinstance(message, AIMessage) and not message.tool_calls:
            # Prose 轮不经过 Observer/gate；先清空轮次信号，禁止复用旧正进展。
            updates["progress"] = ProgressSignal()
            updates.update(record_terminal_round(AgentState(**{**state, **updates})))
            # 空响应不能抹掉已有摘要；两次 prose 本身不再拥有终止力。
            if not updates.get("summary") and state.get("summary"):
                updates["summary"] = state["summary"]
        elif isinstance(message, AIMessage) and message.tool_calls:
            updates["approval_deadline_at"] = time.time() + settings.approval_timeout_s
            updates["preference_approval_targets"] = preference_approval_targets(message, deps)
        return updates

    def approval(state: AgentState) -> AgentState:
        if terminal_reason(state, settings, check_iterations=False):
            return AgentState(approval_refusals={})
        return approve_tools(state, deps)

    def tools(state: AgentState) -> AgentState:
        reason = terminal_reason(state, settings, check_iterations=False)
        if reason is None:
            return nodes.tools(state)
        # 已发出的调用必须全部有对应 ToolMessage，硬状态时不执行副作用。
        message = state["messages"][-1]
        assert isinstance(message, AIMessage)
        results = [ToolResult(call_id=call["id"], tool=call["name"], ok=False, error=reason)
                   for call in message.tool_calls]
        for call, result in zip(message.tool_calls, results, strict=True):
            deps.bus.emit(EventType.TOOL_CALLED, call_id=call["id"], tool=call["name"],
                          arguments=call["args"])
            deps.bus.emit(EventType.TOOL_RESULT, call_id=result.call_id,
                          tool_call_id=result.call_id, tool=result.tool, ok=False,
                          duration_ms=0, exit_code=None, evidence_id=None, preview=reason)
        return AgentState(
            last_results=results,
            messages=[ToolMessage(content=reason, tool_call_id=result.call_id,
                                  name=result.tool, status="error", artifact=result.model_dump())
                      for result in results],
        )

    def completion(state: AgentState) -> AgentState:
        plan = state.get("plan")
        observation = state.get("last_observation")
        results = list(state.get("last_results", []))
        if gate_enabled:
            updates = gate.evaluate(
                state, execute=bool(plan and plan.complete)
                and all(result.ok for result in results)
            )
        else:
            # P8-1 消融基线（组 A/C）：不执行可信检查，只按 P1-3 之前的
            # “观察者判定完成或计划走完”语义收尾，结论固定为 unverified。
            finished = bool(
                (observation is not None and observation.verdict is Verdict.FINISH)
                or (plan is not None and plan.complete)
            )
            updates = AgentState(
                completion=CompletionDecision(
                    allowed=finished,
                    status="unverified",
                    reasons=["evidence gate disabled (ablation baseline)"],
                    evidence_ids=[],
                )
            )
            if finished:
                updates.update(finished=True, status=RunStatus.SUCCEEDED)
        # 策略需要原始本批结果，但返回通道仍遵循 gate 的清空结果。
        current = AgentState(**{**state, **updates, "last_results": results})
        updates.update(record_terminal_round(current))
        current.update(updates)
        current["last_results"] = results
        updates["recovery_trigger"] = None
        updates["recovery_results"] = list(results)
        observation = current.get("last_observation")
        if observation is not None and observation.step_id and current.get("plan"):
            attempted = next((step for step in current["plan"].steps
                              if step.id == observation.step_id), None)
            if attempted is not None and attempted.status is StepStatus.FAILED:
                # Observer 已推进游标；策略仍评估刚尝试的步骤，不修改真实计划。
                policy_plan = current["plan"].model_copy(deep=True)
                for step in policy_plan.steps:
                    if step.id == attempted.id:
                        step.status = StepStatus.ACTIVE
                current["plan"] = policy_plan
        if observation is not None and observation.verdict is Verdict.GIVE_UP:
            updates["give_up_suggested"] = True
        stop = terminal_reason(current, settings)
        if not current.get("finished") and stop:
            updates["program_stop_reason"] = stop
        elif not current.get("finished") and replan_enabled:
            trigger = evaluate(current)
            suppressed = suppressed_trigger(current)
            if suppressed is not None:
                updates["give_up_suggested"] = True
                deps.bus.emit(
                    EventType.REPLAN_SUPPRESSED, trigger_key=suppressed.trigger_key,
                    rule=suppressed.rule, reason="trigger limit reached",
                    trigger_count=current.get("replan_reasons", []).count(suppressed.trigger_key),
                    give_up_suggested=True, workspace_version=current.get("workspace_version", 0),
                )
            elif trigger is not None:
                updates["recovery_trigger"] = trigger
                updates["replan_reasons"] = [
                    *current.get("replan_reasons", []), trigger.trigger_key,
                ]
        # evaluate 必须先于 record_round；否则本轮新证据会被提前消费。
        updates.update(record_round(current))
        return updates

    def finalize(state: AgentState) -> AgentState:
        if not gate_enabled:
            # 消融基线没有可信检查可跑；halt/finished 的状态已由前面的节点定好。
            return AgentState()
        return gate.evaluate(state, final=True)

    def halt(state: AgentState) -> AgentState:
        reason = terminal_reason(state, settings) or state.get("program_stop_reason")
        reason = reason or "the run was stopped"
        stalled = reason.startswith(("condition A:", "condition B:"))
        error = reason
        if stalled:
            completion = state.get("completion")
            conclusion = completion.status if completion else "unverified"
            error = (
                f"{conclusion}: missing_checks="
                f"{json.dumps(completion.missing_checks if completion else [])}; "
                f"invalid_checks={json.dumps(completion.invalid_checks if completion else [])}; "
                f"{reason}"
            )
        return AgentState(
            error=error, status=RunStatus.FAILED if stalled else RunStatus.ABORTED,
            program_stop_reason=reason,
            recovery_decision=None, history=note(state, f"halted: {reason}")
        )

    def before_act(state: AgentState) -> str:
        return "halt" if terminal_reason(state, settings) else "act"

    def route_after_act(state: AgentState) -> str:
        message = state["messages"][-1]
        # 即使模型请求后预算耗尽，也必须先为所有调用生成失败 ToolMessage。
        if isinstance(message, AIMessage) and message.tool_calls:
            return "tools"
        if terminal_reason(state, settings):
            return "halt"
        return "act"

    def after_tools(state: AgentState) -> str:
        if terminal_reason(state, settings, check_iterations=False):
            return "halt"
        return "observe"

    def after_observe(state: AgentState) -> str:
        return "halt" if terminal_reason(state, settings, check_iterations=False) else "completion"

    def route_after_completion(state: AgentState) -> str:
        if state.get("finished"):
            return "summarise"
        if terminal_reason(state, settings):
            return "halt"
        plan = state.get("plan")
        if plan is not None and plan.complete and not any(
            check.required for check in gate.required_checks
        ):
            return "finalize"
        if state.get("recovery_trigger") is not None:
            return "recovery_judge"
        return "act"

    def route_after_judge(state: AgentState) -> str:
        if terminal_reason(state, settings):
            return "halt"
        if (state.get("recovery_decision") is RecoveryDecision.REPLAN
                and state.get("replans", 0) < settings.max_replans):
            return "replan"
        return "act"

    def recovery_judge(state: AgentState) -> AgentState:
        updates = judge(state)
        if updates.get("recovery_decision") in {RecoveryDecision.RETRY, RecoveryDecision.ADJUST}:
            observation = state.get("last_observation")
            if observation is not None and state.get("plan"):
                plan = state["plan"].model_copy(deep=True)
                for step in plan.steps:
                    if step.id == observation.step_id and step.status is StepStatus.FAILED:
                        step.status = StepStatus.ACTIVE
                        updates["plan"] = plan
        return updates

    graph = StateGraph(AgentState)
    for name, node in (
        ("start", start),
        ("ground", nodes.ground),
        ("plan", nodes.plan),
        ("replan", nodes.replan),
        ("act", act),
        ("approval", approval),
        ("execute_tools", tools),
        ("collect_results", collect_results),
        ("observe", nodes.observe),
        ("completion", completion),
        ("recovery_judge", recovery_judge),
        ("finalize", finalize),
        ("summarise", nodes.summarise),
        ("halt", halt),
    ):
        graph.add_node(name, node)
    graph.set_entry_point("start")
    graph.add_conditional_edges(
        "start", lambda state: "halt" if terminal_reason(state, settings) else "ground",
        {"halt": "halt", "ground": "ground"},
    )
    graph.add_conditional_edges("ground", before_plan, {"plan": "plan", "halt": "halt"})
    graph.add_conditional_edges("plan", before_act, {"act": "act", "halt": "halt"})
    graph.add_conditional_edges("replan", before_act, {"act": "act", "halt": "halt"})
    graph.add_edge("approval", "execute_tools")
    graph.add_edge("execute_tools", "collect_results")
    graph.add_conditional_edges(
        "collect_results", after_tools, {"observe": "observe", "halt": "halt"}
    )
    graph.add_conditional_edges(
        "observe", after_observe, {"completion": "completion", "halt": "halt"},
    )
    graph.add_edge("halt", "finalize")
    graph.add_edge("finalize", "summarise")
    graph.add_edge("summarise", END)
    graph.add_conditional_edges(
        "act", route_after_act,
        {"tools": "approval", "act": "act", "finalize": "finalize", "halt": "halt"},
    )
    graph.add_conditional_edges(
        "completion", route_after_completion,
        {"act": "act", "recovery_judge": "recovery_judge", "summarise": "summarise", "halt": "halt",
         "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "recovery_judge", route_after_judge, {"act": "act", "replan": "replan", "halt": "halt"},
    )
    return graph.compile(checkpointer=checkpointer)
