"""The actor must use current state fields when building a model request."""

import sqlite3

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.errors import ContextBudgetError
from agent.graph.nodes.actor import ActorNode
from agent.graph.nodes.common import Deps
from agent.graph.state import AgentState, initial_state
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.observability.events import EventBus
from agent.tools import registry
from agent.types import Plan, RetrievedChunk, RunStatus, Step


def test_actor_keeps_current_task_and_plan_without_old_opening(ctx, settings):
    settings.context_window = 8_000
    settings.max_tokens = 256
    llm = ScriptedClient(queue=[])
    deps = Deps(settings=settings, llm=llm, registry=registry, ctx=ctx,
                bus=EventBus(ctx.run_id))
    state = initial_state(ctx.run_id, "current task")
    state["plan"] = Plan(goal="current task", revision=2,
                         steps=[Step(description="current plan step")])
    state["context"] = "retrieved fact"
    state["retrieved_chunks"] = [RetrievedChunk(
        id="doc", source="guide", text="retrieved fact", score=1,
        metadata={"source_kind": "text", "source_digest": "immutable-document"},
    )]
    state["memories"] = "remembered preference"
    state["messages"] = [
        HumanMessage(content="TASK\ncurrent task\n\nPLAN\nobsolete opening plan\n\n"
                             "Start with the first step. One tool call per turn."),
        HumanMessage(content="The plan has been revised. Remaining steps:\n"
                             "obsolete revised plan\n\n"
                             "Continue from the first unfinished step."),
        AIMessage(content="old reply " * 1_000),
        AIMessage(content="recent reply"),
    ]

    ActorNode(deps)(state)

    sent = "\n".join(str(message.content) for message in llm.calls[0]["messages"])
    assert "TASK\ncurrent task" in sent
    assert "PLAN\n" in sent and "current plan step" in sent
    assert "retrieved fact" in sent
    assert "remembered preference" in sent
    assert "recent reply" in sent
    assert "obsolete opening plan" not in sent
    assert "obsolete revised plan" not in sent


def test_actor_respects_legacy_opening_after_sqlite_checkpoint(ctx, settings, tmp_path):
    settings.context_window = 8_000
    settings.max_tokens = 256
    llm = ScriptedClient(queue=[])
    deps = Deps(settings=settings, llm=llm, registry=registry, ctx=ctx,
                bus=EventBus(ctx.run_id))
    state = initial_state(ctx.run_id, "restored task")
    state["plan"] = Plan(goal="restored task", revision=1,
                         steps=[Step(description="current restored plan")])
    state["messages"] = [HumanMessage(
        content="TASK\nrestored task\n\nPLAN\nold checkpoint plan\n\n"
                "Start with the first step. One tool call per turn."
    )]
    graph = StateGraph(AgentState)
    graph.add_node("save", lambda _state: {})
    graph.set_entry_point("save")
    graph.add_edge("save", END)
    with sqlite3.connect(tmp_path / "checkpoint.sqlite", check_same_thread=False) as conn:
        compiled = graph.compile(checkpointer=SqliteSaver(conn))
        config = {"configurable": {"thread_id": ctx.run_id}}
        compiled.invoke(state, config=config)
        restored = compiled.get_state(config).values
        ActorNode(deps)(restored)

    sent = "\n".join(str(message.content) for message in llm.calls[0]["messages"])
    assert "current restored plan" in sent
    assert "old checkpoint plan" not in sent


def test_actor_does_not_call_model_when_task_exceeds_budget(ctx, settings):
    settings.context_window = 4_000
    settings.max_tokens = 256
    llm = ScriptedClient(queue=[])
    deps = Deps(settings=settings, llm=llm, registry=registry, ctx=ctx,
                bus=EventBus(ctx.run_id))
    state = initial_state(ctx.run_id, "x" * 20_000)
    state["plan"] = Plan(goal=state["task"],
                         steps=[Step(description="inspect")])

    with pytest.raises(ContextBudgetError, match="fixed segments"):
        ActorNode(deps)(state)
    assert llm.calls == []


def test_run_reports_budget_error_before_model_request(settings, tmp_path):
    settings.context_window = 2_000
    settings.max_tokens = 256
    llm = ScriptedClient(queue=[])

    result = Agent(settings=settings, llm=llm).run(
        "x" * 20_000, workspace=tmp_path / "ws"
    )

    assert result.status is RunStatus.ABORTED
    assert "Context budget exceeded" in result.summary
    assert "available=" in (result.error or "")
    assert llm.calls == []


@pytest.mark.parametrize("empty_plan", [False, True])
def test_actor_without_steps(ctx, settings, empty_plan):
    llm = ScriptedClient(queue=[])
    deps = Deps(settings=settings, llm=llm, registry=registry, ctx=ctx, bus=EventBus(ctx.run_id))
    state = initial_state(ctx.run_id, "inspect files")
    if empty_plan:
        state["plan"] = Plan(goal=state["task"], steps=[])
    result = ActorNode(deps)(state)
    assert ("plan" in result) == empty_plan
    assert "one plan step" not in llm.calls[0]["system"]
    assert "unfinished step" not in str(llm.calls[0]["messages"])
    assert "inspect files" in str(llm.calls[0]["messages"])
    assert result["iterations"] == 1
