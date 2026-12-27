"""Boundary cases for the Act input, including synchronous checkpoint recovery."""

import json
import sqlite3
from contextlib import closing

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.context.act import build_act_segments
from agent.context.archive import OutputArchive, OutputRef
from agent.errors import ToolError
from agent.graph.nodes import ActorNode, Deps
from agent.graph.nodes.context_prepare import ContextPrepareNode
from agent.graph.nodes.recovery import record_tool_batch, recovery_facts
from agent.graph.state import AgentState, initial_state
from agent.graph.strategy import strategy_contract
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tools import registry
from agent.tools.context import ReadContextSource, read_context_source
from agent.types import Plan, Step, ToolResult
from agent.utils import build_failure_brief


def add_round(state, results):
    calls = [{"id": r.call_id, "name": r.tool, "args": {}} for r in results]
    state["messages"].append(AIMessage(content="", tool_calls=calls))
    for r in results:
        state["messages"].append(
            ToolMessage(
                id="result-" + r.call_id,
                name=r.tool,
                tool_call_id=r.call_id,
                content=r.truncated(),
                artifact=r.model_dump(),
                status="success" if r.ok else "error",
            )
        )
    state.update(iterations=state["iterations"] + 1, last_results=results, recovery_results=results)
    state.update(record_tool_batch(state))


def deps_for(ctx, settings):
    settings.max_tokens = 256
    settings.context_window = 4300
    settings.context_safety_tokens = 2048
    return Deps(
        settings,
        ScriptedClient(queue=[]),
        registry,
        ctx,
        EventBus(ctx.run_id),
        tool_names=["read_file", "read_context_source"],
    )


@pytest.mark.parametrize("strategy", ["legacy", "react", "plan_execute", "auto"])
def test_actor_keeps_open_failure_until_verified_retest(ctx, settings, strategy):
    deps = deps_for(ctx, settings)
    state = initial_state(
        ctx.run_id,
        "Never edit public APIs",
        trusted_run={
            "contract": {"delivery_kind": "execute"},
            "checks": [],
            "requested_strategy": strategy,
            **strategy_contract(strategy, None),
        },
    )
    if strategy in {"legacy", "plan_execute"}:
        state["plan"] = Plan(goal=state["task"], steps=[Step(description="inspect")])
        state["acceptance_criteria"] = {"R1": "Preserve None"}
    marker = "test_config.py:24 AssertionError"
    add_round(
        state,
        [
            ToolResult(
                call_id="test",
                tool="run_tests",
                ok=False,
                error=marker,
                metadata={"execution_attempted": True, "workspace_version": 0},
            )
        ],
    )
    assert build_failure_brief(state).count(marker) == 1
    add_round(state, [ToolResult(call_id="read", tool="read_file", ok=True, content="x" * 3900)])
    add_round(
        state,
        [
            ToolResult(call_id=i, tool="read_file", ok=True, content="y" * 1200)
            for i in ("left", "right")
        ],
    )
    state["workspace_version"] = 1
    assert recovery_facts(state)["unresolved"][0]["needs_recheck"]
    ActorNode(deps)(state)
    sent = deps.llm.calls[-1]["messages"]
    assert [m.tool_call_id for m in sent if isinstance(m, ToolMessage)] == ["left", "right"]
    text = "\n".join(m.content for m in sent)
    assert state["task"] in text and marker in text and "needs_recheck" in text
    if state.get("acceptance_criteria"):
        assert "Preserve None" in text
    add_round(
        state,
        [
            ToolResult(
                call_id="retry",
                tool="run_tests",
                ok=True,
                metadata={
                    "self_test": True,
                    "execution_attempted": True,
                    "workspace_version": 1,
                    "workspace_digest": "now",
                    "workspace_before": "now",
                },
            )
        ],
    )
    assert not state["open_failures"]
    assert not build_act_segments(state, state.get("plan"), settings)["failure"]


def large_batch(ctx):
    state = initial_state(ctx.run_id, "Keep the API")
    add_round(
        state,
        [
            ToolResult(call_id=i, tool="read_file", ok=True, content=i + "x" * n + "end")
            for i, n in [("big", 3800), ("small", 3000)]
        ],
    )
    return state


@pytest.mark.parametrize("compact", [False, True])
def test_batch_archive_survives_pause_and_readback(ctx, settings, tmp_path, compact):
    deps = deps_for(ctx, settings)
    settings.context_compaction = compact
    state = large_batch(ctx)
    graph = StateGraph(AgentState)
    graph.add_node("prepare", ContextPrepareNode(deps))
    graph.add_node("act", ActorNode(deps))
    graph.set_entry_point("prepare")
    graph.add_edge("prepare", "act")
    graph.add_edge("act", END)
    config = {"configurable": {"thread_id": ctx.run_id}}
    path = tmp_path / "archive.sqlite"
    with closing(sqlite3.connect(path, check_same_thread=False)) as con:
        g = graph.compile(checkpointer=SqliteSaver(con), interrupt_before=["act"])
        g.invoke(state, config, durability="sync")
        assert g.get_state(config).next == ("act",)
        assert not deps.llm.calls
    with closing(sqlite3.connect(path, check_same_thread=False)) as con:
        g = graph.compile(checkpointer=SqliteSaver(con), interrupt_before=["act"])
        saved = g.get_state(config).values
        assert not saved.get("program_stop_reason")
        assert len(saved["context_sources"]) == 1
        ref = OutputRef.model_validate(next(iter(saved["context_sources"].values())))
        assert saved["messages"][1].artifact["metadata"]["context_output"] == ref.model_dump()
        assert saved["recovery_results"][0].metadata["context_output"] == ref.model_dump()
        assert "x" * 3500 not in str(saved)
        ctx.scratch["context_sources"] = saved["context_sources"]
        # The JSON envelope now shares the message budget with the archived text.
        restored = ""
        while True:
            args = ReadContextSource(source_id=ref.source_id, offset=len(restored))
            page = json.loads(read_context_source(ctx, args))
            assert page["content"] and page["offset"] == len(restored)
            restored += page["content"]
            assert page["next_offset"] == len(restored)
            if page["eof"]:
                break
        assert json.loads(restored)["content"] == "big" + "x" * 3800 + "end"
        g.invoke(None, config, durability="sync")
    assert len(deps.llm.calls) == 1
    sent = [m for m in deps.llm.calls[0]["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in sent] == ["big", "small"]
    assert ref.source_id in sent[0].content and sent[1].content.startswith("small")
    assert not ContextPrepareNode(deps)(saved).get("messages")
    (OutputArchive(settings, ctx.run_id).root / ref.key).write_text("bad", encoding="utf-8")
    with pytest.raises(ToolError, match="corrupted"):
        ActorNode(deps)(saved)
    assert len(deps.llm.calls) == 1


@pytest.mark.parametrize("reason", ["disabled", "quota", "minimum", "no_reader"])
def test_batch_overflow_fails_closed(ctx, settings, reason):
    deps = deps_for(ctx, settings)
    state = large_batch(ctx)
    if reason == "disabled":
        settings.context_archive_enabled = False
    elif reason == "quota":
        settings.context_archive_run_bytes = 1
    elif reason == "minimum":
        state["task"] = "constraints" * 900
    else:
        deps.tool_names.remove("read_context_source")
    update = ContextPrepareNode(deps)(state)
    assert {
        "disabled": "archive disabled",
        "quota": "quota exhausted",
        "minimum": "required task context",
        "no_reader": "reader unavailable",
    }[reason] in update["program_stop_reason"]
    assert not update.get("context_sources") and not update.get("messages")
    assert not deps.llm.calls


def test_failed_result_archive_keeps_diagnostic_and_error_status(ctx, settings):
    deps = deps_for(ctx, settings)
    state = initial_state(ctx.run_id, "Investigate")
    diagnostic = "test_search.py:84 AssertionError: missing"
    add_round(
        state,
        [
            ToolResult(
                call_id="failure",
                tool="run_tests",
                ok=False,
                error="a" * 1800 + "\n" + diagnostic + "\n" + "b" * 1800,
                metadata={"workspace_version": 0, "execution_attempted": True},
            ),
            ToolResult(call_id="read", tool="read_file", ok=True, content="y" * 3200),
        ],
    )
    updates = ContextPrepareNode(deps)(state)
    assert not updates.get("program_stop_reason")
    assert len(updates["messages"]) == 1
    preview = updates["messages"][0]
    assert preview.tool_call_id == "failure" and preview.status == "error"
    assert not preview.artifact["ok"]
    assert diagnostic in build_failure_brief({**state, **updates})


def test_archive_multiple_results_if_one_is_insufficient(ctx, settings):
    deps = deps_for(ctx, settings)
    state = initial_state(ctx.run_id, "Keep the API")
    add_round(
        state,
        [
            ToolResult(call_id=str(n), tool="read_file", ok=True, content="z" * 3600)
            for n in range(3)
        ],
    )
    updates = ContextPrepareNode(deps)(state)
    assert len(updates["context_sources"]) == 2
    assert [m.tool_call_id for m in updates["messages"]] == ["0", "1"]
    assert state["messages"][1].content == "z" * 3600
