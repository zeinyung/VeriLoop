import json
import sqlite3
import subprocess
import sys

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.context.act import build_act_segments
from agent.context.compaction import history_view
from agent.errors import ConfigError
from agent.graph.nodes.common import Deps
from agent.graph.nodes.context_prepare import ContextPrepareNode
from agent.graph.nodes.recovery import record_tool_batch
from agent.graph.routing import GraphRoutes
from agent.graph.state import AgentState, initial_state
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tools import registry
from agent.types import Plan, Step, ToolResult, Usage


def batch(index, length=9000):
    call_id = f"call_{index}"
    return [
        AIMessage(
            id=f"m{index}a",
            content="",
            tool_calls=[{"id": call_id, "name": "read_file", "args": {"path": "source.py"}}],
        ),
        ToolMessage(
            id=f"m{index}b",
            content="historical diagnostics\n" * (length // 23),
            tool_call_id=call_id,
        ),
    ]


def make_case(ctx, settings, responder=None):
    settings.context_compaction = True
    settings.context_window = 16000
    settings.max_tokens = 256
    settings.context_summary_max_tokens = 1000
    state = initial_state(ctx.run_id, "Keep exact constraint: do not change public APIs")
    state["plan"] = Plan(goal=state["task"], steps=[Step(description="inspect")])
    state["messages"] = [m for i in range(5) for m in batch(i)]

    def summarize(system, messages):
        source = json.loads(messages[0].content)
        return LLMResponse(
            text=json.dumps(
                {
                    "summary": "Decision: preserve public APIs. Next inspect source.py.",
                    "source_ids": source["source_ids"],
                }
            ),
            usage=Usage(requests=1, usd=0.001),
        )

    llm = ScriptedClient(responder=responder or summarize)
    deps = Deps(settings=settings, llm=llm, registry=registry, ctx=ctx, bus=EventBus(ctx.run_id))
    return state, deps


@pytest.mark.parametrize("strategy", ["react", "plan_execute"])
def test_strategy_context_compaction(ctx, settings, strategy):
    state, deps = make_case(ctx, settings)
    state["active_strategy"] = strategy
    state["trusted_run"] = {
        "contract": {"delivery_kind": "execute"},
        "checks": [{"check_id": "trusted_unit"}],
    }
    if strategy == "react":
        del state["plan"]
    state.update(ContextPrepareNode(deps)(state))
    assert state["context_state"]["revision"] == 1
    view = build_act_segments(state, state.get("plan"), settings)
    assert "trusted_unit" in str(view["task"])
    assert "preserve public APIs" in str(view["summary"])
    assert "first unfinished" not in str(view)
    assert ("inspect" in str(view["plan"])) == (strategy == "plan_execute")


@pytest.mark.parametrize("planned", [True, False])
def test_rolling_summary_recovers_same_view_and_keeps_original_constraints(
    ctx, settings, tmp_path, planned
):
    state, deps = make_case(ctx, settings)
    if not planned:
        del state["plan"]
    updates = ContextPrepareNode(deps)(state)
    assert updates["context_state"]["revision"] == 1
    assert updates["usage"].usd == 0.001
    state.update(updates)
    assert history_view(state["messages"], state["context_state"]) == batch(4)
    graph = StateGraph(AgentState)
    graph.add_node("save", lambda _: {})
    graph.set_entry_point("save")
    graph.add_edge("save", END)
    path = tmp_path / "summary.sqlite"
    config = {"configurable": {"thread_id": ctx.run_id}}
    with sqlite3.connect(path, check_same_thread=False) as conn:
        graph.compile(checkpointer=SqliteSaver(conn)).invoke(state, config, durability="sync")
    with sqlite3.connect(path, check_same_thread=False) as conn:
        restored = graph.compile(checkpointer=SqliteSaver(conn)).get_state(config).values
    segments = build_act_segments(restored, restored.get("plan"))
    assert state["task"] in segments["task"][0].content
    assert "preserve public APIs" in segments["summary"][0].content
    assert len(segments["history"]) == 2
    worker = """import sqlite3,sys
from langgraph.checkpoint.sqlite import SqliteSaver
from agent.context.act import build_act_segments
with sqlite3.connect(sys.argv[1]) as connection:
    saved=SqliteSaver(connection).get_tuple({'configurable':{'thread_id':sys.argv[2]}})
    state=saved.checkpoint['channel_values']
    view=build_act_segments(state,state.get('plan'))
    assert 'do not change public APIs' in view['task'][0].content
    assert 'preserve public APIs' in view['summary'][0].content
    assert len(view['history'])==2
print('restored')
"""
    process = subprocess.run(
        [sys.executable, "-c", worker, str(path), ctx.run_id],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == "restored"
    restored["messages"].extend(m for i in range(5, 10) for m in batch(i))
    second = ContextPrepareNode(deps)(restored)
    assert second["context_state"]["revision"] == 2
    second_input = json.loads(deps.llm.calls[-1]["messages"][0].content)
    assert "preserve public APIs" in second_input["previous_model_report"]
    assert "m0a" not in [m["id"] for m in second_input["new_history"]]


@pytest.mark.parametrize("reason", ["truncated", "bad_coverage", "bad_json"])
def test_failed_summary_never_advances_coverage_or_repeats_same_snapshot(ctx, settings, reason):
    def bad(system, messages):
        source = json.loads(messages[0].content)
        return LLMResponse(
            text="bad"
            if reason == "bad_json"
            else json.dumps(
                {
                    "summary": "report",
                    "source_ids": [] if reason == "bad_coverage" else source["source_ids"],
                }
            ),
            stop_reason="length" if reason == "truncated" else "stop",
            usage=Usage(requests=1, usd=0.001),
        )

    state, deps = make_case(ctx, settings, bad)
    updates = ContextPrepareNode(deps)(state)
    assert not updates["context_state"].get("covered_ids")
    assert updates["usage"].usd == 0.001
    state.update(updates)
    ContextPrepareNode(deps)(state)
    assert len(deps.llm.calls) == 1


def test_unknown_context_version_and_mutated_summary_sources_are_rejected(ctx, settings):
    with pytest.raises(ConfigError, match="version"):
        history_view([], {"version": 99})
    state, deps = make_case(ctx, settings)
    state.update(ContextPrepareNode(deps)(state))
    state["messages"][0] = AIMessage(id="changed", content="changed")
    with pytest.raises(ConfigError, match="coverage"):
        build_act_segments(state, state["plan"])


def test_latest_explicit_user_constraint_is_never_summarized(ctx, settings):
    state, deps = make_case(ctx, settings)
    state["messages"].insert(
        0, HumanMessage(content="Never delete a file", additional_kwargs={"context_source": "user"})
    )
    updates = ContextPrepareNode(deps)(state)
    assert not updates.get("context_state", {}).get("covered_ids")
    assert not deps.llm.calls


def test_synchronous_checkpoint_failure_does_not_enter_act(ctx, settings, tmp_path):
    state, deps = make_case(ctx, settings)
    from agent.context.usage import UsageLedger

    ctx.scratch["usage_ledger"] = UsageLedger(settings.trace_dir, ctx.run_id, Usage())
    reached = []

    class FailingSaver(SqliteSaver):
        def put(self, config, checkpoint, metadata, new_versions):
            if checkpoint.get("channel_values", {}).get("context_state", {}).get("summary"):
                raise OSError("injected checkpoint failure")
            return super().put(config, checkpoint, metadata, new_versions)

    graph = StateGraph(AgentState)
    graph.add_node("prepare", ContextPrepareNode(deps))
    graph.add_node("act", lambda _: reached.append(True) or {})
    graph.set_entry_point("prepare")
    graph.add_edge("prepare", "act")
    graph.add_edge("act", END)
    with sqlite3.connect(tmp_path / "failure.sqlite", check_same_thread=False) as conn:
        compiled = graph.compile(checkpointer=FailingSaver(conn))
        with pytest.raises(OSError, match="injected"):
            compiled.invoke(state, {"configurable": {"thread_id": ctx.run_id}}, durability="sync")
    assert not reached
    ledger = UsageLedger(settings.trace_dir, ctx.run_id, Usage())
    assert ledger.reconcile(Usage(), 0).usd == 0.001
    ctx.scratch["usage_ledger"] = ledger
    ContextPrepareNode(deps)(state)
    assert len(deps.llm.calls) == 1


def test_chunk_failure_does_not_publish_partial_coverage(ctx, settings):
    calls = []

    def failing_second(system, messages):
        source = json.loads(messages[0].content)
        calls.append(source)
        return LLMResponse(
            text=json.dumps({"summary": "report", "source_ids": source["source_ids"]})
            if len(calls) == 1
            else "bad json",
            usage=Usage(requests=1, usd=0.001),
        )

    state, deps = make_case(ctx, settings, failing_second)
    state["messages"] = [m for i in range(15) for m in batch(i)]
    updates = ContextPrepareNode(deps)(state)
    assert len(calls) == 2
    assert not updates["context_state"].get("covered_ids")
    assert updates["usage"].requests == 2
    assert "program_stop_reason" not in updates
    assert updates["usage"].usd == pytest.approx(0.002)
    assert any(e.data.get("outcome") == "fallback_trim" for e in deps.bus.history())
    state.update(updates)
    ContextPrepareNode(deps)(state)
    assert len(calls) == 2


def test_failed_summary_preserves_committed_revision(ctx, settings):
    state, deps = make_case(ctx, settings)
    state.update(ContextPrepareNode(deps)(state))
    previous = state["context_state"]
    state["messages"].extend(m for i in range(5, 14) for m in batch(i))
    deps.llm = ScriptedClient(queue=[LLMResponse(text="bad json", usage=Usage(requests=1))])
    updates = ContextPrepareNode(deps)(state)
    assert "program_stop_reason" not in updates
    for key in ("revision", "summary", "covered_ids", "source_digest"):
        assert updates["context_state"][key] == previous[key]
    assert updates["usage"].requests == 2


def test_valid_summary_omitting_open_failure_keeps_it_in_act(ctx, settings):
    state, deps = make_case(ctx, settings)
    state["iterations"] = 1
    state["messages"] = batch(0)
    state["messages"][1].content = "source.py:42 ReadError"
    state["last_results"] = [
        ToolResult(call_id="call_0", tool="read_file", ok=False, error="source.py:42 ReadError")
    ]
    state.update(record_tool_batch(state))
    state["messages"].extend(m for i in range(1, 6) for m in batch(i))
    state.update(ContextPrepareNode(deps)(state))
    assert "m0a" in state["context_state"]["covered_ids"]
    assert "ReadError" not in state["context_state"]["summary"]
    view = build_act_segments(state, state["plan"], settings)
    assert "source.py:42 ReadError" in view["failure"][0].content


def test_invalid_summary_does_not_override_exhausted_budget(ctx, settings):
    def bad(system, messages):
        return LLMResponse(text="bad json", usage=Usage(requests=1, usd=1))

    state, deps = make_case(ctx, settings, bad)
    settings.usd_budget = 1
    state["messages"] = [m for i in range(10) for m in batch(i)]
    state.update(ContextPrepareNode(deps)(state))
    assert state["usage"].usd == 1
    assert GraphRoutes(settings, None).before_act(state) == "halt"
    assert not any(e.data.get("outcome") == "fallback_trim" for e in deps.bus.history())
