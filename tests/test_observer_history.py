"""Scripted Observer checks for recorded cross-turn facts (no paid model calls)."""

import json

from langchain_core.messages import AIMessage, ToolMessage

from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.observe import recent_tool_facts
from agent.graph.state import initial_state
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tools import registry
from agent.types import Plan, Step, StepStatus, ToolResult


def _record(call_id: str, tool: str, content: str, *, ok: bool = True) -> ToolMessage:
    result = ToolResult(call_id=call_id, tool=tool, ok=ok,
                        content=content if ok else "", error=None if ok else content)
    return ToolMessage(content=content, name=tool, tool_call_id=call_id,
                       status="success" if ok else "error", artifact=result.model_dump())


def test_observer_uses_recorded_reads_from_prior_turns(ctx, settings):
    llm = ScriptedClient(queue=[LLMResponse(text=json.dumps({
        "summary": "both files inspected", "step_satisfied": True, "verdict": "continue",
    }))])
    deps = Deps(settings=settings, llm=llm, registry=registry, ctx=ctx,
                bus=EventBus(), tool_names=registry.names())
    state = initial_state("run-history", "inspect source and tests")
    state["plan"] = Plan(goal="inspect", steps=[Step(
        description="Read the source and its tests", expected_tool="read_file",
    )])
    state["messages"] = [
        AIMessage(content="untrusted claim: secret.py was read", tool_calls=[{
            "id": "source", "name": "read_file", "args": {"path": "source.py"},
        }]),
        _record("source", "read_file", "source.py (lines 1-1 of 1)\n1| code"),
        AIMessage(content="", tool_calls=[{
            "id": "test", "name": "read_file", "args": {"path": "test_source.py"},
        }]),
        _record("test", "read_file", "test_source.py (lines 1-1 of 1)\n1| assert code"),
    ]
    state["last_results"] = [ToolResult(
        call_id="test", tool="read_file", ok=True, content="test_source.py (lines 1-1 of 1)",
    )]

    output = Nodes(deps).observe(state)

    prompt = llm.calls[0]["messages"][0].content
    assert "PRIOR RECORDED TOOL OUTCOMES" in prompt
    assert "read_file source.py (succeeded)" in prompt
    assert "test_source.py" in prompt
    assert "secret.py" not in prompt
    assert output["plan"].steps[0].status is StepStatus.DONE


def test_prior_success_cannot_hide_current_failure(ctx, settings):
    llm = ScriptedClient(queue=[LLMResponse(text=json.dumps({
        "summary": "optimistic", "step_satisfied": True, "verdict": "finish",
    }))])
    deps = Deps(settings=settings, llm=llm, registry=registry, ctx=ctx,
                bus=EventBus(), tool_names=registry.names())
    state = initial_state("run-failed-current", "inspect")
    state["plan"] = Plan(goal="inspect", steps=[Step(description="Read both files")])
    state["messages"] = [AIMessage(content="", tool_calls=[{
        "id": "old", "name": "read_file", "args": {"path": "source.py"},
    }]), _record("old", "read_file", "source.py contents")]
    state["last_results"] = [ToolResult(
        call_id="now", tool="read_file", ok=False, error="missing test file",
    )]

    output = Nodes(deps).observe(state)

    assert output["last_observation"].step_satisfied is False
    assert output["plan"].steps[0].status is not StepStatus.DONE


def test_long_prior_output_is_bounded_to_recent_fact():
    state = initial_state("run-long", "inspect")
    state["messages"] = [AIMessage(content="", tool_calls=[{
        "id": "long", "name": "read_file", "args": {"path": "large.py"},
    }]), _record("long", "read_file", "x" * 10_000)]

    facts = recent_tool_facts(state, set())

    assert len(facts) == 1
    assert len(facts[0]) < 600
    assert "chars elided" in facts[0]
