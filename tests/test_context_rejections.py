"""Rejected inputs are observable even when no model request is sent."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.context.budget import ContextBudget
from agent.errors import ConfigError, ContextBudgetError
from agent.graph.nodes.common import Deps, ModelNode
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.llm.structured import PlanOutput
from agent.observability.events import EventBus, EventType
from agent.observability.metrics import RunMetrics
from agent.tools import registry


@pytest.mark.parametrize("kind", ["message", "segments", "structured", "schema"])
def test_budget_rejection_is_counted_without_a_model_call(ctx, settings, kind):
    settings.context_window = 4000
    settings.max_tokens = 256
    llm = ScriptedClient(queue=[])
    bus = EventBus(ctx.run_id)
    metrics = RunMetrics(ctx.run_id)
    metrics.attach(bus)
    node = ModelNode(Deps(settings=settings, llm=llm, registry=registry, ctx=ctx, bus=bus))
    with pytest.raises((ContextBudgetError, ConfigError)):
        if kind == "segments":
            node._complete(
                system="system", label="act", segments={"task": [HumanMessage(content="x" * 20000)]}
            )
        elif kind == "structured":
            node._call_structured(
                system="system",
                user="x" * 20000,
                label="plan",
                output_model=PlanOutput,
                schema_name="plan",
            )
        else:
            node._call(
                system="s" * 10000 if kind == "schema" else "system",
                user="x" * 20000,
                label="observe",
            )
    events = [e for e in bus.history() if e.type.value == "context.budget_rejected"]
    assert len(events) == 1
    assert events[0].data["reason_code"]
    assert events[0].data["window"] == 4000
    assert "x" * 100 not in str(events[0].data)
    assert llm.calls == []
    assert not any(e.type is EventType.LLM_CALL for e in bus.history())
    assert metrics.snapshot()["context_budget_rejections"] == 1
    assert metrics.llm_requests == 0


def test_latest_complete_tool_batch_survives_small_history_quota():
    call = AIMessage(
        content="",
        tool_calls=[{"id": "current", "name": "read_file", "args": {"path": "source.py"}}],
    )
    result = ToolMessage(content="diagnostic " * 400, tool_call_id="current")
    kept, _ = ContextBudget(window=4000, output_reserve=256).fit_segments(
        {
            "task": [HumanMessage(content="inspect")],
            "history": [HumanMessage(content="old " * 1000), call, result],
        }
    )
    assert kept["history"][-2:] == [call, result]


def test_oversized_latest_batch_is_rejected_instead_of_silently_dropped():
    call = AIMessage(
        content="",
        tool_calls=[{"id": "current", "name": "read_file", "args": {"path": "source.py"}}],
    )
    result = ToolMessage(content="x" * 20000, tool_call_id="current")
    with pytest.raises(ContextBudgetError):
        ContextBudget(window=4000, output_reserve=256).fit_segments(
            {
                "task": [HumanMessage(content="inspect")],
                "history": [call, result],
            }
        )


def test_structured_repair_never_sends_only_correction_without_task(ctx, settings):
    settings.context_window = 4000
    settings.max_tokens = 256
    llm = ScriptedClient(
        queue=[
            LLMResponse(text="x" * 9000),
            LLMResponse(text='{"steps":[{"description":"inspect"}]}'),
        ]
    )
    bus = EventBus(ctx.run_id)
    node = ModelNode(Deps(settings=settings, llm=llm, registry=registry, ctx=ctx, bus=bus))
    with pytest.raises(ContextBudgetError):
        node._call_structured(
            system="plan",
            user="ORIGINAL TASK " * 350,
            label="plan",
            output_model=PlanOutput,
            schema_name="plan",
        )
    assert len(llm.calls) == 1
    assert any(e.type.value == "context.budget_rejected" for e in bus.history())
