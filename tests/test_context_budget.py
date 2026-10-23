"""P4-1 输入预算验收：固定项先扣、历史裁剪、系统指令超限报错、事件留痕。"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.context.budget import ContextBudget, estimate_tokens
from agent.errors import ConfigError
from agent.graph.nodes.common import Deps, ModelNode
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus, EventType
from agent.tools import registry

WINDOW = 8_000
OUTPUT_RESERVE = 512


def big_text(tokens: int) -> str:
    return "x" * (tokens * 4)


def test_budget_fits_long_history_within_window() -> None:
    messages = [
        HumanMessage(content=big_text(2_000)),
        AIMessage(content=big_text(2_000)),
        HumanMessage(content=big_text(2_000)),
        AIMessage(content=big_text(2_000)),
        HumanMessage(content="latest request"),
    ]
    budget = ContextBudget(window=WINDOW, output_reserve=OUTPUT_RESERVE)
    fitted, plan = budget.fit(
        messages, system="system prompt", tools=None
    )
    assert fitted[-1].content == "latest request"
    assert plan.dropped >= 1
    assert plan.used <= plan.available
    assert plan.used + plan.output_reserve + plan.safety + plan.system_tokens <= WINDOW


def test_budget_keeps_messages_when_under_budget() -> None:
    messages = [HumanMessage(content="hello"), AIMessage(content="hi")]
    budget = ContextBudget(window=WINDOW, output_reserve=OUTPUT_RESERVE)
    fitted, plan = budget.fit(messages)
    assert fitted == messages
    assert plan.dropped == 0


def test_budget_rejects_system_prompt_over_sixty_percent() -> None:
    budget = ContextBudget(window=1_000, output_reserve=100)
    oversized = big_text(700)  # 700 tokens > 60% of a 1000-token window
    with pytest.raises(ConfigError, match="tool schema|system prompt"):
        budget.fit([HumanMessage(content="hi")], system=oversized)


def test_budget_drops_orphan_tool_messages() -> None:
    messages = [
        HumanMessage(content=big_text(1_000)),
        AIMessage(
            content="",
            tool_calls=[
                {"id": "call-1", "name": "read_file", "args": {"path": "a.py"}, "type": "tool_call"}
            ],
        ),
        ToolMessage(content=big_text(1_000), tool_call_id="call-1"),
    ]
    budget = ContextBudget(window=1_200, output_reserve=100, safety=100)
    fitted, _ = budget.fit(messages, system="sys")
    assert not any(isinstance(message, ToolMessage) for message in fitted)


def test_model_node_records_budget_in_llm_call_event(ctx, settings) -> None:
    bus = EventBus("budget-test")
    events: list[dict] = []
    bus.subscribe(
        lambda event: events.append(dict(event.data))
        if event.type is EventType.LLM_CALL
        else None
    )
    deps = Deps(
        settings=settings,
        llm=ScriptedClient(queue=[]),
        registry=registry,
        ctx=ctx,
        bus=bus,
        tool_names=[],
    )
    node = ModelNode(deps)
    history = [HumanMessage(content=big_text(60_000)) for _ in range(1)]
    node._complete(system="system prompt", messages=history, label="act")

    assert events, "LLM_CALL event must carry the budget plan"
    data = events[-1]
    assert data["context_dropped"] == 0
    budget = data["context_budget"]
    window = budget["window"]
    assert window == 128_000
    assert budget["used"] + budget["output_reserve"] + budget["safety"] <= window
    assert estimate_tokens("x" * 40) == 10
