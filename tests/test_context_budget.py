"""P4-1/P4-2 输入预算验收：固定项先扣、分段配额、淘汰顺序、失败证据分层。"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.context.budget import (
    ContextBudget,
    estimate_tokens,
    fit_failure_evidence,
)
from agent.errors import ConfigError, ContextBudgetError
from agent.graph.nodes.common import Deps, ModelNode
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus, EventType
from agent.observability.metrics import RunMetrics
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
    budget = ContextBudget(window=1_000, output_reserve=100, safety=100)
    oversized = big_text(700)  # 700 tokens > 60% of a 1000-token window
    with pytest.raises(ConfigError, match="tool schema|system prompt"):
        budget.fit([HumanMessage(content="hi")], system=oversized)


def test_budget_rejects_single_message_larger_than_available() -> None:
    budget = ContextBudget(window=2_000, output_reserve=200, safety=100)
    with pytest.raises(ContextBudgetError, match="available=1700"):
        budget.fit([HumanMessage(content=big_text(2_000))])


def test_budget_rejects_fixed_overhead_without_messages() -> None:
    budget = ContextBudget(window=1_000, output_reserve=900, safety=200)
    with pytest.raises(ContextBudgetError, match="available=-100"):
        budget.fit([])


def test_budget_reports_overhead_even_when_system_exceeds_share_limit() -> None:
    budget = ContextBudget(window=1_000, output_reserve=300, safety=100)
    with pytest.raises(ContextBudgetError, match="available=-100"):
        budget.fit([], system="s" * 2_800)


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


# ------------------------------------------------- P4-2 分段配额与分层 --


def test_segments_keep_quotas_when_within_budget() -> None:
    segments = {
        "task": [HumanMessage(content="task")],
        "plan": [HumanMessage(content="plan")],
        "failure": [HumanMessage(content="exit code 1")],
        "retrieval": [HumanMessage(content="retrieved context")],
        "memory": [HumanMessage(content="memory")],
        "history": [HumanMessage(content="history one"), AIMessage(content="history two")],
    }
    budget = ContextBudget(window=WINDOW, output_reserve=OUTPUT_RESERVE)
    kept, plan = budget.fit_segments(segments)
    assert kept["history"] == segments["history"]
    assert plan.used <= plan.available
    assert plan.segments["history"] >= 2


def test_history_evicted_before_retrieval_and_memory() -> None:
    segments = {
        "task": [HumanMessage(content="task")],
        "plan": [HumanMessage(content="plan")],
        "failure": [HumanMessage(content="failure")],
        "retrieval": [HumanMessage(content="r" * 4_000)],
        "memory": [HumanMessage(content="m" * 2_000)],
        "history": [HumanMessage(content="h" * 8_000) for _ in range(4)],
    }
    budget = ContextBudget(window=4_000, output_reserve=200, safety=100)
    kept, _ = budget.fit_segments(segments)
    assert kept["retrieval"] == segments["retrieval"]
    assert kept["memory"] == segments["memory"]
    assert len(kept["history"]) < len(segments["history"])


def test_segments_reject_fixed_content_larger_than_available() -> None:
    segments = {
        "task": [HumanMessage(content="task")],
        "plan": [HumanMessage(content="plan")],
        "failure": [HumanMessage(content="f" * 16_000)],
        "history": [HumanMessage(content="h" * 400) for _ in range(5)],
    }
    budget = ContextBudget(window=4_000, output_reserve=200, safety=100)
    with pytest.raises(ContextBudgetError, match="fixed segments"):
        budget.fit_segments(segments)


def test_segments_drop_older_batch_whole_and_keep_latest_batch() -> None:
    calls = [
        {"id": "one", "name": "read_file", "args": {"path": "a.py"}},
        {"id": "two", "name": "read_file", "args": {"path": "b.py"}},
    ]
    history = [
        AIMessage(content="", tool_calls=calls),
        ToolMessage(content=big_text(250), tool_call_id="one"),
        ToolMessage(content=big_text(250), tool_call_id="two"),
        AIMessage(content="later"),
        AIMessage(content="", tool_calls=[{
            "id": "latest", "name": "read_file", "args": {"path": "c.py"},
        }]),
        ToolMessage(content="latest diagnostic", tool_call_id="latest"),
    ]
    budget = ContextBudget(window=1_200, output_reserve=100, safety=100)
    kept, plan = budget.fit_segments({
        "task": [HumanMessage(content=big_text(800))],
        "history": history,
    })
    kept_history = kept["history"]
    kept_ids = {m.tool_call_id for m in kept_history if isinstance(m, ToolMessage)}
    call_ids = {call["id"] for m in kept_history if isinstance(m, AIMessage)
                for call in m.tool_calls}
    assert kept_ids == call_ids == {"latest"}
    assert kept_history[-2:] == history[-2:]
    assert not any(isinstance(m, ToolMessage) and m.tool_call_id in {"one", "two"}
                   for m in kept_history)
    assert plan.used <= plan.available

    wide_budget = ContextBudget(window=4_000, output_reserve=100, safety=100)
    wide_kept, wide_plan = wide_budget.fit_segments({
        "task": [HumanMessage(content=big_text(800))],
        "history": history,
    })
    assert wide_kept["history"] == history
    assert wide_plan.used <= wide_plan.available


def test_segments_drop_last_history_summary_if_fixed_content_needs_space() -> None:
    budget = ContextBudget(window=2_000, output_reserve=200, safety=100)
    kept, plan = budget.fit_segments({
        "task": [HumanMessage(content=big_text(1_680))],
        "history": [AIMessage(content=big_text(500))],
    })
    assert kept["task"]
    assert kept["history"] == []
    assert plan.used <= plan.available


def test_failure_evidence_layers() -> None:
    essential = ["exit code: 1", "failed: tests/test_x.py::test_a", "TypeError"]
    detail = "\n".join(f"stderr line {i} token {i:03d}" for i in range(1, 61))
    stdout = "full stdout " * 100

    kept = fit_failure_evidence(essential, detail, stdout, quota_tokens=10_000)
    assert kept[:3] == essential
    assert "token 060" in kept[3]
    assert "stderr line 001" not in kept[3]

    tight = fit_failure_evidence(essential, detail, stdout, quota_tokens=40)
    assert tight[:3] == essential
    assert any("省略" in item for item in tight[3:])
    assert all("full stdout" not in item for item in tight)


# ------------------------------------------------- P4-3 压测与指标 --


def test_metrics_record_context_budget_and_overflow() -> None:
    bus = EventBus("metrics")
    metrics = RunMetrics("metrics")
    metrics.attach(bus)
    bus.emit(
        EventType.LLM_CALL,
        phase="act",
        input_tokens=10,
        output_tokens=5,
        context_budget={
            "window": 1_000,
            "output_reserve": 100,
            "safety": 10,
            "system_tokens": 20,
            "available": 800,
            "used": 700,
            "dropped": 0,
            "messages": 700,
        },
    )
    bus.emit(
        EventType.LLM_CALL,
        phase="act",
        input_tokens=10,
        output_tokens=5,
        context_budget={
            "window": 1_000,
            "output_reserve": 100,
            "safety": 10,
            "system_tokens": 20,
            "available": 100,
            "used": 400,
            "dropped": 3,
            "messages": 400,
        },
    )
    snapshot = metrics.snapshot()
    assert snapshot["context_overflow_count"] == 1
    assert snapshot["context_overflow_rate"] == 0.5
    assert snapshot["context_tokens_total"] == 1_100
    assert snapshot["context_dropped_total"] == 3
    assert snapshot["context_segments"]["messages"] == 1_100


def test_stress_sixty_thousand_token_history_has_no_overflow() -> None:
    history = [HumanMessage(content="h" * 24_000) for _ in range(10)]
    memories = [HumanMessage(content="m" * 2_000) for _ in range(20)]
    retrieval = [HumanMessage(content="r" * 4_000) for _ in range(10)]
    segments = {
        "task": [HumanMessage(content="task")],
        "plan": [HumanMessage(content="plan")],
        "failure": [HumanMessage(content="exit code 1; failed test_a; TypeError")],
        "retrieval": retrieval,
        "memory": memories,
        "history": history,
    }
    budget = ContextBudget(window=128_000, output_reserve=4_096)
    kept, plan = budget.fit_segments(segments)

    assert plan.used <= plan.available
    # Soft quotas borrow unused capacity; a fitting request loses no history.
    assert plan.dropped == 0
    assert plan.segments["history"] == 60000
    assert len(kept["memory"]) == 20
    assert len(kept["retrieval"]) == 10

    essential = ["exit code: 1", "failed: test_a", "TypeError", "signature: abc"]
    detail = "\n".join(f"stderr line {i}" for i in range(60))
    kept_evidence = fit_failure_evidence(
        essential, detail, "stdout", quota_tokens=int(plan.available * 0.15)
    )
    assert kept_evidence[: len(essential)] == essential
