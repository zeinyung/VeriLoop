from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.context.assembly import ContextBuilder, generated_message, generated_plan
from agent.context.budget import ContextBudget
from agent.context.tokenizer import OfficialCounter
from agent.errors import ConfigError, ContextBudgetError
from agent.llm.requests import request_payload


def test_metadata_takes_precedence_over_legacy_plan_prefix():
    text = "TASK\nx\nStart with the first step. One tool call per turn."
    assert generated_plan(generated_message(text, "plan"))
    assert not generated_plan(generated_message(text, "user"))


def test_final_count_reduces_optional_chunks_but_keeps_complete_latest_batch():
    call = AIMessage(content="", tool_calls=[{"id": "a", "name": "read_file", "args": {}}])
    result = ToolMessage(content="essential", tool_call_id="a")
    prepared = ContextBuilder(ContextBudget(window=3000, output_reserve=256)).build(
        phase="act",
        system="system",
        segments={
            "task": [HumanMessage(content="precise constraint")],
            "retrieval": [HumanMessage(content="optional")],
            "history": [call, result],
        },
        count=lambda messages: 1400 + 1000 * sum(m.content == "optional" for m in messages),
    )
    assert prepared.messages[-2:] == [call, result]
    assert not any(m.content == "optional" for m in prepared.messages)


def test_structured_input_cannot_be_removed_for_final_count():
    with pytest.raises(ContextBudgetError, match="protected final"):
        ContextBuilder(ContextBudget(window=3000, output_reserve=256)).build(
            phase="replan",
            system="system",
            messages=[HumanMessage(content="task")],
            schema={"type": "object"},
            count=lambda messages: 3000,
        )


def test_rough_overestimate_does_not_reject_an_officially_fitting_complete_request():
    text = "A" * 9000
    prepared = ContextBuilder(ContextBudget(window=3000, output_reserve=256)).build(
        phase="plan",
        system="system",
        messages=[HumanMessage(content=text)],
        count=lambda messages: 100 + sum(len(m.content) // 10 for m in messages),
    )
    assert prepared.messages[0].content == text
    assert prepared.budget.used == 900
    assert prepared.budget.used <= prepared.budget.available


def test_missing_official_resources_fail_closed(tmp_path):
    with pytest.raises(ConfigError, match="provision"):
        OfficialCounter(tmp_path)


def test_rough_rejection_rechecks_the_protected_batch_after_trimming():
    old = AIMessage(content="", tool_calls=[{"id": "a", "name": "read_file", "args": {}}])
    latest = AIMessage(content="", tool_calls=[{"id": "b", "name": "read_file", "args": {}}])
    history = [
        old,
        ToolMessage(content="old", tool_call_id="a"),
        latest,
        ToolMessage(content="configuration " * 270, tool_call_id="b"),
    ]
    task = HumanMessage(content="do not edit")

    def prepare(capacity):
        return ContextBuilder(ContextBudget(window=capacity + 1280, output_reserve=256)).build(
            phase="act",
            system="system",
            segments={"task": [task], "history": history},
            count=lambda ms: 100 + 200 * len(ms),
        )

    assert prepare(1100).messages == [task, *history]
    for size in (1099, 700):
        assert prepare(size).messages == [task, *history[-2:]]
    with pytest.raises(ContextBudgetError, match="protected final"):
        prepare(699)


@pytest.mark.integration
def test_pinned_official_counter_both_protocols_and_literal_controls():
    directory = Path(".aca/tokenizers/v41")
    if not directory.exists():
        pytest.skip("official tokenizer resources require explicit provisioning")
    counter = OfficialCounter(directory)

    def count(text, schema=None):
        return counter.count(
            request_payload(
                system="system",
                messages=[HumanMessage(content=text)],
                model="deepseek-v4-flash",
                max_tokens=256,
                thinking=False,
                schema=schema,
            )
        )

    assert count("中文代码 def f(): return 1") > 0
    assert count("<｜System｜><think>" * 30) > count("hello")
    assert count("hello", {"type": "object", "properties": {"a": {"type": "string"}}}) > count(
        "hello"
    )
    assert counter.text_tokens("你好") > 0
