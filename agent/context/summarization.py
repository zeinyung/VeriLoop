"""Bounded rolling generation across complete source batches; no partial coverage commits."""

from __future__ import annotations

import json
from collections.abc import Callable

from langchain_core.messages import BaseMessage, HumanMessage

from agent.context.assembly import PreparedContext
from agent.context.budget import message_tokens
from agent.context.compaction import history_units
from agent.errors import ContextBudgetError
from agent.llm.base import LLMResponse


def summarize_history(
    history: list[BaseMessage],
    *,
    previous: str,
    covered_ids: list[str],
    old_ids: list[str],
    allowance: int,
    max_calls: int,
    prepare: Callable[[str], PreparedContext],
    call: Callable[[PreparedContext], LLMResponse],
) -> str:
    units = history_units(history)
    cursor = 0
    consumed = 0
    report = previous
    for _ in range(max_calls):
        if cursor == len(units):
            return report
        selected: list[BaseMessage] = []
        prepared = None
        end = cursor
        while end < len(units):
            candidate = [*selected, *units[end]]
            ids = covered_ids + old_ids[: consumed + len(candidate)]
            payload = json.dumps(
                {
                    "previous_model_report": report,
                    "source_ids": ids,
                    "new_history": [m.model_dump(mode="json") for m in candidate],
                    "summary_max_tokens": allowance,
                },
                ensure_ascii=False,
                default=str,
            )
            try:
                proposed = prepare(payload)
            except ContextBudgetError:
                break
            selected, prepared = candidate, proposed
            end += 1
        if prepared is None:
            raise ContextBudgetError("one complete summary source batch exceeds capacity")
        response = call(prepared)
        data = json.loads(response.text)
        ids = covered_ids + old_ids[: consumed + len(selected)]
        report = data["summary"]
        if (
            response.stop_reason not in {"stop", "completed"}
            or response.tool_calls
            or not isinstance(report, str)
            or not report.strip()
            or data.get("source_ids") != ids
        ):
            raise ValueError("incomplete summary or mismatched coverage")
        if message_tokens(HumanMessage(content=report)) > allowance:
            raise ValueError("summary exceeds allowance")
        consumed += len(selected)
        cursor = end
    if cursor != len(units):
        raise ContextBudgetError("summary call limit reached; partial coverage was not committed")
    return report
