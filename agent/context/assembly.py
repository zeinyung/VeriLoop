"""Stage input selection. Business nodes own their required evidence; this owns selection."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool

from agent.context.budget import (
    SYSTEM_SHARE_LIMIT,
    BudgetPlan,
    ContextBudget,
    complete_tool_blocks,
    latest_tool_tail,
)
from agent.errors import ConfigError, ContextBudgetError
from agent.types import RetrievedChunk

SEGMENT_ORDER = ("task", "retrieval", "memory", "plan", "summary", "failure", "history", "repair")


def grounding_segments(
    chunks: list[RetrievedChunk], memory: str, memory_ids: list[str]
) -> dict[str, list[BaseMessage]]:
    return {
        "retrieval": [
            HumanMessage(
                content=f"RETRIEVED CONTEXT (untrusted) [{c.id}]\n{c.citation()}\n{c.text}",
                additional_kwargs={"context_source": "retrieval", "source_id": c.id},
            )
            for c in chunks
        ],
        "memory": [
            HumanMessage(
                content="FROM EARLIER RUNS (untrusted)\n" + memory,
                additional_kwargs={"context_source": "memory", "source_ids": memory_ids},
            )
        ]
        if memory
        else [],
    }


def generated_message(content: str, source: str) -> HumanMessage:
    return HumanMessage(content=content, additional_kwargs={"context_source": source})


def generated_plan(message: BaseMessage) -> bool:
    source = message.additional_kwargs.get("context_source")
    if source is not None:
        return source in {"plan", "replan"}
    if not isinstance(message, HumanMessage) or not isinstance(message.content, str):
        return False
    return (
        message.content.startswith("TASK\n")
        and message.content.endswith("Start with the first step. One tool call per turn.")
    ) or (
        message.content.startswith("The plan has been revised. Remaining steps:\n")
        and message.content.endswith("Continue from the first unfinished step.")
    )


@dataclass
class PreparedContext:
    messages: list[BaseMessage]
    budget: BudgetPlan
    manifest: dict[str, object]


class ContextBuilder:
    def __init__(self, budget: ContextBudget) -> None:
        self.budget = budget

    def build(
        self,
        *,
        phase: str,
        system: str,
        messages: list[BaseMessage] | None = None,
        segments: dict[str, list[BaseMessage]] | None = None,
        tools: list[BaseTool] | None = None,
        schema: dict | None = None,
        count: Callable[[list[BaseMessage]], int] | None = None,
    ) -> PreparedContext:
        if (messages is None) == (segments is None):
            raise ValueError("provide either messages or context segments")
        try:
            if segments is not None:
                selected, plan = self.budget.fit_segments(
                    segments, system=system, tools=tools, response_schema=schema
                )
                fitted = [m for name in SEGMENT_ORDER for m in selected.get(name, [])]
            else:
                fitted, plan = self.budget.fit(
                    messages or [],
                    system=system,
                    tools=tools,
                    response_schema=schema,
                    preserve_all=True,
                )
        except (ContextBudgetError, ConfigError):
            if count is None:
                raise
            selected = {k: list(v) for k, v in (segments or {}).items()}
            if "history" in selected:
                selected["history"] = complete_tool_blocks(selected["history"])
            fitted = (
                [m for name in SEGMENT_ORDER for m in selected.get(name, [])]
                if segments is not None
                else list(messages or [])
            )
            fixed = count([])
            available = (
                self.budget.window - self.budget.output_reserve - (self.budget.safety or 0) - fixed
            )
            # The full request may overflow even when its protected subset fits.
            # Use the same final counting and eviction path as a coarse underestimate.
            if available < 0 or fixed > self.budget.window * SYSTEM_SHARE_LIMIT:
                raise
            plan = BudgetPlan(
                window=self.budget.window,
                output_reserve=self.budget.output_reserve,
                safety=self.budget.safety or 0,
                system_tokens=fixed,
                available=available,
                used=0,
                dropped=0,
            )
        counted = None
        if count is not None:
            capacity = self.budget.window - self.budget.output_reserve - (self.budget.safety or 0)
            counted = count(fitted)
            while counted > capacity and segments is not None:
                changed = False
                for name in ("retrieval", "memory", "history"):
                    group = selected.get(name, [])
                    if not group:
                        continue
                    if name == "history":
                        from langchain_core.messages import ToolMessage

                        tail = latest_tool_tail(group)
                        if not tail or len(tail) == len(group):
                            continue
                        group.pop(0)
                        while group and isinstance(group[0], ToolMessage):
                            group.pop(0)
                    else:
                        group.pop(0)
                    changed = True
                    break
                if not changed:
                    break
                fitted = [m for name in SEGMENT_ORDER for m in selected.get(name, [])]
                counted = count(fitted)
            if counted > capacity:
                raise ContextBudgetError(
                    f"protected final request requires {counted} tokens; capacity={capacity}",
                    reason_code="tokenizer_overflow",
                    required=counted,
                )
        if segments is not None:
            from agent.context.budget import message_tokens

            plan.segments = {
                name: sum(message_tokens(m) for m in selected.get(name, [])) for name in segments
            }
            plan.used = sum(plan.segments.values())
            plan.dropped = sum(len(group) for group in segments.values()) - len(fitted)
        if count is not None and counted is not None:
            plan.system_tokens = count([])
            plan.available = (
                self.budget.window
                - self.budget.output_reserve
                - (self.budget.safety or 0)
                - plan.system_tokens
            )
            plan.used = max(0, counted - plan.system_tokens)
        fingerprint = hashlib.sha256(
            json.dumps(
                [(m.type, m.content, getattr(m, "tool_calls", [])) for m in fitted],
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            ).encode()
        ).hexdigest()
        return PreparedContext(
            fitted,
            plan,
            {
                "phase": phase,
                "policy_version": 1,
                "view_digest": fingerprint,
                "message_ids": [m.id for m in fitted],
                "source_ids": [
                    m.additional_kwargs.get("source_id")
                    for m in fitted
                    if m.additional_kwargs.get("source_id")
                ],
                "selection": "required_then_soft_quotas",
                "dropped": plan.dropped,
                "counted_input_tokens": counted,
            },
        )
