"""Versioned model views. Coverage refers to retained original message skeletons."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agent.context.assembly import generated_plan
from agent.errors import ConfigError


def message_identity(message: BaseMessage, index: int) -> str:
    return (
        message.id
        or f"legacy-{index}-{hashlib.sha256(message.model_dump_json().encode()).hexdigest()}"
    )


def history_digest(messages: Sequence[BaseMessage]) -> str:
    return hashlib.sha256(
        json.dumps(
            [m.model_dump(mode="json") for m in messages],
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()


def validate_context_state(context: dict[str, Any]) -> None:
    if context and context.get("version") != 1:
        raise ConfigError("unsupported context state version")
    if context.get("summary") and (
        not context.get("covered_ids") or not context.get("source_digest")
    ):
        raise ConfigError("summary is missing provenance")


def history_view(messages: list[BaseMessage], context: dict[str, Any]) -> list[BaseMessage]:
    validate_context_state(context)
    history = [m for m in messages if not generated_plan(m)]
    covered = context.get("covered_ids", [])
    if covered:
        prefix = history[: len(covered)]
        if [message_identity(m, i) for i, m in enumerate(prefix)] != covered:
            raise ConfigError("summary coverage no longer matches original history")
        if history_digest(prefix) != context["source_digest"]:
            raise ConfigError("summary source history changed")
        history = history[len(covered) :]
    return history


def split_old_history(history: list[BaseMessage]) -> tuple[list[BaseMessage], list[BaseMessage]]:
    boundary = max(
        (i for i, m in enumerate(history) if isinstance(m, AIMessage) and m.tool_calls), default=0
    )
    # Exact externally supplied constraints stay raw even when they precede the latest batch.
    explicit_user = [
        i
        for i, m in enumerate(history)
        if isinstance(m, HumanMessage) and m.additional_kwargs.get("context_source") == "user"
    ]
    if explicit_user:
        boundary = min(boundary, min(explicit_user))
    return history[:boundary], history[boundary:]


def history_units(history: list[BaseMessage]) -> list[list[BaseMessage]]:
    """Atomic summary input units; malformed tool pairs must not acquire coverage."""
    units: list[list[BaseMessage]] = []
    index = 0
    while index < len(history):
        message = history[index]
        if isinstance(message, ToolMessage):
            raise ConfigError("orphan tool result in compaction source")
        end = index + 1
        if isinstance(message, AIMessage) and message.tool_calls:
            while end < len(history) and isinstance(history[end], ToolMessage):
                end += 1
            expected = [c.get("id") for c in message.tool_calls]
            actual = [
                m.tool_call_id for m in history[index + 1 : end] if isinstance(m, ToolMessage)
            ]
            if (
                not all(expected)
                or len(set(expected)) != len(expected)
                or set(actual) != set(expected)
                or len(actual) != len(expected)
            ):
                raise ConfigError("incomplete tool batch in compaction source")
        units.append(history[index:end])
        index = end
    return units
