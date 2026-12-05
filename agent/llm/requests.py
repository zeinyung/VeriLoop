"""Owned protocol serialization shared by transport and context counting."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    convert_to_openai_messages,
)
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from agent.errors import LLMError


def response_input(message: BaseMessage) -> dict[str, str]:
    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, AIMessage):
        role = "assistant"
    else:
        raise LLMError(f"unsupported Responses API message type: {message.type}")
    return {"role": role, "content": str(message.text)}


def request_payload(
    *,
    system: str,
    messages: list[BaseMessage],
    model: str,
    max_tokens: int,
    thinking: bool,
    tools: list[BaseTool] | None = None,
    schema: dict[str, Any] | None = None,
    schema_name: str = "response",
) -> dict[str, Any]:
    if schema is not None:
        return {
            "model": model,
            "instructions": system,
            "input": [response_input(m) for m in messages],
            "max_output_tokens": max_tokens,
            "reasoning": {"effort": "high" if thinking else "none"},
            "text": {"format": {"type": "json_schema", "name": schema_name, "schema": schema}},
        }
    payload: dict[str, Any] = {
        "model": model,
        "messages": convert_to_openai_messages([SystemMessage(content=system), *messages]),
        "max_tokens": max_tokens,
        "thinking": {"type": "enabled" if thinking else "disabled"},
    }
    if tools:
        payload["tools"] = [convert_to_openai_tool(t) for t in tools]
    return payload
