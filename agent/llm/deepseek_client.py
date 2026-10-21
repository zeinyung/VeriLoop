"""通过 ChatDeepSeek 调用 API，通过 bind_tools 发送标准工具定义。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import SecretStr

from agent.config import Settings
from agent.errors import LLMError
from agent.llm.base import LLMResponse
from agent.llm.pricing import estimate_cost
from agent.types import ToolCall, Usage


class DeepSeekClient:
    """复用聊天模型；API 重试交给集成包，避免叠加重试。"""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._injected = client
        self._models: dict[tuple[str, int, float], Any] = {}

    def _model(self, name: str, max_tokens: int, temperature: float) -> Any:
        if self._injected is not None:
            return self._injected
        key = (name, max_tokens, temperature)
        if key not in self._models:
            from langchain_deepseek import ChatDeepSeek

            self._models[key] = ChatDeepSeek(
                model=name,
                api_key=SecretStr(self.settings.deepseek_api_key),
                base_url=self.settings.deepseek_base_url,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=self.settings.llm_timeout,
                max_retries=self.settings.llm_max_retries,
                extra_body={
                    "thinking": {"type": "enabled" if self.settings.thinking else "disabled"}
                },
            )
        return self._models[key]

    def complete(
        self,
        *,
        system: str,
        messages: list[BaseMessage],
        tools: list[BaseTool] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        name = model or self.settings.model
        chat = self._model(
            name,
            self.settings.max_tokens if max_tokens is None else max_tokens,
            self.settings.temperature if temperature is None else temperature,
        )
        if tools:
            chat = chat.bind_tools(tools)
        try:
            message = chat.invoke([SystemMessage(content=system), *messages])
        except Exception as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        if not isinstance(message, AIMessage):
            raise LLMError("DeepSeek did not return an AIMessage")
        if message.invalid_tool_calls:
            raise LLMError("DeepSeek returned malformed tool arguments; expected JSON objects")
        if any(not c.get("id") for c in message.tool_calls):
            raise LLMError("DeepSeek returned a tool call without a matching call ID")
        return LLMResponse(
            text=message.text,
            tool_calls=[
                ToolCall(id=str(c["id"]), name=c["name"], arguments=c["args"])
                for c in message.tool_calls
            ],
            stop_reason=str(message.response_metadata.get("finish_reason") or "stop"),
            usage=_usage_from(message, name, self.settings),
            message=message,
        )


def _usage_from(message: AIMessage, model: str, settings: Settings) -> Usage:
    """输入字段只记录未缓存部分，缓存 token 单列，避免重复计费。"""
    usage: Mapping[str, Any] = message.usage_metadata or {}
    raw: dict[str, Any] = message.response_metadata.get("token_usage") or {}
    total_input = int(usage.get("input_tokens", raw.get("prompt_tokens", 0)) or 0)
    output = int(usage.get("output_tokens", raw.get("completion_tokens", 0)) or 0)
    details = usage.get("input_token_details") or {}
    cached = int(details.get("cache_read", raw.get("prompt_cache_hit_tokens", 0)) or 0)
    cached = max(0, min(cached, total_input))
    uncached = total_input - cached
    custom_rates = (settings.input_price, settings.output_price, settings.cache_price)
    if any(rate is not None for rate in custom_rates):
        if not all(rate is not None for rate in custom_rates):
            raise LLMError(
                "ACA_INPUT_PRICE, ACA_OUTPUT_PRICE and ACA_CACHE_PRICE must be set together"
            )
        rates = tuple(float(rate) for rate in custom_rates if rate is not None)
    else:
        rates = None
    return Usage(
        input_tokens=uncached,
        output_tokens=output,
        cache_read_tokens=cached,
        requests=1,
        usd=estimate_cost(model, uncached, output, cached, rates=rates),
    )
