"""DeepSeek 工具调用与 Responses API 结构化输出适配。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import SecretStr

from agent.config import Settings
from agent.errors import LLMError
from agent.llm.base import LLMResponse
from agent.llm.pricing import estimate_cost
from agent.types import ToolCall, Usage


class DeepSeekClient:
    """复用聊天模型；API 重试交给集成包，避免叠加重试。"""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        responses_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self._injected = client
        self._responses_client = responses_client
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

    def complete_structured(
        self,
        *,
        system: str,
        messages: list[BaseMessage],
        schema_name: str,
        schema: dict[str, Any],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Use the Responses API so the provider constrains output to the JSON Schema."""
        name = model or self.settings.model
        payload: dict[str, Any] = {
            "model": name,
            "instructions": system,
            "input": [_response_input(message) for message in messages],
            "max_output_tokens": self.settings.max_tokens if max_tokens is None else max_tokens,
            "reasoning": {"effort": "high" if self.settings.thinking else "none"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "schema": schema,
                }
            },
        }
        if not self.settings.thinking:
            payload["temperature"] = (
                self.settings.temperature if temperature is None else temperature
            )
        try:
            body = self._post_response(payload)
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"DeepSeek Responses API returned HTTP {exc.response.status_code}"
            ) from exc
        except (httpx.RequestError, ValueError, TypeError) as exc:
            raise LLMError(f"DeepSeek Responses API failed: {type(exc).__name__}: {exc}") from exc

        status = str(body.get("status") or "")
        if status == "failed":
            error = body.get("error") or {}
            code = error.get("code") if isinstance(error, dict) else None
            raise LLMError(f"DeepSeek Responses API failed: {code or 'provider error'}")
        if status not in {"completed", "incomplete"}:
            raise LLMError(f"DeepSeek Responses API returned unexpected status {status!r}")
        stop_reason = "stop"
        if status == "incomplete":
            details = body.get("incomplete_details") or {}
            stop_reason = str(details.get("reason") or "incomplete")
        return LLMResponse(
            text=_response_text(body),
            stop_reason=stop_reason,
            usage=_usage_from_response(body, name, self.settings),
        )

    def _post_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.settings.deepseek_base_url.rstrip("/") + "/responses"
        headers = {
            "Authorization": f"Bearer {self.settings.deepseek_api_key}",
            "Content-Type": "application/json",
        }
        if self._responses_client is not None:
            response = self._responses_client.post(url, headers=headers, json=payload)
        else:
            transport = httpx.HTTPTransport(retries=self.settings.llm_max_retries)
            with httpx.Client(timeout=self.settings.llm_timeout, transport=transport) as client:
                response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise TypeError("response body must be a JSON object")
        return body


def _response_input(message: BaseMessage) -> dict[str, str]:
    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, AIMessage):
        role = "assistant"
    else:
        raise LLMError(f"unsupported Responses API message type: {message.type}")
    return {"role": role, "content": str(message.text)}


def _response_text(body: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in body.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            if isinstance(content, dict) and content.get("type") == "output_text":
                parts.append(str(content.get("text") or ""))
    return "".join(parts)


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
    rates = _pricing_rates(settings)
    return Usage(
        input_tokens=uncached,
        output_tokens=output,
        cache_read_tokens=cached,
        requests=1,
        usd=estimate_cost(model, uncached, output, cached, rates=rates),
    )


def _usage_from_response(body: dict[str, Any], model: str, settings: Settings) -> Usage:
    usage = body.get("usage") or {}
    if not isinstance(usage, dict):
        raise LLMError("DeepSeek Responses API returned invalid usage metadata")
    total_input = int(usage.get("input_tokens") or 0)
    output = int(usage.get("output_tokens") or 0)
    details = usage.get("input_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    cached = max(0, min(cached, total_input))
    uncached = total_input - cached
    return Usage(
        input_tokens=uncached,
        output_tokens=output,
        cache_read_tokens=cached,
        requests=1,
        usd=estimate_cost(model, uncached, output, cached, rates=_pricing_rates(settings)),
    )


def _pricing_rates(settings: Settings) -> tuple[float, ...] | None:
    custom = (settings.input_price, settings.output_price, settings.cache_price)
    if not any(rate is not None for rate in custom):
        return None
    if not all(rate is not None for rate in custom):
        raise LLMError("ACA_INPUT_PRICE, ACA_OUTPUT_PRICE and ACA_CACHE_PRICE must be set together")
    return tuple(float(rate) for rate in custom if rate is not None)
