"""DeepSeek 工具调用与 Responses API 结构化输出适配。"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any, Protocol

import httpx
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import SecretStr

from agent.config import Settings
from agent.errors import LLMError, ProviderContextOverflow
from agent.llm.base import LLMResponse
from agent.llm.pricing import estimate_cost
from agent.llm.requests import request_payload
from agent.types import ToolCall, Usage


class RequestBudget(Protocol):
    """Optional paid-request boundary, after final counting and before transport."""

    def reserve(self, inputs: int, outputs: int) -> float: ...
    def settle(self, usage: Usage) -> None: ...


class DeepSeekClient:
    """复用聊天模型；API 重试交给集成包，避免叠加重试。"""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        responses_client: httpx.Client | None = None,
        *,
        budget: RequestBudget | None = None,
    ) -> None:
        self._budget = budget
        self.settings = settings
        self._injected = client
        self._responses_client = responses_client
        self._models: dict[tuple[str, int, float], Any] = {}
        self._counts: OrderedDict[str, int] = OrderedDict()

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
        started = time.perf_counter()
        measure = self._verify_context(
            request_payload(
                system=system,
                messages=messages,
                tools=tools,
                model=name,
                max_tokens=self.settings.max_tokens if max_tokens is None else max_tokens,
                thinking=self.settings.thinking,
            )
        )
        chat = self._model(
            name,
            self.settings.max_tokens if max_tokens is None else max_tokens,
            self.settings.temperature if temperature is None else temperature,
        )
        if tools:
            chat = chat.bind_tools(tools)
        options = {}
        if self._budget:
            limit = self.settings.max_tokens if max_tokens is None else max_tokens
            options["timeout"] = self._budget.reserve(measure["counted_input"], limit)
        try:
            message = chat.invoke([SystemMessage(content=system), *messages], **options)
        except Exception as exc:
            if _is_context_overflow(exc):
                raise ProviderContextOverflow("provider rejected context capacity") from exc
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        if not isinstance(message, AIMessage):
            raise LLMError("DeepSeek did not return an AIMessage")
        usage = _usage_from(message, name, self.settings)
        if self._budget:
            raw = message.response_metadata.get("token_usage") or {}
            if not message.usage_metadata and raw.get("completion_tokens") is None:
                raise LLMError("missing Chat usage")
            self._budget.settle(usage)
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
            usage=usage,
            message=message,
            context_measure=measure,
            duration_ms=int((time.perf_counter() - started) * 1000),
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
        started = time.perf_counter()
        payload = request_payload(
            system=system,
            messages=messages,
            model=name,
            max_tokens=self.settings.max_tokens if max_tokens is None else max_tokens,
            thinking=self.settings.thinking,
            schema=schema,
            schema_name=schema_name,
        )
        if not self.settings.thinking:
            payload["temperature"] = (
                self.settings.temperature if temperature is None else temperature
            )
        measure = self._verify_context(payload)
        timeout = float(self.settings.llm_timeout)
        if self._budget:
            timeout = self._budget.reserve(measure["counted_input"], payload["max_output_tokens"])
        try:
            body = self._post_response(payload, timeout)
        except httpx.HTTPStatusError as exc:
            if _is_context_overflow(exc):
                raise ProviderContextOverflow("provider rejected context capacity") from exc
            raise LLMError(
                f"DeepSeek Responses API returned HTTP {exc.response.status_code}"
            ) from exc
        except (httpx.RequestError, ValueError, TypeError) as exc:
            raise LLMError(f"DeepSeek Responses API failed: {type(exc).__name__}: {exc}") from exc

        usage = _usage_from_response(body, name, self.settings)
        if self._budget:
            if (body.get("usage") or {}).get("output_tokens") is None:
                raise LLMError("missing Responses usage")
            self._budget.settle(usage)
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
            usage=usage,
            context_measure=measure,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )

    def _post_response(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        url = self.settings.deepseek_base_url.rstrip("/") + "/responses"
        headers = {
            "Authorization": f"Bearer {self.settings.deepseek_api_key}",
            "Content-Type": "application/json",
        }
        if self._responses_client is not None:
            response = self._responses_client.post(url, headers=headers, json=payload)
        else:
            transport = httpx.HTTPTransport(retries=self.settings.llm_max_retries)
            with httpx.Client(timeout=timeout, transport=transport) as client:
                response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise TypeError("response body must be a JSON object")
        return body

    def _verify_context(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Custom transports do not waive counting. Offline protocol tests choose
        # the explicit approximate mode; production callers still fail closed.
        from agent.context.budget import estimate_tokens
        from agent.context.tokenizer import official_counter
        from agent.errors import ContextBudgetError

        started = time.perf_counter()
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(serialized.encode()).hexdigest()
        cache_hit = False
        if self.settings.context_counting == "official":
            counter = official_counter(self.settings.context_tokenizer_dir)
            cache_key = f"{counter.version}:{digest}"
            cache_hit = cache_key in self._counts
            count = self._counts[cache_key] if cache_hit else counter.count(payload)
            self._counts[cache_key] = count
            self._counts.move_to_end(cache_key)
            if len(self._counts) > 16:
                self._counts.popitem(last=False)
            version = "v41_" + counter.version
        else:
            count = estimate_tokens(serialized)
            version = "chars_div_4"
        reserve = int(payload.get("max_output_tokens", payload.get("max_tokens", 0)))
        safety = max(self.settings.context_safety_tokens, self.settings.context_window // 64)
        available = self.settings.context_window - reserve - safety
        if count > available:
            raise ContextBudgetError(
                f"final provider request requires {count} input tokens; capacity={available}",
                reason_code="tokenizer_overflow",
                required=count,
            )
        return {
            "protocol": "responses" if "input" in payload else "chat",
            "counter_version": version,
            "request_digest": digest,
            "rough_input": estimate_tokens(serialized),
            "counted_input": count,
            "counter_cache_hit": cache_hit,
            "counting_mode": self.settings.context_counting,
            "counter_latency_ms": int((time.perf_counter() - started) * 1000),
            "safety": safety,
        }


def _is_context_overflow(error: Exception) -> bool:
    codes = {"context_length_exceeded", "context_window_exceeded", "max_context_length_exceeded"}
    if getattr(error, "code", None) in codes:
        return True
    if isinstance(error, httpx.HTTPStatusError):
        try:
            body = error.response.json()
        except ValueError:
            return False
        if isinstance(body, dict):
            detail = body.get("error", {})
            return isinstance(detail, dict) and detail.get("code") in codes
    return False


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
