"""输入预算：先扣固定项，再裁历史；唯一入口是 `ModelNode._complete`。

口径（写进报告，不声称是 tokenizer 精确值）：
- token 估算按字符数 / 4，中英混排只是近似；
- 可用输入 = 窗口 − 输出预留 − 安全余量 − 系统指令、工具与响应 schema 实占；
- 固定 schema 超过窗口 60% 直接报错，不静默截断系统指令；
- 裁剪从最旧消息开始，遇到工具调用块会一并丢弃孤立的 ToolMessage，保持协议合法。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

from agent.errors import ConfigError, ContextBudgetError

DEFAULT_CONTEXT_WINDOW = 128_000
SYSTEM_SHARE_LIMIT = 0.60
CHARS_PER_TOKEN = 4
SAFETY_FLOOR = 1024

# 段配额（占"可用输入"的比例，设计 §2.6）；task/plan 不可裁剪。
SEGMENT_QUOTAS: dict[str, float] = {
    "task": 0.05,
    "plan": 0.08,
    "failure": 0.15,
    "retrieval": 0.20,
    "memory": 0.10,
    "summary": 0.15,
    "history": 0.55,
}
FIXED_SEGMENTS = ("task", "plan", "failure", "summary", "repair")
# 超总量时的淘汰顺序：旧普通历史 → 旧检索块 → 旧记忆 → 规则式历史摘要。
EVICTION_ORDER = ("history", "retrieval", "memory")


def estimate_tokens(text: str) -> int:
    """字符近似估算；同一口径用于预算、事件与测试。"""
    if not text:
        return 0
    return max(1, len(text) // CHARS_PER_TOKEN)


def message_tokens(message: BaseMessage) -> int:
    content = message.content
    if isinstance(content, str):
        text = content
    else:
        text = json.dumps(content, ensure_ascii=False, default=str)
    total = estimate_tokens(text)
    calls = getattr(message, "tool_calls", None) or []
    if calls:
        arguments = [
            call.get("args", {}) if isinstance(call, dict) else getattr(call, "arguments", {})
            for call in calls
        ]
        total += estimate_tokens(json.dumps(arguments, ensure_ascii=False, default=str))
    return total


def tool_schema_tokens(tools: list[BaseTool] | None) -> int:
    if not tools:
        return 0
    schemas = []
    for tool in tools:
        schema = getattr(tool, "args_schema", None)
        if schema is not None and hasattr(schema, "model_json_schema"):
            schemas.append(schema.model_json_schema())
        else:
            schemas.append({"name": tool.name, "description": tool.description})
    return estimate_tokens(json.dumps(schemas, ensure_ascii=False, default=str))


def summarize_messages(messages: list[BaseMessage], limit: int = 8) -> HumanMessage:
    """规则式历史摘要：不调用 LLM，只保留最近少量行并标注省略数量。"""
    lines: list[str] = []
    for message in messages[-limit:]:
        content = message.content
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        lines.append(f"- {message.type}: {content[:120]}")
    omitted = max(0, len(messages) - limit)
    body = "\n".join(lines) if lines else "(no earlier history)"
    if omitted:
        body = f"...[{omitted} earlier message(s) omitted]\n" + body
    return HumanMessage(content="Earlier history summary:\n" + body)


def fit_failure_evidence(
    essential: Sequence[str],
    detail: str,
    stdout: str,
    *,
    quota_tokens: int,
) -> list[str]:
    """失败证据分层：① 必保、② stderr 尾部 40 行、③ 完整 stdout 可丢。"""
    kept = [item for item in essential if item]
    used = sum(estimate_tokens(item) for item in kept)
    remaining = max(0, quota_tokens - used)
    if detail:
        tail = "\n".join(detail.splitlines()[-40:])
        cost = estimate_tokens(tail)
        if cost <= remaining:
            kept.append(tail)
            remaining = max(0, remaining - cost)
        else:
            allowed_chars = remaining * CHARS_PER_TOKEN
            if allowed_chars > 0:
                truncated = tail[:allowed_chars]
                omitted = max(0, len(tail.splitlines()) - len(truncated.splitlines()))
                kept.append(truncated + f"\n...[省略 {omitted} 行]")
            remaining = 0
    if stdout and remaining > 0:
        tail = "\n".join(stdout.splitlines()[-20:])
        if estimate_tokens(tail) <= remaining:
            kept.append(tail)
    return kept


def _trim_to(messages: list[BaseMessage], quota: int) -> list[BaseMessage]:
    kept: list[BaseMessage] = []
    used = 0
    for message in reversed(messages):
        cost = message_tokens(message)
        if kept and used + cost > quota:
            break
        kept.append(message)
        used += cost
    kept.reverse()
    return complete_tool_blocks(kept)


def complete_tool_blocks(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Only pass complete assistant tool-call batches and their matching results."""
    kept: list[BaseMessage] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if isinstance(message, ToolMessage):
            index += 1
            continue
        if not isinstance(message, AIMessage) or not message.tool_calls:
            kept.append(message)
            index += 1
            continue
        end = index + 1
        while end < len(messages) and isinstance(messages[end], ToolMessage):
            end += 1
        expected = [str(call["id"]) for call in message.tool_calls if call.get("id")]
        actual = [
            result.tool_call_id
            for result in messages[index + 1 : end]
            if isinstance(result, ToolMessage)
        ]
        if (
            len(expected) == len(message.tool_calls)
            and len(expected) == len(set(expected))
            and sorted(expected) == sorted(actual)
        ):
            kept.extend(messages[index:end])
        index = end
    return kept


def latest_tool_tail(history: list[BaseMessage]) -> list[BaseMessage]:
    """The last call batch and subsequent messages are indivisible for Act."""
    for i in range(len(history) - 1, -1, -1):
        message = history[i]
        if isinstance(message, AIMessage) and message.tool_calls:
            return history[i:]
    return []


def _total_tokens(segments: dict[str, list[BaseMessage]]) -> int:
    return sum(message_tokens(message) for messages in segments.values() for message in messages)


@dataclass
class BudgetPlan:
    """一次调用的预算事实；写入 LLM_CALL 事件供 trace/metrics 复核。"""

    window: int
    output_reserve: int
    safety: int
    system_tokens: int
    available: int
    used: int
    dropped: int
    segments: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, int]:
        return {
            "window": self.window,
            "output_reserve": self.output_reserve,
            "safety": self.safety,
            "system_tokens": self.system_tokens,
            "available": self.available,
            "used": self.used,
            "dropped": self.dropped,
            **self.segments,
        }


@dataclass
class ContextBudget:
    """固定项先扣、再裁历史；默认窗口 128k，可由调用方覆盖。"""

    window: int = DEFAULT_CONTEXT_WINDOW
    output_reserve: int = 4096
    safety: int | None = None

    def __post_init__(self) -> None:
        if self.safety is None:
            self.safety = max(SAFETY_FLOOR, self.window // 64)

    def fixed_tokens(
        self,
        system: str,
        tools: list[BaseTool] | None,
        response_schema: dict[str, Any] | None = None,
    ) -> int:
        schema_tokens = (
            estimate_tokens(json.dumps(response_schema, ensure_ascii=False))
            if response_schema
            else 0
        )
        return estimate_tokens(system) + tool_schema_tokens(tools) + schema_tokens

    def validate(
        self,
        *,
        system: str,
        tools: list[BaseTool] | None,
        response_schema: dict[str, Any] | None = None,
    ) -> None:
        fixed = self.fixed_tokens(system, tools, response_schema)
        if fixed > self.window * SYSTEM_SHARE_LIMIT:
            raise ConfigError(
                f"system prompt + schemas occupy about {fixed} tokens, over "
                f"{SYSTEM_SHARE_LIMIT:.0%} of the {self.window}-token window; "
                "shrink the prompt or the tool schema instead of truncating it silently"
            )

    def _capacity(
        self,
        *,
        system: str,
        tools: list[BaseTool] | None,
        response_schema: dict[str, Any] | None = None,
    ) -> tuple[int, int]:
        fixed = self.fixed_tokens(system, tools, response_schema)
        available = self.window - self.output_reserve - (self.safety or 0) - fixed
        if available < 0:
            raise ContextBudgetError(
                f"fixed overhead exceeds context window: available={available}, "
                f"window={self.window}, output_reserve={self.output_reserve}, "
                f"safety={self.safety or 0}, system_tokens={fixed}",
                reason_code="fixed_overhead",
                required=fixed,
            )
        self.validate(system=system, tools=tools, response_schema=response_schema)
        return fixed, available

    def fit(
        self,
        messages: list[BaseMessage],
        *,
        system: str = "",
        tools: list[BaseTool] | None = None,
        response_schema: dict[str, Any] | None = None,
        preserve_all: bool = False,
    ) -> tuple[list[BaseMessage], BudgetPlan]:
        fixed, available = self._capacity(
            system=system, tools=tools, response_schema=response_schema
        )
        kept: list[BaseMessage] = list(messages) if preserve_all else []
        if not preserve_all:
            used = 0
            for message in reversed(messages):
                cost = message_tokens(message)
                if kept and used + cost > available:
                    break
                kept.append(message)
                used += cost
            kept.reverse()
        # A truncated tool batch cannot be sent as a partial provider request.
        kept = complete_tool_blocks(kept)
        used = sum(message_tokens(message) for message in kept)
        if used > available:
            raise ContextBudgetError(
                f"{'protected messages' if preserve_all else 'latest message'} "
                f"exceeds context budget: available={available}, required={used}",
                reason_code="protected_messages" if preserve_all else "latest_message",
                required=used,
            )
        plan = BudgetPlan(
            window=self.window,
            output_reserve=self.output_reserve,
            safety=self.safety or 0,
            system_tokens=fixed,
            available=available,
            used=used,
            dropped=len(messages) - len(kept),
            segments={"messages": used},
        )
        return kept, plan

    def fit_segments(
        self,
        segments: dict[str, list[BaseMessage]],
        *,
        system: str = "",
        tools: list[BaseTool] | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> tuple[dict[str, list[BaseMessage]], BudgetPlan]:
        """按段配额裁剪，再按淘汰顺序丢旧内容，最后把更早历史压成规则摘要。

        `task`/`plan`/`failure` 与最新完整工具批次及其后续消息不可裁剪；其余
        `history`/`retrieval`/`memory` 先受配额约束，再按淘汰顺序继续减量。
        """
        fixed, available = self._capacity(
            system=system, tools=tools, response_schema=response_schema
        )
        history = complete_tool_blocks(list(segments.get("history", [])))
        protected_tail = latest_tool_tail(history)
        protected_start = len(history) - len(protected_tail)
        protected_tokens = sum(message_tokens(message) for message in protected_tail)
        fixed_used = (
            _total_tokens({name: segments.get(name, []) for name in FIXED_SEGMENTS})
            + protected_tokens
        )
        if fixed_used > available:
            raise ContextBudgetError(
                f"fixed segments exceed context budget: available={available}, "
                f"required={fixed_used}",
                reason_code="protected_segments",
                required=fixed_used,
            )
        kept: dict[str, list[BaseMessage]] = {}
        for name, messages in segments.items():
            quota = int(max(0, available - fixed_used) * SEGMENT_QUOTAS.get(name, 1.0))
            if name in FIXED_SEGMENTS:
                kept[name] = list(messages)
            elif name == "history" and protected_tail:
                kept[name] = (
                    _trim_to(history[:protected_start], max(0, quota - protected_tokens))
                    + protected_tail
                )
            else:
                kept[name] = _trim_to(messages, quota)
        used = _total_tokens(kept)
        for name in ("history", "retrieval", "memory"):
            original = history if name == "history" else segments.get(name, [])
            if not original:
                continue
            candidate = _trim_to(
                original, max(0, available - used + _total_tokens({name: kept.get(name, [])}))
            )
            if len(candidate) > len(kept.get(name, [])):
                kept[name] = candidate
                used = _total_tokens(kept)
        for name in EVICTION_ORDER:
            keep_floor = max(1, len(protected_tail)) if name == "history" else 0
            while len(kept.get(name, [])) > keep_floor and used > available:
                kept[name].pop(0)
                if name == "history":
                    kept[name] = complete_tool_blocks(kept[name])
                used = _total_tokens(kept)
        if used > available and kept.get("history") and not protected_tail:
            # 最后一步：把残余历史压成规则式摘要（不调 LLM），而不是整段丢弃。
            used -= _total_tokens({"history": kept["history"]})
            kept["history"] = [summarize_messages(kept["history"])]
            used += message_tokens(kept["history"][0])
        if used > available and kept.get("history") and not protected_tail:
            kept["history"] = []
            used = _total_tokens(kept)
        if used > available:
            raise ContextBudgetError(
                f"segmented context exceeds budget: available={available}, required={used}",
                reason_code="segmented_context",
                required=used,
            )
        plan = BudgetPlan(
            window=self.window,
            output_reserve=self.output_reserve,
            safety=self.safety or 0,
            system_tokens=fixed,
            available=available,
            used=used,
            dropped=sum(len(segments.get(name, [])) - len(kept.get(name, [])) for name in segments),
            segments={name: _total_tokens({name: messages}) for name, messages in kept.items()},
        )
        return kept, plan
