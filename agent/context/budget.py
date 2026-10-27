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

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

from agent.errors import ConfigError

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
    "memory": 0.12,
    "history": 0.40,
}
FIXED_SEGMENTS = ("task", "plan", "failure")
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
        total += estimate_tokens(
            json.dumps(arguments, ensure_ascii=False, default=str)
        )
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
    while kept and isinstance(kept[0], ToolMessage):
        kept.pop(0)
    return kept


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

    def fit(
        self,
        messages: list[BaseMessage],
        *,
        system: str = "",
        tools: list[BaseTool] | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> tuple[list[BaseMessage], BudgetPlan]:
        self.validate(system=system, tools=tools, response_schema=response_schema)
        fixed = self.fixed_tokens(system, tools, response_schema)
        available = max(0, self.window - self.output_reserve - (self.safety or 0) - fixed)
        kept: list[BaseMessage] = []
        used = 0
        for message in reversed(messages):
            cost = message_tokens(message)
            if kept and used + cost > available:
                break
            kept.append(message)
            used += cost
        kept.reverse()
        # 工具调用块被截断时，孤立的 ToolMessage 会被供应商拒绝，直接丢弃。
        while kept and isinstance(kept[0], ToolMessage):
            used -= message_tokens(kept.pop(0))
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
    ) -> tuple[dict[str, list[BaseMessage]], BudgetPlan]:
        """按段配额裁剪，再按淘汰顺序丢旧内容，最后把更早历史压成规则摘要。

        `task`/`plan`/`failure` 是不可裁剪的固定段；`history`/`retrieval`/`memory`
        先各自受配额约束，总量仍超时按 history → retrieval → memory 继续丢弃。
        """
        self.validate(system=system, tools=tools)
        fixed = self.fixed_tokens(system, tools)
        available = max(0, self.window - self.output_reserve - (self.safety or 0) - fixed)
        kept: dict[str, list[BaseMessage]] = {}
        for name, messages in segments.items():
            quota = int(available * SEGMENT_QUOTAS.get(name, 1.0))
            if name in FIXED_SEGMENTS:
                kept[name] = list(messages)
            else:
                kept[name] = _trim_to(messages, quota)
        used = _total_tokens(kept)
        for name in EVICTION_ORDER:
            keep_floor = 1 if name == "history" else 0
            while len(kept.get(name, [])) > keep_floor and used > available:
                dropped = kept[name].pop(0)
                used -= message_tokens(dropped)
        if used > available and kept.get("history"):
            # 最后一步：把残余历史压成规则式摘要（不调 LLM），而不是整段丢弃。
            used -= _total_tokens({"history": kept["history"]})
            kept["history"] = [summarize_messages(kept["history"])]
            used += message_tokens(kept["history"][0])
        plan = BudgetPlan(
            window=self.window,
            output_reserve=self.output_reserve,
            safety=self.safety or 0,
            system_tokens=fixed,
            available=available,
            used=used,
            dropped=sum(
                len(segments.get(name, [])) - len(kept.get(name, [])) for name in segments
            ),
            segments={name: _total_tokens({name: messages}) for name, messages in kept.items()},
        )
        return kept, plan
