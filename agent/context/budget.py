"""输入预算：先扣固定项，再裁历史；唯一入口是 `ModelNode._complete`。

口径（写进报告，不声称是 tokenizer 精确值）：
- token 估算按字符数 / 4，中英混排只是近似；
- 可用输入 = 窗口 − 输出预留 − 安全余量 − 系统指令与工具 schema 实占；
- 系统指令 + 工具 schema 超过窗口 60% 直接报错，不静默截断系统指令；
- 裁剪从最旧消息开始，遇到工具调用块会一并丢弃孤立的 ToolMessage，保持协议合法。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.tools import BaseTool

from agent.errors import ConfigError

DEFAULT_CONTEXT_WINDOW = 128_000
SYSTEM_SHARE_LIMIT = 0.60
CHARS_PER_TOKEN = 4
SAFETY_FLOOR = 1024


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

    def fixed_tokens(self, system: str, tools: list[BaseTool] | None) -> int:
        return estimate_tokens(system) + tool_schema_tokens(tools)

    def validate(self, *, system: str, tools: list[BaseTool] | None) -> None:
        fixed = self.fixed_tokens(system, tools)
        if fixed > self.window * SYSTEM_SHARE_LIMIT:
            raise ConfigError(
                f"system prompt + tool schema occupy about {fixed} tokens, over "
                f"{SYSTEM_SHARE_LIMIT:.0%} of the {self.window}-token window; "
                "shrink the prompt or the tool schema instead of truncating it silently"
            )

    def fit(
        self,
        messages: list[BaseMessage],
        *,
        system: str = "",
        tools: list[BaseTool] | None = None,
    ) -> tuple[list[BaseMessage], BudgetPlan]:
        self.validate(system=system, tools=tools)
        fixed = self.fixed_tokens(system, tools)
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
