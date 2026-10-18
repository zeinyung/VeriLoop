"""与模型供应商无关的聊天接口。

代码库其余部分只了解 `LLMClient`、`Message` 和 `LLMResponse`。
更换供应商或在测试中换入脚本化客户端时，都不需要修改循环逻辑。
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agent.types import ToolCall, Usage


class Message(BaseModel):
    role: str
    content: Any

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role="user", content=text)

    @classmethod
    def assistant(cls, content: Any) -> Message:
        return cls(role="assistant", content=content)

    @classmethod
    def tool_results(cls, blocks: list[dict[str, Any]]) -> Message:
        return cls(role="user", content=blocks)


class LLMResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: Usage = Field(default_factory=Usage)
    raw_content: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


@runtime_checkable
class LLMClient(Protocol):
    """Agent 使用聊天模型所需的最小接口。"""

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse: ...


def build_client(settings: Any | None = None) -> LLMClient:
    """根据配置选择客户端。

    没有 API Key 时回退到脚本化客户端，确保全新检出的代码也能运行仪表盘、
    测试和 `aca demo`。
    """
    from agent.config import get_settings

    settings = settings or get_settings()
    if settings.has_llm_credentials:
        from agent.llm.anthropic_client import AnthropicClient

        return AnthropicClient(settings)

    from agent.llm.scripted import ScriptedClient

    return ScriptedClient.demo()
