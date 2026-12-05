"""模型接口与响应。图内统一使用 LangChain 消息，保留供应商附加字段。"""

from __future__ import annotations

from typing import Any, Protocol, TypeAlias, runtime_checkable

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from agent.types import ToolCall, Usage

Message: TypeAlias = BaseMessage


class LLMResponse(BaseModel):
    """统一计费结果；message 保留完整 AIMessage，测试可直接构造响应。"""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: str = "stop"
    usage: Usage = Field(default_factory=Usage)
    message: AIMessage | None = None
    context_measure: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int = 0

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)

    def as_message(self) -> AIMessage:
        if self.message is not None:
            return self.message
        return AIMessage(
            content=self.text,
            tool_calls=[
                {"id": c.id, "name": c.name, "args": c.arguments, "type": "tool_call"}
                for c in self.tool_calls
            ],
        )


@runtime_checkable
class LLMClient(Protocol):
    """节点共用模型调用契约；工具执行由 ToolNode 单独负责。"""

    def complete(
        self,
        *,
        system: str,
        messages: list[BaseMessage],
        tools: list[BaseTool] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse: ...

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
    ) -> LLMResponse: ...


def build_client(settings: Any | None = None) -> LLMClient:
    """配置 DeepSeek Key 时使用真实模型，否则保留离线演示。"""
    from agent.config import get_settings

    settings = settings or get_settings()
    if settings.has_llm_credentials:
        from agent.llm.deepseek_client import DeepSeekClient

        return DeepSeekClient(settings)
    from agent.llm.scripted import ScriptedClient

    return ScriptedClient.demo()
