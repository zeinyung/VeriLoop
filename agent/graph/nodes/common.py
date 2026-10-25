"""节点依赖、模型调用和预算规则。业务节点只返回发生变化的状态字段。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool

from agent.config import Settings
from agent.context.budget import DEFAULT_CONTEXT_WINDOW, ContextBudget
from agent.graph.state import AgentState
from agent.llm.base import LLMClient, LLMResponse
from agent.memory.backend import MemoryBackend
from agent.observability.events import EventBus, EventType
from agent.rag.retriever import Retriever
from agent.tools.registry import ToolContext, ToolRegistry
from agent.types import Usage


@dataclass
class Deps:
    """一次运行的依赖；工具和上下文在构建图时创建，不在不同运行之间共享。"""

    settings: Settings
    llm: LLMClient
    registry: ToolRegistry
    ctx: ToolContext
    bus: EventBus
    memory: MemoryBackend | None = None
    retriever: Retriever | None = None
    tool_names: list[str] = field(default_factory=list)
    tools: list[BaseTool] = field(default_factory=list)


def over_budget(
    state: AgentState, settings: Any, *, check_iterations: bool = True
) -> str | None:
    """预算检查共用同一实现；最后一次 Act 仍可完成其工具执行和观察。"""
    if check_iterations and state.get("iterations", 0) >= settings.max_iterations:
        return f"hit the iteration ceiling ({settings.max_iterations})"
    usage = state.get("usage", Usage())
    if settings.usd_budget and usage.usd >= settings.usd_budget:
        return f"hit the cost ceiling (${settings.usd_budget:.2f})"
    return None


class ModelNode:
    """节点模型调用的公共入口，统一记录模型、token 和费用事件。"""

    def __init__(self, deps: Deps) -> None:
        self.d = deps

    def _call(
        self, *, system: str, user: str, label: str, model: str | None = None
    ) -> LLMResponse:
        return self._complete(
            system=system, messages=[HumanMessage(content=user)], label=label, model=model
        )

    def _complete(
        self,
        *,
        system: str,
        messages: list[BaseMessage],
        label: str,
        tools: list[BaseTool] | None = None,
        model: str | None = None,
    ) -> LLMResponse:
        budget = ContextBudget(
            window=getattr(self.d.settings, "context_window", DEFAULT_CONTEXT_WINDOW),
            output_reserve=self.d.settings.max_tokens,
        )
        fitted, plan = budget.fit(messages, system=system, tools=tools)
        self.d.bus.emit(EventType.CONTEXT_BUDGET, phase=label, **plan.as_dict())
        response = self.d.llm.complete(
            system=system, messages=fitted, tools=tools, model=model
        )
        self.d.bus.emit(
            EventType.LLM_CALL,
            phase=label,
            model=model or self.d.settings.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cache_read_tokens=response.usage.cache_read_tokens,
            usd=response.usage.usd,
            stop_reason=response.stop_reason,
            context_tokens=plan.used,
            context_dropped=plan.dropped,
            context_budget=plan.as_dict(),
        )
        return response
