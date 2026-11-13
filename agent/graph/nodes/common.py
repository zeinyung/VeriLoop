"""节点依赖、模型调用和预算规则。业务节点只返回发生变化的状态字段。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from agent.config import Settings
from agent.context.budget import ContextBudget
from agent.errors import StructuredOutputError
from agent.graph.state import AgentState
from agent.llm.base import LLMClient, LLMResponse
from agent.memory.openviking_backend import OpenVikingMemoryBackend
from agent.observability.events import EventBus, EventType
from agent.rag.retriever import Retriever
from agent.tools.registry import ToolContext, ToolRegistry
from agent.types import Usage

StructuredModel = TypeVar("StructuredModel", bound=BaseModel)
STRUCTURED_OUTPUT_ATTEMPTS = 2


@dataclass
class Deps:
    """一次运行的依赖；工具和上下文在构建图时创建，不在不同运行之间共享。"""

    settings: Settings
    llm: LLMClient
    registry: ToolRegistry
    ctx: ToolContext
    bus: EventBus
    memory: OpenVikingMemoryBackend | None = None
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
            window=self.d.settings.context_window,
            output_reserve=self.d.settings.max_tokens,
        )
        fitted, plan = budget.fit(messages, system=system, tools=tools)
        self.d.bus.emit(EventType.CONTEXT_BUDGET, phase=label, **plan.as_dict())
        response = self.d.llm.complete(
            system=system, messages=fitted, tools=tools, model=model
        )
        self._emit_llm_call(label, model, response, plan.as_dict())
        return response

    def _call_structured(
        self,
        *,
        system: str,
        user: str,
        label: str,
        output_model: type[StructuredModel],
        schema_name: str,
        model: str | None = None,
    ) -> tuple[StructuredModel, Usage]:
        messages: list[BaseMessage] = [HumanMessage(content=user)]
        schema = output_model.model_json_schema()
        total = Usage()
        issues: list[str] = []
        for attempt in range(1, STRUCTURED_OUTPUT_ATTEMPTS + 1):
            budget = ContextBudget(
                window=self.d.settings.context_window,
                output_reserve=self.d.settings.max_tokens,
            )
            fitted, plan = budget.fit(messages, system=system, response_schema=schema)
            self.d.bus.emit(EventType.CONTEXT_BUDGET, phase=label, **plan.as_dict())
            response = self.d.llm.complete_structured(
                system=system,
                messages=fitted,
                schema_name=schema_name,
                schema=schema,
                model=model,
            )
            total += response.usage
            self._emit_llm_call(label, model, response, plan.as_dict())
            issues = _response_issues(response)
            if not issues:
                try:
                    return output_model.model_validate_json(response.text), total
                except ValidationError as exc:
                    issues = _validation_issues(exc)
            event = (
                EventType.STRUCTURED_OUTPUT_INVALID
                if attempt < STRUCTURED_OUTPUT_ATTEMPTS
                else EventType.STRUCTURED_OUTPUT_EXHAUSTED
            )
            self.d.bus.emit(
                event,
                phase=label,
                schema=schema_name,
                attempt=attempt,
                max_attempts=STRUCTURED_OUTPUT_ATTEMPTS,
                issues=issues,
            )
            if attempt < STRUCTURED_OUTPUT_ATTEMPTS:
                messages.extend(
                    [
                        AIMessage(content=response.text),
                        HumanMessage(content=_repair_prompt(issues)),
                    ]
                )
        raise StructuredOutputError(schema_name, STRUCTURED_OUTPUT_ATTEMPTS, issues)

    def _emit_llm_call(
        self,
        label: str,
        model: str | None,
        response: LLMResponse,
        budget: dict[str, Any],
    ) -> None:
        self.d.bus.emit(
            EventType.LLM_CALL,
            phase=label,
            model=model or self.d.settings.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cache_read_tokens=response.usage.cache_read_tokens,
            usd=response.usage.usd,
            stop_reason=response.stop_reason,
            context_tokens=budget["used"],
            context_dropped=budget["dropped"],
            context_budget=budget,
        )


def _response_issues(response: LLMResponse) -> list[str]:
    if response.tool_calls:
        return ["response: unexpected tool calls"]
    if response.stop_reason not in {"stop", "completed"}:
        return [f"response: incomplete ({response.stop_reason})"]
    return []


def _validation_issues(error: ValidationError) -> list[str]:
    issues: list[str] = []
    for item in error.errors(include_url=False)[:8]:
        location = ".".join(str(part) for part in item["loc"]) or "response"
        issues.append(f"{location}: {item['msg']} [{item['type']}]")
    return issues


def _repair_prompt(issues: list[str]) -> str:
    details = "\n".join(f"- {issue}" for issue in issues)
    return (
        "Your previous response did not satisfy the required JSON Schema.\n"
        f"Validation errors:\n{details}\n"
        "Return one corrected JSON object only. Preserve the intended decision and do not "
        "add commentary or tool calls."
    )
