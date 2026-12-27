"""节点依赖、模型调用和预算规则。业务节点只返回发生变化的状态字段。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from agent.config import Settings
from agent.context.assembly import ContextBuilder
from agent.context.budget import ContextBudget
from agent.context.tokenizer import official_counter
from agent.errors import (
    ConfigError,
    ContextBudgetError,
    ProviderContextOverflow,
    StoreError,
    StructuredOutputError,
    TokenizerError,
)
from agent.graph.state import AgentState
from agent.graph.strategy import CONTROL_TOOLS, control_name
from agent.llm.base import LLMClient, LLMResponse
from agent.llm.deepseek_client import DeepSeekClient
from agent.llm.requests import request_payload
from agent.memory.openviking_backend import OpenVikingMemoryBackend
from agent.memory.scope import run_scope
from agent.observability.events import EventBus, EventType
from agent.rag.retriever import Retriever, source_is_fresh
from agent.tools.registry import ToolContext, ToolRegistry
from agent.types import RetrievedChunk, ToolResult, Usage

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

    def actor_tools(self, state: AgentState) -> list[BaseTool]:
        control = control_name(state, self.settings.max_iterations, before_act=True)
        return [
            t
            for t in self.tools
            if (t.name not in CONTROL_TOOLS or t.name == control)
            and not (state.get("acceptance_criteria") and t.name == "propose_goal_checks")
        ]


def over_budget(state: AgentState, settings: Any, *, check_iterations: bool = True) -> str | None:
    """预算检查共用同一实现；最后一次 Act 仍可完成其工具执行和观察。"""
    if check_iterations and state.get("iterations", 0) >= settings.max_iterations:
        return f"hit the iteration ceiling ({settings.max_iterations})"
    usage = state.get("usage", Usage())
    if settings.usd_budget and usage.usd >= settings.usd_budget:
        return f"hit the cost ceiling (${settings.usd_budget:.2f})"
    return None


def recent_tool_facts(state: AgentState, current_ids: set[str]) -> list[str]:
    """Bounded prior tool outcomes, taken from recorded messages rather than model prose."""
    calls = {
        call["id"]: call
        for message in state.get("messages", [])
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    }
    facts: list[str] = []
    for message in state.get("messages", []):
        if not isinstance(message, ToolMessage) or message.tool_call_id in current_ids:
            continue
        artifact = message.artifact
        if not isinstance(artifact, dict) or artifact.get("call_id") != message.tool_call_id:
            continue
        try:
            result = ToolResult.model_validate(artifact)
        except ValueError:
            continue
        call = calls.get(message.tool_call_id)
        target = call["args"].get("path") if call and call["name"] == result.tool else None
        label = f"{result.tool} {target}" if isinstance(target, str) else result.tool
        facts.append(f"{label} ({'succeeded' if result.ok else 'failed'}): {result.truncated(500)}")
    return facts[-8:]


class ModelNode:
    """节点模型调用的公共入口，统一记录模型、token 和费用事件。"""

    def __init__(self, deps: Deps) -> None:
        self.d = deps

    def _counter(self, system, model, tools=None, schema=None, schema_name="response"):
        if not isinstance(self.d.llm, DeepSeekClient):
            return None
        if self.d.settings.context_counting == "approximate":
            self.d.bus.emit(
                EventType.WARNING, message="context counting explicitly degraded to approximate"
            )
            return None

        def count(messages):
            return official_counter(self.d.settings.context_tokenizer_dir).count(
                request_payload(
                    system=system,
                    messages=messages,
                    tools=tools,
                    schema=schema,
                    schema_name=schema_name,
                    model=model or self.d.settings.model,
                    max_tokens=self.d.settings.max_tokens,
                    thinking=self.d.settings.thinking,
                )
            )

        return count

    def _source_updates(self, state: AgentState) -> AgentState:
        """已有记忆和检索片段
        → 核对记忆 ID、项目作用域和文件内容
        → 去掉无法确认的旧资料
        → 重建本轮可用的记忆、片段、context 和 citations"""
        updates = AgentState()
        if state.get("memories") and "memory_fact_ids" not in state:
            updates["memory_fact_ids"] = []
            updates["memories"] = (
                "Historical memory snapshot has no source identities and was not injected. "
                "Recall current memory if needed."
            )
            self.d.bus.emit(
                EventType.CONTEXT_SOURCE_INVALIDATED, reason_code="legacy_memory_without_sources"
            )
        if state.get("memory_fact_ids"):
            current_facts = []
            unavailable = False
            scope = run_scope(self.d.ctx)
            for memory_id in state["memory_fact_ids"]:
                try:
                    fact = self.d.memory.get_fact(memory_id, scope=scope) if self.d.memory else None
                except StoreError:
                    unavailable = True
                    fact = None
                if (
                    fact is not None
                    and fact.injectable
                    and fact.metadata.scope_id == scope.scope_id
                ):
                    current_facts.append(fact)
                else:
                    self.d.bus.emit(
                        EventType.CONTEXT_SOURCE_INVALIDATED,
                        source_id=memory_id,
                        reason_code="memory_unavailable_or_invalid",
                    )
            updates["memories"] = "\n".join(
                f"- [{f.id}; v{f.metadata.version}; {f.metadata.type}] {f.description}: {f.content}"
                for f in current_facts
            )
            if unavailable:
                updates["memories"] += (
                    "\nSome recalled memories are unavailable; no stale body was injected."
                )
            # Keep IDs during an outage so a later safe boundary can revalidate.
        watcher = self.d.ctx.scratch.get("workspace_watcher")
        if watcher is not None:
            change = watcher.scan(full=True)
            if self.d.ctx.on_files_changed is not None:
                self.d.ctx.on_files_changed(change)
            updates.update(
                AgentState(
                    workspace_version=change.workspace_version,
                    workspace_digest=change.snapshot.workspace_digest,
                    workspace_files=dict(change.snapshot.digests),
                )
            )
        chunks: list[RetrievedChunk] = []
        for chunk in state.get("retrieved_chunks", []):
            if source_is_fresh(chunk, workspace=self.d.ctx.workspace.root):
                chunks.append(chunk)
            else:
                self.d.bus.emit(
                    EventType.CONTEXT_SOURCE_INVALIDATED,
                    source_id=chunk.id,
                    reason_code="source_not_current_or_unavailable",
                )
        if state.get("context") and not state.get("retrieved_chunks"):
            # 旧 checkpoint 无来源身份，不能把旧文本猜成当前工作区事实。
            self.d.bus.emit(
                EventType.CONTEXT_SOURCE_INVALIDATED,
                reason_code="legacy_context_without_sources",
            )
        updates.update(
            AgentState(
                retrieved_chunks=chunks,
                context=Retriever.as_context_block(chunks),
                citations=[chunk.citation() for chunk in chunks],
            )
        )
        return updates

    def _call(self, *, system: str, user: str, label: str, model: str | None = None) -> LLMResponse:
        return self._complete(
            system=system, messages=[HumanMessage(content=user)], label=label, model=model
        )

    def _complete(
        self,
        *,
        system: str,
        messages: list[BaseMessage] | None = None,
        segments: dict[str, list[BaseMessage]] | None = None,
        label: str,
        tools: list[BaseTool] | None = None,
        model: str | None = None,
    ) -> LLMResponse:
        budget = ContextBudget(
            window=self.d.settings.context_window,
            output_reserve=self.d.settings.max_tokens,
            safety=max(self.d.settings.context_safety_tokens, self.d.settings.context_window // 64),
        )
        if (messages is None) == (segments is None):
            raise ValueError("provide either messages or context segments")
        try:
            prepared = ContextBuilder(budget).build(
                phase=label,
                system=system,
                messages=messages,
                segments=segments,
                tools=tools,
                count=self._counter(system, model, tools),
            )
            fitted, plan = prepared.messages, prepared.budget
        except (ContextBudgetError, ConfigError) as exc:
            self._emit_budget_rejection(label, model, budget, system, exc, tools=tools)
            raise
        self.d.bus.emit(
            EventType.CONTEXT_BUDGET,
            phase=label,
            manifest={
                **prepared.manifest,
                "model": model or self.d.settings.model,
                "counting_mode": self.d.settings.context_counting
                if isinstance(self.d.llm, DeepSeekClient)
                else "offline_approximate",
            },
            **plan.as_dict(),
        )
        try:
            response = self.d.llm.complete(system=system, messages=fitted, tools=tools, model=model)
        except ProviderContextOverflow:
            self.d.bus.emit(
                EventType.CONTEXT_PROVIDER_OVERFLOW,
                phase=label,
                model=model or self.d.settings.model,
            )
            raise
        if (
            label == "act"
            and len(response.tool_calls) == 1
            and response.tool_calls[0].name in CONTROL_TOOLS
        ):
            label = "act_" + response.tool_calls[0].name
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
        input_segments: dict[str, list[BaseMessage]] | None = None,
        control_state: AgentState | None = None,
    ) -> tuple[StructuredModel, Usage]:
        messages: list[BaseMessage] = (
            [] if input_segments is not None else [HumanMessage(content=user)]
        )
        schema = output_model.model_json_schema()
        total = Usage()
        issues: list[str] = []
        for attempt in range(1, STRUCTURED_OUTPUT_ATTEMPTS + 1):
            budget = ContextBudget(
                window=self.d.settings.context_window,
                output_reserve=self.d.settings.max_tokens,
                safety=max(
                    self.d.settings.context_safety_tokens, self.d.settings.context_window // 64
                ),
            )
            try:
                prepared = ContextBuilder(budget).build(
                    phase=label,
                    system=system,
                    messages=messages if input_segments is None else None,
                    segments={**input_segments, "repair": messages}
                    if input_segments is not None
                    else None,
                    schema=schema,
                    count=self._counter(system, model, schema=schema, schema_name=schema_name),
                )
                fitted, plan = prepared.messages, prepared.budget
            except (ContextBudgetError, ConfigError) as exc:
                self._emit_budget_rejection(
                    label, model, budget, system, exc, response_schema=schema
                )
                raise
            self.d.bus.emit(
                EventType.CONTEXT_BUDGET,
                phase=label,
                manifest={**prepared.manifest, "protocol": "responses"},
                **plan.as_dict(),
            )
            ledger = self.d.ctx.scratch.get("usage_ledger")
            if control_state is not None and ledger is not None:
                import time

                deadline = control_state.get("deadline_at")
                if (deadline and time.time() >= deadline) or (
                    self.d.settings.usd_budget and ledger.total.usd >= self.d.settings.usd_budget
                ):
                    raise ConfigError("control call budget exhausted")
                scope = f"{label}/{control_state['iterations']}"
                if ledger.starts.get(scope, 0) >= STRUCTURED_OUTPUT_ATTEMPTS:
                    raise StructuredOutputError(
                        schema_name, STRUCTURED_OUTPUT_ATTEMPTS, ["attempts exhausted"]
                    )
                attempt_id = ledger.begin(scope, STRUCTURED_OUTPUT_ATTEMPTS)
                request = (
                    control_state.get("upgrade_request") or control_state.get("step_request") or {}
                )
                self.d.bus.emit(
                    EventType.CONTROL_REVIEW,
                    phase=label,
                    attempt_id=attempt_id,
                    request_id=request.get("id"),
                    iteration=control_state["iterations"],
                )
            try:
                response = self.d.llm.complete_structured(
                    system=system,
                    messages=fitted,
                    schema_name=schema_name,
                    schema=schema,
                    model=model,
                )
            except ProviderContextOverflow:
                self.d.bus.emit(
                    EventType.CONTEXT_PROVIDER_OVERFLOW,
                    phase=label,
                    model=model or self.d.settings.model,
                )
                raise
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

    def _emit_budget_rejection(
        self,
        label: str,
        model: str | None,
        budget: ContextBudget,
        system: str,
        error: ContextBudgetError | ConfigError,
        *,
        tools: list[BaseTool] | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> None:
        fixed = budget.fixed_tokens(system, tools, response_schema)
        self.d.bus.emit(
            EventType.CONTEXT_BUDGET_REJECTED,
            phase=label,
            model=model or self.d.settings.model,
            reason_code=(
                error.reason_code
                if isinstance(error, ContextBudgetError)
                else "tokenizer_error"
                if isinstance(error, TokenizerError)
                else "fixed_share_limit"
            ),
            window=budget.window,
            output_reserve=budget.output_reserve,
            safety=budget.safety or 0,
            system_tokens=fixed,
            available=budget.window - budget.output_reserve - (budget.safety or 0) - fixed,
            required=error.required if isinstance(error, ContextBudgetError) else fixed,
        )

    def _emit_llm_call(
        self,
        label: str,
        model: str | None,
        response: LLMResponse,
        budget: dict[str, Any],
    ) -> None:
        if response.context_measure:
            actual = response.usage.input_tokens + response.usage.cache_read_tokens
            self.d.bus.emit(
                EventType.CONTEXT_USAGE,
                phase=label,
                model=model or self.d.settings.model,
                actual_input=actual,
                delta=actual - response.context_measure["counted_input"],
                **response.context_measure,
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
            context_tokens=budget["used"],
            context_dropped=budget["dropped"],
            context_budget=budget,
            duration_ms=response.duration_ms,
        )
        ledger = self.d.ctx.scratch.get("usage_ledger")
        if ledger is not None:
            ledger.record(
                label,
                response.usage,
                self.d.ctx.scratch.get("context_compaction_attempt")
                if label == "context_compaction"
                else None,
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
