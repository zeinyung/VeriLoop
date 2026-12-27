"""工具注册与分发。

一个工具由 Python 函数和描述其参数的 Pydantic 模型组成。该模型是唯一事实来源：
既生成发送给模型供应商的 JSON Schema，也校验模型返回的内容。因此，模型虚构的参数
会变成 Agent 能够读取并修正的普通错误消息，而不是异常堆栈。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from agent.errors import ToolError
from agent.llm.structured import PlanRequest, StepRequest
from agent.tool_failures import EXECUTION_TOOLS, make_failure, normalized_error_root
from agent.types import ToolCall, ToolResult

if TYPE_CHECKING:  # pragma: no cover - 仅用于静态类型检查
    from agent.config import Settings
    from agent.memory.openviking_backend import OpenVikingMemoryBackend
    from agent.observability.events import EventBus
    from agent.rag.retriever import Retriever
    from agent.tools.sandbox import Workspace
    from agent.workspace.watcher import WorkspaceChange

A = TypeVar("A", bound=BaseModel)


@dataclass
class ToolContext:
    """工具获准访问的全部资源。"""

    workspace: Workspace
    settings: Settings
    run_id: str = ""
    memory: OpenVikingMemoryBackend | None = None
    memory_project: str = ""
    retriever: Retriever | None = None
    events: EventBus | None = None
    scratch: dict[str, Any] = field(default_factory=dict)
    on_files_changed: Callable[[WorkspaceChange], None] | None = None
    before_file_write: Callable[[dict[str, Any]], None] | None = None
    before_command: Callable[[], None] | None = None


@dataclass
class Tool(Generic[A]):
    name: str
    description: str
    args_model: type[A]
    fn: Callable[[ToolContext, A], str]
    mutating: bool = False

    def schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        schema.setdefault("type", "object")
        return {
            "name": self.name,
            "description": self.description.strip(),
            "input_schema": schema,
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def register(
        self, args_model: type[A], *, name: str | None = None, mutating: bool = False
    ) -> Callable[[Callable[[ToolContext, A], str]], Callable[[ToolContext, A], str]]:
        def decorator(fn: Callable[[ToolContext, A], str]) -> Callable[[ToolContext, A], str]:
            tool_name = name or fn.__name__
            if tool_name in self._tools:
                raise ValueError(f"tool {tool_name!r} is already registered")
            doc = (fn.__doc__ or "").strip()
            if not doc:
                raise ValueError(f"tool {tool_name!r} needs a docstring - it is the prompt")
            self._tools[tool_name] = Tool(
                name=tool_name,
                description=doc,
                args_model=args_model,
                fn=fn,
                mutating=mutating,
            )
            return fn

        return decorator

    def get(self, name: str) -> Tool[Any]:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(f"unknown tool {name!r}") from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self, only: list[str] | None = None) -> list[dict[str, Any]]:
        names = only or self.names()
        return [self._tools[n].schema() for n in names if n in self._tools]

    def invoke(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        started = time.perf_counter()

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        try:
            tool = self.get(call.name)
        except ToolError as exc:
            return ToolResult(
                call_id=call.id,
                tool=call.name,
                ok=False,
                error=f"{exc}. Available tools: {', '.join(self.names())}",
                duration_ms=elapsed(),
                failure=make_failure(
                    "unknown_tool", "change_approach", "registry",
                    stable_fields={"tool": call.name}, execution_attempted=False,
                ),
            )

        try:
            args = tool.args_model(**call.arguments)
        except ValidationError as exc:
            issues = [
                {"location": list(error["loc"]), "type": error["type"]}
                for error in exc.errors()
            ]
            return ToolResult(
                call_id=call.id,
                tool=call.name,
                ok=False,
                error=f"invalid arguments for {call.name}: {_explain(exc)}",
                duration_ms=elapsed(),
                failure=make_failure(
                    "invalid_arguments", "change_arguments", "registry",
                    stable_fields={"tool": call.name, "issues": issues},
                    execution_attempted=False,
                ),
            )

        try:
            output = tool.fn(ctx, args)
        except ToolError as exc:
            code = (
                exc.stable_fields.get("exit_code")
                if call.name in EXECUTION_TOOLS and isinstance(exc.stable_fields, dict)
                else None
            )
            return ToolResult(
                call_id=call.id,
                tool=call.name,
                ok=False,
                error=str(exc),
                metadata={"exit_code": code} if type(code) is int else {},
                duration_ms=elapsed(),
                failure=make_failure(
                    exc.error_type,
                    exc.recoverability,
                    exc.source,
                    stable_fields=exc.stable_fields
                    or {"tool": call.name, "message": normalized_error_root(str(exc))},
                    execution_attempted=exc.execution_attempted,
                    counts_toward_streak=exc.counts_toward_streak,
                ),
            )
        except Exception as exc:  # noqa: BLE001 - 工具绝不能导致整次运行崩溃
            return ToolResult(
                call_id=call.id,
                tool=call.name,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=elapsed(),
                failure=make_failure(
                    "internal", "change_approach", "registry",
                    stable_fields={"tool": call.name, "exception": type(exc).__name__},
                    execution_attempted=True,
                ),
            )

        metadata: dict[str, Any] = {"mutating": tool.mutating, "execution_attempted": True}
        if call.name in EXECUTION_TOOLS:
            # shell._execute only returns normally for a completed zero exit.
            metadata["exit_code"] = 0
        return ToolResult(
            call_id=call.id,
            tool=call.name,
            ok=True,
            content=str(output),
            duration_ms=elapsed(),
            metadata=metadata,
        )


def _explain(exc: ValidationError) -> str:
    bits = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        bits.append(f"{loc}: {err['msg']}")
    return "; ".join(bits)


registry = ToolRegistry()


# These are control messages. Only the graph may accept a request or change policy.
@registry.register(PlanRequest)
def request_plan(ctx: ToolContext, args: PlanRequest) -> str:
    """Ask for planning when coordinating dependent work prevents concrete rework.
    Copy evidence_ids from relevant result headers only: [evidence_id=E3] means ["E3"].
    Never invent IDs from names or paths. For explicit task dependencies use [].
    Explore first if uncertain. Call alone. Do not repeat without new evidence.
    """
    return "Planning request received for review. Strategy has not changed."


@registry.register(StepRequest)
def complete_step(ctx: ToolContext, args: StepRequest) -> str:
    """Request completion of the current step alone, citing successful tool results.
    Copy evidence_ids from relevant result headers only: [evidence_id=E3] means ["E3"].
    Use current results. Recheck changed files instead of citing outdated reads.
    Never invent IDs from tool names or paths.
    Call when the step goal is met. Never substitute this for submit_result.
    """
    return "Step request received for verification."
