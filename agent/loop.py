"""统一门面。

`Agent.run(task)` 是 CLI、HTTP API 和评测框架共用的唯一入口。它为一次运行构建
工作区、事件总线、追踪文件和指标收集器，执行状态图，并返回 `RunResult`。

所有依赖都可以通过可选的构造参数注入，因此整个系统易于测试：传入脚本化客户端和
内存存储后，无需网络和数据库，完整循环也能在毫秒级运行。
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, cast

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent.config import Settings, get_settings
from agent.errors import StructuredOutputError
from agent.graph.builder import build_graph
from agent.graph.nodes import Deps
from agent.graph.state import AgentState, initial_state
from agent.graph.verification import CheckSpec, build_required_checks
from agent.llm.base import LLMClient, build_client
from agent.memory.backend import MemoryBackend
from agent.memory.governance import MemoryGovernance, memory_project
from agent.observability.events import EventBus, EventType
from agent.observability.metrics import RunMetrics
from agent.observability.metrics import registry as metrics_registry
from agent.observability.tracing import TraceWriter
from agent.rag.retriever import Retriever
from agent.tools import registry as tool_registry
from agent.tools.registry import ToolContext, ToolRegistry
from agent.tools.sandbox import Workspace
from agent.types import RunResult, RunStatus, Usage, new_id
from agent.workspace.protected import ProtectedPaths
from agent.workspace.watcher import WorkspaceChange, WorkspaceWatcher

log = logging.getLogger(__name__)


class Agent:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        memory: MemoryBackend | None = None,
        retriever: Retriever | None = None,
        registry: ToolRegistry | None = None,
        tools: list[str] | None = None,
        trace: bool = True,
        allowed_roots: list[Path] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or build_client(self.settings)
        self.memory = memory
        self.retriever = retriever
        self.registry = registry or tool_registry
        self.tools = tools
        self.trace = trace
        self.allowed_roots = allowed_roots

    def run(
        self,
        task: str,
        *,
        run_id: str | None = None,
        workspace: str | Path | None = None,
        project: str | None = None,
        bus: EventBus | None = None,
        task_checks: list[CheckSpec] | None = None,
        resume: dict[str, Any] | None = None,
    ) -> RunResult:
        run_id = run_id or new_id("run")
        started = time.time()

        ws = Workspace(
            workspace or (self.settings.workspace_root / run_id),
            max_file_bytes=self.settings.max_file_bytes,
            allowed_roots=self.allowed_roots,
        )
        project_id = memory_project(
            workspace if workspace is not None else self.settings.workspace_root,
            explicit=project if project is not None else self.settings.memory_project,
        )
        ProtectedPaths(ws.root).assert_no_sensitive_files()
        watcher = WorkspaceWatcher(
            ws.root, record_path=self.settings.trace_dir / f"{run_id}.workspace.jsonl"
        )
        retriever = self.retriever.for_workspace(ws.root, watcher) if self.retriever else None
        if bus is None:
            bus = EventBus(run_id)
        bus.run_id = run_id

        metrics = RunMetrics(run_id)
        metrics.attach(bus)
        writer = TraceWriter(run_id, self.settings.trace_dir) if self.trace else None
        if writer:
            writer.attach(bus)

        memory_governance = (
            MemoryGovernance(self.memory) if isinstance(self.memory, MemoryBackend) else None
        )

        def on_files_changed(change: WorkspaceChange) -> None:
            if change.changed_paths and memory_governance is not None:
                memory_governance.invalidate_sources(
                    scope={"project": project_id}, changed_paths=change.changed_paths,
                )
            if retriever is not None:
                retriever.on_files_changed(change)

        if retriever is not None:
            retriever.change_callback = on_files_changed

        ctx = ToolContext(
            workspace=ws,
            settings=self.settings,
            run_id=run_id,
            memory=self.memory,
            memory_project=project_id,
            retriever=retriever,
            events=bus,
            scratch={"workspace_watcher": watcher},
            on_files_changed=on_files_changed,
        )
        deps = Deps(
            settings=self.settings,
            llm=self.llm,
            registry=self.registry,
            ctx=ctx,
            bus=bus,
            memory=self.memory,
            retriever=retriever,
            tool_names=self._enabled_tools(),
        )

        if resume is None:
            bus.emit(
                EventType.RUN_STARTED,
                task=task,
                workspace=str(ws.root),
                project=project_id,
                model=self.settings.model,
                tools=deps.tool_names,
            )
        log.info("run %s started in %s", run_id, ws.root)

        backend = None
        checkpoint_conn = None
        result: RunResult | None = None
        try:
            if self.settings.sandbox == "docker":
                # 授权断言已在上面执行；这里在任务开始前启动容器并挂载遮蔽剩余敏感文件。
                from agent.sandbox.docker import DockerBackend

                backend = DockerBackend(image=self.settings.sandbox_image)
                backend.start(ws.root)
                ctx.scratch["sandbox_backend"] = backend
            self.settings.trace_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_conn = sqlite3.connect(
                self.settings.trace_dir / "checkpoints.sqlite", check_same_thread=False,
            )
            graph = build_graph(
                deps, required_checks=build_required_checks(ws.root, task_checks),
                checkpointer=SqliteSaver(checkpoint_conn),
            )
            final = graph.invoke(
                initial_state(run_id, task) if resume is None else Command(resume=resume),
                config={
                    "recursion_limit": self.settings.max_iterations * 6 + 20,
                    "configurable": {"thread_id": run_id},
                },
            )
            if "__interrupt__" in final:
                result = RunResult(
                    run_id=run_id, task=task, status=RunStatus.ACTING,
                    summary="Awaiting tool approval", started_at=started,
                )
            else:
                result = self._to_result(run_id, task, final, started)
        except Exception as exc:  # noqa: BLE001 - 单次运行失败不能拖垮服务器
            if isinstance(exc, StructuredOutputError):
                log.warning("run %s stopped on invalid structured output: %s", run_id, exc)
                summary = (
                    f"The model returned invalid {exc.schema_name} output after "
                    f"{exc.attempts} attempts."
                )
            else:
                log.exception("run %s crashed", run_id)
                summary = f"The run crashed: {exc}"
            bus.emit(EventType.WARNING, message=summary)
            result = RunResult(
                run_id=run_id,
                task=task,
                status=RunStatus.ABORTED,
                summary=summary,
                usage=Usage(
                    input_tokens=metrics.input_tokens,
                    output_tokens=metrics.output_tokens,
                    cache_read_tokens=metrics.cache_read_tokens,
                    requests=metrics.llm_requests,
                    usd=metrics.usd,
                ),
                error=f"{type(exc).__name__}: {exc}",
                started_at=started,
                finished_at=time.time(),
            )
            bus.emit(EventType.RUN_FINISHED, status=result.status.value, summary=result.summary)
        finally:
            if (result is not None and result.status in {RunStatus.FAILED, RunStatus.ABORTED}
                    and memory_governance is not None):
                try:
                    rejected = memory_governance.reject_pending_for_run(
                        run_id=run_id, scope={"project": project_id},
                    )
                    for memory_id in rejected:
                        bus.emit(
                            EventType.MEMORY_REJECTED, memory_id=memory_id,
                            project=project_id, reasons=["run ended without acceptance"],
                        )
                except Exception as cleanup_exc:  # noqa: BLE001 - preserve the run result
                    log.exception("run %s could not settle pending memories", run_id)
                    detail = f"memory cleanup failed: {type(cleanup_exc).__name__}: {cleanup_exc}"
                    result.error = f"{result.error}; {detail}" if result.error else detail
                    bus.emit(EventType.WARNING, message=detail)
            if backend is not None:
                backend.stop()
            if checkpoint_conn is not None:
                checkpoint_conn.close()
            if writer:
                writer.close()

        assert result is not None
        metrics_registry.record({**metrics.snapshot(), "status": result.status.value,
                                 "task": task})
        return result

    # -- 辅助方法 -----------------------------------------------------------

    def _enabled_tools(self) -> list[str]:
        names = self.tools or self.registry.names()
        # 缺少后端服务的工具只会返回错误，因此直接不把它加入 Schema 更省成本。
        if self.memory is None:
            names = [n for n in names if n not in {"recall", "remember"}]
        if self.retriever is None:
            names = [n for n in names if n != "search_knowledge"]
        return names

    def _to_result(
        self, run_id: str, task: str, final: dict[str, Any], started: float
    ) -> RunResult:
        state = cast(AgentState, final)  # LangGraph 返回合并后的状态字典
        completion = state.get("completion")
        return RunResult(
            run_id=run_id,
            task=task,
            status=state.get("status", RunStatus.FAILED),
            completion_status=completion.status if completion is not None else "unverified",
            summary=state.get("summary", ""),
            iterations=state.get("iterations", 0),
            plan=state.get("plan"),
            usage=state.get("usage", Usage()),
            started_at=started,
            finished_at=time.time(),
            error=state.get("error"),
            artifacts=state.get("artifacts", []),
        )
