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

from agent.checks import DeliveryKind, TaskContract
from agent.config import Settings, get_settings
from agent.context.ownership import run_lock
from agent.context.storage import cleanup_marker
from agent.context.usage import UsageLedger
from agent.errors import ContextBudgetError, StructuredOutputError
from agent.graph.builder import build_graph
from agent.graph.check_runner import build_required_checks, capture_protected_tests
from agent.graph.nodes import Deps
from agent.graph.replan_policy import validate_scope_version
from agent.graph.state import AgentState, initial_state
from agent.graph.strategy import STRATEGIES, Strategy, strategy_contract, validate_strategy
from agent.graph.verification_types import CheckSpec
from agent.llm.base import LLMClient, build_client
from agent.memory.openviking_backend import OpenVikingMemoryBackend
from agent.memory.scope import memory_project
from agent.observability.events import EventBus, EventType
from agent.observability.metrics import RunMetrics
from agent.observability.metrics import registry as metrics_registry
from agent.observability.tracing import TraceWriter
from agent.rag.retriever import Retriever
from agent.runtime_state import read_snapshots, trusted_snapshot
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
        memory: OpenVikingMemoryBackend | None = None,
        retriever: Retriever | None = None,
        registry: ToolRegistry | None = None,
        tools: list[str] | None = None,
        trace: bool = True,
        allowed_roots: list[Path] | None = None,
        _evaluation_gate_override: bool | None = None,
        _evaluation_variant: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or build_client(self.settings)
        self.memory = memory
        self.retriever = retriever
        self.registry = registry or tool_registry
        self.tools = tools
        self.trace = trace
        self.allowed_roots = allowed_roots
        self._evaluation_gate_override = _evaluation_gate_override
        self._evaluation_variant = _evaluation_variant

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
        strategy: Strategy | None = None,
        delivery_kind: DeliveryKind | None = None,
    ) -> RunResult:
        run_id = run_id or new_id("run")
        workspace_path = workspace or (self.settings.workspace_root / run_id)
        self.settings.assert_trusted_paths_outside_workspace(workspace_path)
        if strategy is not None and strategy not in STRATEGIES:
            raise ValueError("invalid strategy")
        # Acquire before creating watcher/events/checkpoint, including on resume.
        with run_lock(self.settings.trace_dir, run_id):
            if cleanup_marker(self.settings.trace_dir, run_id).exists():
                raise ValueError("run is marked for cleanup; use a new run_id")
            if resume is not None and "approval_id" in resume:
                current = read_snapshots(self.settings.trace_dir, run_id).get(run_id)
                if (
                    current is None
                    or not current.approval_id(run_id)
                    or current.approval_id(run_id) != resume["approval_id"]
                ):
                    raise ValueError("pending approval changed")
                trusted_snapshot(current.values, run_id, str(Path(workspace_path).resolve()))
                if current.values.get("task") != task:
                    raise ValueError("approval task changed")
            return self._run_owned(
                task,
                run_id=run_id,
                workspace=workspace,
                project=project,
                bus=bus,
                task_checks=task_checks,
                delivery_kind=delivery_kind,
                strategy=strategy,
                resume=resume,
            )

    def _run_owned(
        self,
        task: str,
        *,
        run_id: str | None = None,
        workspace: str | Path | None = None,
        project: str | None = None,
        bus: EventBus | None = None,
        task_checks: list[CheckSpec] | None = None,
        resume: dict[str, Any] | None = None,
        strategy: Strategy | None = None,
        delivery_kind: DeliveryKind | None = None,
    ) -> RunResult:
        run_id = run_id or new_id("run")
        started = time.time()

        workspace_path = workspace or (self.settings.workspace_root / run_id)
        self.settings.assert_trusted_paths_outside_workspace(workspace_path)
        ws = Workspace(
            workspace_path,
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
        detach_metrics = metrics.attach(bus)
        writer = TraceWriter(run_id, self.settings.trace_dir) if self.trace else None
        detach_writer = writer.attach(bus) if writer else None

        def on_files_changed(change: WorkspaceChange) -> None:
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
            scratch={"workspace_watcher": watcher, "memory_source_task": task},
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
        starting_usage = Usage()
        final: dict[str, Any] = {}
        requested = strategy or "legacy"
        invoking = False
        try:
            if self.settings.sandbox == "docker":
                # 授权断言已在上面执行；这里在任务开始前启动容器并挂载遮蔽剩余敏感文件。
                from agent.sandbox.docker import DockerBackend

                backend = DockerBackend(image=self.settings.sandbox_image)
                backend.start(ws.root)
                ctx.scratch["sandbox_backend"] = backend
            self.settings.trace_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = self.settings.trace_dir / "checkpoints.sqlite"
            if checkpoint_path.resolve() != checkpoint_path:
                raise ValueError("checkpoint database must not be linked")
            checkpoint_conn = sqlite3.connect(
                checkpoint_path,
                check_same_thread=False,
            )
            checkpointer = SqliteSaver(checkpoint_conn)
            checkpoint_usage = Usage()
            receipt_count = 0
            trusted_run: dict[str, Any]
            if resume is None:
                if checkpointer.get_tuple({"configurable": {"thread_id": run_id}}) is not None:
                    raise ValueError("run_id already has a checkpoint; resume the existing run")
                required_checks = build_required_checks(ws.root, task_checks)
                contract = TaskContract(
                    delivery_kind="execute" if delivery_kind is None else delivery_kind
                )
                trusted_run = {
                    "version": 3,
                    "progress_version": 3,
                    "acceptance_version": int(
                        self._evaluation_gate_override is None
                        and contract.delivery_kind == "execute"
                    ),
                    "fixed_evaluation": self._evaluation_gate_override is True
                    and any(
                        c.required and c.check_id == "required_unit_tests" for c in required_checks
                    ),
                    "requested_strategy": requested,
                    **strategy_contract(requested, self._evaluation_variant),
                    "contract": contract.model_dump(mode="json"),
                    "run_id": run_id,
                    "workspace": str(ws.root),
                    "checks": [check.model_dump(mode="json") for check in required_checks],
                    "protected_tests": capture_protected_tests(ws.root, required_checks),
                }
            else:
                saved = checkpointer.get_tuple({"configurable": {"thread_id": run_id}})
                saved_values = (
                    saved.checkpoint.get("channel_values", {}) if saved is not None else {}
                )
                snapshot = trusted_snapshot(saved_values, run_id, str(ws.root))
                validate_strategy(snapshot, saved_values)
                if self._evaluation_variant and snapshot.get("variant") != self._evaluation_variant:
                    raise ValueError("cannot change experiment variant on resume")
                requested = snapshot["requested_strategy"] if snapshot["version"] == 3 else "legacy"
                final = saved_values
                if (
                    strategy is not None
                    or {"strategy", "requested_strategy", "active_strategy"} & resume.keys()
                ):
                    raise ValueError("strategy cannot be replaced on resume")
                validate_scope_version(saved_values.get("recovery_scope_version", 1))
                if saved_values.get("task") != task or delivery_kind is not None:
                    raise ValueError("task and delivery contract cannot be replaced on resume")
                # V1 had no trusted read-only grant. Never infer one from a saved plan.
                contract = (
                    TaskContract(delivery_kind="execute")
                    if snapshot["version"] == 1
                    else TaskContract.model_validate(snapshot.get("contract"))
                )
                trusted_run = snapshot
                checkpoint_usage = Usage.model_validate(saved_values.get("usage", Usage()))
                starting_usage = checkpoint_usage
                receipt_count = saved_values.get("usage_receipt_count", 0)
                ctx.scratch["context_sources"] = saved_values.get("context_sources", {})
                from agent.context.compaction import validate_context_state

                validate_context_state(saved_values.get("context_state", {}))
                changed = watcher.restore_checkpoint(
                    saved_values.get("workspace_version", 0),
                    saved_values.get("workspace_digest", ""),
                )
                log.info(
                    "run %s restored workspace watcher at version %s; changed=%s",
                    run_id,
                    watcher.workspace_version,
                    changed,
                )
                if task_checks is not None:
                    raise ValueError("task checks cannot be replaced while resuming a run")
                required_checks = [
                    CheckSpec.model_validate(value) for value in trusted_run["checks"]
                ]
            usage_ledger = UsageLedger(self.settings.trace_dir, run_id, checkpoint_usage)
            starting_usage = usage_ledger.reconcile(checkpoint_usage, receipt_count)
            ctx.scratch["usage_ledger"] = usage_ledger
            if requested != "legacy" and (
                self._evaluation_gate_override is False or not self.settings.event_replanning
            ):
                raise ValueError("strategy requires evidence gate and event replanning")
            graph = build_graph(
                deps,
                required_checks=required_checks,
                evidence_gate=(
                    True
                    if self._evaluation_gate_override is None
                    else self._evaluation_gate_override
                ),
                checkpointer=checkpointer,
                protected_snapshot=trusted_run["protected_tests"],
                contract=contract,
            )
            if resume is not None:
                reconciled = usage_ledger.reconcile(checkpoint_usage, receipt_count)
                if reconciled != checkpoint_usage:
                    graph.update_state(
                        {"configurable": {"thread_id": run_id}},
                        {"usage": reconciled, "usage_receipt_count": len(usage_ledger.receipts)},
                    )
            if resume is None:
                initial = initial_state(run_id, task, trusted_run=trusted_run)
                final = dict(initial)
                bus.emit(
                    EventType.STRATEGY_SELECTED,
                    requested_strategy=requested,
                    active_strategy=initial["active_strategy"],
                    reason=initial["strategy_reason"],
                    strategy_version=trusted_run["strategy_version"],
                    variant=trusted_run["variant"],
                )
            invoking = True
            final = graph.invoke(
                initial if resume is None else Command(resume=resume),
                config={
                    "recursion_limit": self.settings.max_iterations * 9 + 30,
                    "configurable": {"thread_id": run_id},
                },
                durability="sync",
            )
            invoking = False
            if "__interrupt__" in final:
                pending = final["__interrupt__"]
                payload = getattr(pending[0], "value", {}) if pending else {}
                kind = payload.get("kind") if isinstance(payload, dict) else None
                summary = {
                    "checklist_confirmation": "Awaiting acceptance checklist confirmation",
                    "check_execution_approval": "Awaiting check execution approval",
                }.get(kind if isinstance(kind, str) else "", "Awaiting tool approval")
                result = RunResult(
                    run_id=run_id,
                    task=task,
                    status=RunStatus.ACTING,
                    summary=summary,
                    started_at=started,
                    usage=final.get("usage", Usage()),
                    iterations=final.get("iterations", 0),
                )
            else:
                result = self._to_result(run_id, task, final, started)
        except Exception as exc:  # noqa: BLE001 - 单次运行失败不能拖垮服务器
            if invoking and requested == "auto":
                # A later node may fail after the switch was durably checkpointed.
                try:
                    latest = checkpointer.get({"configurable": {"thread_id": run_id}})
                    if latest is not None:
                        values = latest["channel_values"]
                        validate_strategy(trusted_run, values)
                        final = values
                except (sqlite3.Error, ValueError, TypeError, KeyError) as restore_error:
                    log.warning("run %s cannot recover strategy: %s", run_id, restore_error)
            if isinstance(exc, StructuredOutputError):
                log.warning("run %s stopped on invalid structured output: %s", run_id, exc)
                summary = (
                    f"The model returned invalid {exc.schema_name} output after "
                    f"{exc.attempts} attempts."
                )
            elif isinstance(exc, ContextBudgetError):
                log.warning("run %s stopped on context budget: %s", run_id, exc)
                summary = f"Context budget exceeded: {exc}"
            else:
                log.exception("run %s crashed", run_id)
                summary = f"The run crashed: {exc}"
            bus.emit(EventType.WARNING, message=summary)
            result = RunResult(
                run_id=run_id,
                task=task,
                status=RunStatus.ABORTED,
                iterations=final.get("iterations", 0),
                summary=summary,
                usage=starting_usage
                + Usage(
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
            if backend is not None:
                backend.stop()
            if checkpoint_conn is not None:
                checkpoint_conn.close()
            detach_metrics()
            if writer and detach_writer:
                detach_writer()
                writer.close()

        assert result is not None
        result.requested_strategy = requested
        result.active_strategy = final.get(
            "active_strategy", None if requested == "auto" else requested
        )
        result.strategy_reason = final.get(
            "strategy_reason", "not_started" if requested == "auto" else "manual"
        )
        result.strategy_switch_count = final.get("strategy_switch_count", 0)
        metrics_registry.record({**metrics.snapshot(), "status": result.status.value, "task": task})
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
            checklist=state.get("checklist_results", []),
        )
