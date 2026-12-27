"""进程内运行管理器。

运行任务在一个小型线程池中执行。状态图是同步的，绝大多数实际时间都在等待模型供应商
或子进程，因此线程很适合这里，也能避免在 Agent 代码中引入原本不需要的异步连接层。

每次运行结束后仍会保留其事件总线，因此较晚连接的仪表盘仍能重放完整过程。
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from agent.checks import DeliveryKind
from agent.graph.strategy import Strategy
from agent.loop import Agent
from agent.observability.events import EventBus, EventType
from agent.types import RunResult, RunStatus, new_id

log = logging.getLogger(__name__)

MAX_KEPT_RUNS = 100


@dataclass
class RunRecord:
    id: str
    task: str
    bus: EventBus
    requested_strategy: Strategy = "legacy"
    status: RunStatus = RunStatus.QUEUED
    created_at: float = field(default_factory=time.time)
    workspace: str | None = None
    project: str | None = None
    result: RunResult | None = None
    error: str | None = None
    future: Future[RunResult] | None = None

    def summary(self) -> dict[str, Any]:
        selected = next(
            (
                e.data
                for e in reversed(self.bus.history())
                if e.type in (EventType.STRATEGY_SELECTED, EventType.STRATEGY_SWITCHED)
            ),
            {},
        )
        return {
            "requested_strategy": self.requested_strategy,
            "active_strategy": self.result.active_strategy
            if self.result
            else selected.get("active_strategy"),
            "strategy_reason": self.result.strategy_reason
            if self.result
            else selected.get("reason"),
            "strategy_switch_count": self.result.strategy_switch_count
            if self.result
            else selected.get("strategy_switch_count", 0),
            "id": self.id,
            "task": self.task,
            "status": self.status.value,
            "created_at": self.created_at,
            "workspace": self.workspace,
            "iterations": self.result.iterations if self.result else 0,
            "duration_s": self.result.duration_s if self.result else None,
            "usd": self.result.usage.usd if self.result else 0.0,
            "summary": self.result.summary if self.result else "",
            "error": self.error,
        }

    def detail(self) -> dict[str, Any]:
        data = self.summary()
        data["events"] = [e.model_dump(mode="json") for e in self.bus.history()]
        if self.result:
            data["plan"] = self.result.plan.model_dump(mode="json") if self.result.plan else None
            data["artifacts"] = self.result.artifacts
            data["usage"] = self.result.usage.model_dump()
        return data


class RunManager:
    def __init__(self, agent_factory: Callable[[], Agent], max_workers: int = 4) -> None:
        self._agent_factory = agent_factory
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="aca-run")
        self._runs: OrderedDict[str, RunRecord] = OrderedDict()
        self._lock = threading.Lock()

    def start(
        self,
        task: str,
        workspace: str | None = None,
        project: str | None = None,
        *,
        delivery_kind: DeliveryKind = "execute",
        strategy: Strategy = "legacy",
    ) -> RunRecord:
        run_id = new_id("run")
        record = RunRecord(
            id=run_id,
            task=task,
            bus=EventBus(run_id),
            workspace=workspace,
            project=project,
            requested_strategy=strategy,
        )
        with self._lock:
            self._runs[run_id] = record
            while len(self._runs) > MAX_KEPT_RUNS:
                self._runs.popitem(last=False)
        record.future = self._pool.submit(self._execute, record, delivery_kind)
        return record

    def _execute(self, record: RunRecord, delivery_kind: DeliveryKind) -> RunResult:
        record.status = RunStatus.PLANNING
        try:
            agent = self._agent_factory()
            result = agent.run(
                record.task,
                run_id=record.id,
                workspace=record.workspace,
                project=record.project,
                bus=record.bus,
                delivery_kind=delivery_kind,
                strategy=record.requested_strategy,
            )
            record.result = result
            record.status = result.status
            return result
        except Exception as exc:  # noqa: BLE001 - 向客户端公开错误，同时继续提供服务
            log.exception("run %s failed in the manager", record.id)
            record.status = RunStatus.ABORTED
            record.error = f"{type(exc).__name__}: {exc}"
            raise

    def get(self, run_id: str) -> RunRecord | None:
        with self._lock:
            return self._runs.get(run_id)

    def list(self, limit: int = 50) -> list[RunRecord]:
        with self._lock:
            return list(self._runs.values())[-limit:][::-1]

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
