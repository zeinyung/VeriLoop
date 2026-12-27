"""事件总线。

每次运行都有一条类型化事件流。追踪写入器、指标收集器以及为仪表盘提供数据的
WebSocket 都只是订阅者，因此循环本身既不知道也不关心谁在观察。

订阅者会被同步调用，其异常将被捕获并记录。仪表盘连接故障不能导致运行中断。
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from agent.observability.tracing import redact

log = logging.getLogger(__name__)


class EventType(str, Enum):
    CONTROL_REVIEW = "control.review"
    STRATEGY_SELECTED = "strategy.selected"
    STRATEGY_SWITCH_REQUESTED = "strategy.switch_requested"
    STRATEGY_SWITCHED = "strategy.switched"
    RUN_STARTED = "run.started"
    RUN_RESUMED = "run.resumed"
    RUN_FINISHED = "run.finished"
    PLAN_CREATED = "plan.created"
    PLAN_REVISED = "plan.revised"
    REPLAN_SUPPRESSED = "replan.suppressed"
    PROGRESS_EVALUATED = "progress.evaluated"
    RECOVERY_DECIDED = "recovery.decided"
    RECOVERY_WINDOW = "recovery.window"
    STEP_STARTED = "step.started"
    STEP_FINISHED = "step.finished"
    THOUGHT = "agent.thought"
    TOOL_CALLED = "tool.called"
    TOOL_RESULT = "tool.result"
    OBSERVATION = "agent.observation"
    VERIFICATION_RECORDED = "verification.recorded"
    COMPLETION_DECIDED = "completion.decided"
    RISK_DECISION = "risk.decision"
    APPROVAL_REQUESTED = "approval.requested"
    APPROVAL_RESOLVED = "approval.resolved"
    SANDBOX_EXEC = "sandbox.exec"
    CONTEXT_BUDGET = "context.budget"
    CONTEXT_BUDGET_REJECTED = "context.budget_rejected"
    CONTEXT_SOURCE_INVALIDATED = "context.source_invalidated"
    CONTEXT_SOURCE_READ = "context.source_read"
    CONTEXT_COMPACTION = "context.compaction"
    CONTEXT_USAGE = "context.usage"
    CONTEXT_PROVIDER_OVERFLOW = "context.provider_overflow"
    MEMORY_EXTRACTION_STARTED = "memory.extraction_started"
    MEMORY_EXTRACTION_INVALID = "memory.extraction_invalid"
    MEMORY_EXTRACTION_EXHAUSTED = "memory.extraction_exhausted"
    MEMORY_CANDIDATE = "memory.candidate"
    MEMORY_GATE_DECIDED = "memory.gate_decided"
    MEMORY_REVIEW_REQUIRED = "memory.review_required"
    MEMORY_ACTIVATED = "memory.activated"
    MEMORY_REJECTED = "memory.rejected"
    MEMORY_SUPERSEDED = "memory.superseded"
    MEMORY_FORGOTTEN = "memory.forgotten"
    MEMORY_CAPTURE_RECORDED = "memory.capture_recorded"
    MEMORY_RECALL_REVIEW = "memory.recall_review"
    RETRIEVAL = "memory.retrieval"
    MEMORY_WRITE = "memory.write"
    LLM_CALL = "llm.call"
    STRUCTURED_OUTPUT_INVALID = "structured_output.invalid"
    STRUCTURED_OUTPUT_EXHAUSTED = "structured_output.exhausted"
    BUDGET = "run.budget"
    WARNING = "run.warning"


class Event(BaseModel):
    type: EventType
    run_id: str
    ts: float = Field(default_factory=time.time)
    seq: int = 0
    data: dict[str, Any] = Field(default_factory=dict)

    def line(self) -> str:
        return self.model_copy(update={"data": redact(self.data)}).model_dump_json()


Subscriber = Callable[[Event], None]


class EventBus:
    def __init__(self, run_id: str = "") -> None:
        self.run_id = run_id
        self._subscribers: list[Subscriber] = []
        self._history: list[Event] = []
        self._seq = 0
        self._lock = threading.Lock()

    def subscribe(self, fn: Subscriber, *, replay: bool = False) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(fn)
            backlog = list(self._history) if replay else []
        for event in backlog:
            _safe_call(fn, event)

        def unsubscribe() -> None:
            with self._lock:
                if fn in self._subscribers:
                    self._subscribers.remove(fn)

        return unsubscribe

    def emit(self, type: EventType, **data: Any) -> Event:
        data = redact(data)
        with self._lock:
            self._seq += 1
            event = Event(type=type, run_id=self.run_id, seq=self._seq, data=data)
            self._history.append(event)
            listeners = list(self._subscribers)
        for fn in listeners:
            _safe_call(fn, event)
        return event

    def history(self, since_seq: int = 0) -> list[Event]:
        with self._lock:
            return [e for e in self._history if e.seq > since_seq]

    def __len__(self) -> int:
        return len(self._history)

    def __bool__(self) -> bool:
        # 如果没有此方法，空总线会被视为假值，`bus or EventBus()` 将悄悄丢弃调用方
        # 传入的总线。这个问题曾经耗费了一个下午。
        return True


def _safe_call(fn: Subscriber, event: Event) -> None:
    try:
        fn(event)
    except Exception:  # noqa: BLE001 - 订阅者绝不能中断运行
        log.exception("event subscriber failed on %s", event.type)
