"""把运行事件转成 inbox 候选的运行时装配。

关键语义（设计稿 M3/M5 要求，本模块负责保证）：

1. **合法空候选与失败是两种结果**。模型两次都给出非法输出、或给出的候选全部证据不可
   回指，都算 `failed`，而不是"没有候选"。
2. **失败范围不推进处理水位**。只有候选全部落库（或确实没有候选）时，
   `processed_event_ids` 才前进；否则调用方拿回原水位，下一次运行可以重试同一批事件。
3. **自动通道不写 OpenViking**。候选只进 inbox，确认后才由 Store 写入。
4. 提取失败不影响主任务：调用方（完成门）只记录事件，不改变任务结果。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from agent.llm.base import LLMClient
from agent.memory.capture import CapturePipeline, CaptureStatus
from agent.memory.inbox import MemoryInbox
from agent.memory.prefilter import MemoryEvent
from agent.memory.trace import MemoryTrace
from agent.observability.events import Event, EventBus, EventType
from agent.tools.registry import ToolContext
from agent.types import Usage


@dataclass(frozen=True, slots=True)
class MemoryRuntimeResult:
    """一次增量事件消费的结果。

    `processed_event_ids` 是**下一次应视为已处理**的水位；失败时与输入相同。
    """

    processed_event_ids: tuple[str, ...]
    status: CaptureStatus
    candidates: int = 0
    usage: Usage = field(default_factory=Usage)
    job_id: str | None = None
    detail: str = ""

    @property
    def advanced(self) -> bool:
        return self.status in {"ok", "empty"}

    @property
    def failed(self) -> bool:
        return self.status in {"failed", "blocked"}


class MemoryRuntime:
    """复用 Prefilter、FactExtractor 与 inbox 的自动提取装配。"""

    def __init__(
        self,
        llm: LLMClient,
        ctx: ToolContext,
        bus: EventBus,
        *,
        inbox: MemoryInbox,
        trace: MemoryTrace | None = None,
        max_events: int = 20,
        model: str | None = None,
    ) -> None:
        self.ctx = ctx
        self.bus = bus
        self.inbox = inbox
        self.trace = trace
        self.pipeline = CapturePipeline(
            llm, ctx, bus, inbox, trace=trace, max_events=max_events, model=model
        )

    def process(self, processed_event_ids: list[str] | tuple[str, ...]) -> MemoryRuntimeResult:
        before = tuple(processed_event_ids)
        capture = self.pipeline.capture(before)
        if capture.status == "skipped":
            # 没有新事件：水位保持原样，不能因为"这次没处理"就清空。
            return MemoryRuntimeResult(
                processed_event_ids=before,
                status=capture.status,
                usage=capture.usage,
                detail=capture.detail,
            )
        if capture.failed:
            if self.trace is not None:
                self.trace.emit(
                    "capture.watermark_held",
                    status=capture.status,
                    job_id=capture.job_id,
                    reason_code=(capture.issues[0] if capture.issues else None),
                    error_code=capture.detail[:120] if capture.detail else None,
                )
            return MemoryRuntimeResult(
                processed_event_ids=before,
                status=capture.status,
                usage=capture.usage,
                job_id=capture.job_id,
                detail=capture.detail,
            )
        return MemoryRuntimeResult(
            processed_event_ids=capture.consumed_event_ids,
            status=capture.status,
            candidates=capture.candidates,
            usage=capture.usage,
            job_id=capture.job_id,
            detail=capture.detail,
        )


# --- 事件映射（预筛输入）--------------------------------------------------
def memory_events(events: list[Event], *, run_id: str, project: str) -> list[MemoryEvent]:
    """把总线历史映射成提取输入事件；同一 event_id 只保留第一条。"""
    mapped: dict[str, MemoryEvent] = {}
    for event in events:
        candidate = _memory_event(event, run_id=run_id, project=project)
        if candidate is not None:
            mapped.setdefault(candidate.event_id, candidate)
    return list(mapped.values())


def _memory_event(event: Event, *, run_id: str, project: str) -> MemoryEvent | None:
    data = dict(event.data)
    event_id: str
    event_type: str
    payload: dict[str, Any]
    verification_id: str | None = None

    if event.type is EventType.TOOL_RESULT:
        call_id = str(data.get("call_id") or data.get("tool_call_id") or "")
        if not call_id:
            return None
        if data.get("tool") in {"recall", "remember"}:
            return None  # 避免把记忆工具自己的输出再次提取为记忆。
        ok = data.get("ok") is True
        event_id = f"tool:{call_id}"
        event_type = "tool.completed" if ok else "tool.failed"
        payload = {
            "tool": data.get("tool"),
            "status": "completed" if ok else "failed",
            "exit_code": data.get("exit_code"),
            "evidence_id": data.get("evidence_id"),
            "result" if ok else "error": data.get("preview", ""),
        }
    elif event.type is EventType.VERIFICATION_RECORDED:
        verification_id = str(data.get("evidence_id") or "")
        if not verification_id:
            return None
        event_id = f"verification:{verification_id}"
        event_type = "verification.recorded"
        payload = data
    elif event.type is EventType.COMPLETION_DECIDED:
        phase = str(data.get("phase") or "unknown")
        version = str(data.get("workspace_version") or "0")
        digest = str(data.get("workspace_digest") or "")
        event_id = f"completion:{phase}:{version}:{digest}"
        event_type = "completion.decided"
        payload = data
    else:
        return None

    source_path = data.get("source_path")
    source_checksum = data.get("source_digest")
    if not (
        isinstance(source_checksum, str)
        and len(source_checksum) == 64
        and all(character in "0123456789abcdef" for character in source_checksum)
    ):
        source_checksum = None
    return MemoryEvent(
        event_id=event_id,
        run_id=run_id,
        project=project,
        timestamp=event.ts,
        event_type=event_type,
        payload=payload,
        verification_id=verification_id,
        source_path=source_path if isinstance(source_path, str) else None,
        source_digest=source_checksum,
    )


__all__ = ["MemoryRuntime", "MemoryRuntimeResult", "memory_events"]
_ = Literal
