"""把运行事件转成受治理的 pending 长期记忆候选。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.llm.base import LLMClient
from agent.memory.extractor import MemoryExtractionResult, MemoryExtractor
from agent.memory.governance import GovernedMemoryWrite, MemoryGovernance
from agent.memory.models import MEMORY_CANDIDATE_SCHEMA_VERSION, MemoryCandidate
from agent.memory.prefilter import MemoryEvent, MemoryEventPrefilter, PrefilteredMemoryBatch
from agent.memory.store import source_digest
from agent.memory.subject import SubjectResolver
from agent.memory.write_gate import MemoryWriteRequest
from agent.observability.events import Event, EventBus, EventType
from agent.tools.registry import ToolContext
from agent.types import Usage


@dataclass(frozen=True, slots=True)
class MemoryRuntimeResult:
    """一次增量事件消费的 checkpoint 结果。"""

    processed_event_ids: tuple[str, ...]
    batch_id: str | None
    writes: tuple[GovernedMemoryWrite, ...]
    usage: Usage
    exhausted: bool = False


class MemoryRuntime:
    """复用 Prefilter、Extractor、Resolver 和 Write Gate 的最小运行时装配。"""

    def __init__(
        self,
        llm: LLMClient,
        governance: MemoryGovernance,
        ctx: ToolContext,
        bus: EventBus,
    ) -> None:
        self.governance = governance
        self.ctx = ctx
        self.bus = bus
        self.prefilter = MemoryEventPrefilter()
        self.extractor = MemoryExtractor(llm, bus=bus)
        self.resolver = SubjectResolver()

    def process(self, processed_event_ids: list[str]) -> MemoryRuntimeResult:
        """只消费 checkpoint 尚未记录的稳定事件 ID；重放仍由后端幂等兜底。"""
        processed = set(processed_event_ids)
        available = _memory_events(
            self.bus.history(),
            run_id=self.ctx.run_id,
            project=self.ctx.memory_project,
        )
        new_events = [event for event in available if event.event_id not in processed]
        if not new_events:
            return MemoryRuntimeResult(tuple(processed_event_ids), None, (), Usage())

        consumed = tuple(dict.fromkeys([*processed_event_ids, *(e.event_id for e in new_events)]))
        batch = self.prefilter.prepare(
            new_events,
            extractor_schema_version=MEMORY_CANDIDATE_SCHEMA_VERSION,
        )
        extraction = self.extractor.extract(batch)
        writes = self._write_candidates(batch, extraction)
        return MemoryRuntimeResult(
            processed_event_ids=consumed,
            batch_id=batch.idempotency_key,
            writes=tuple(writes),
            usage=extraction.usage,
            exhausted=extraction.exhausted,
        )

    def _write_candidates(
        self,
        batch: PrefilteredMemoryBatch,
        extraction: MemoryExtractionResult,
    ) -> list[GovernedMemoryWrite]:
        if batch.idempotency_key is None or batch.run_id is None or batch.project is None:
            return []
        known_event_ids = [event.event_id for event in batch.events]
        current = self.governance.current_records(batch.project)
        subjects: dict[str, list[str]] = {}
        for record in current:
            subject = record.metadata.get("canonical_subject") or record.metadata.get("subject")
            if isinstance(subject, str):
                subjects.setdefault(record.kind, []).append(subject)

        writes: list[GovernedMemoryWrite] = []
        for index, candidate in enumerate(extraction.output.candidates):
            resolution = self.resolver.resolve(
                candidate,
                existing_subjects=subjects.get(candidate.kind, ()),
            )
            scope, current_digest = self._candidate_scope(candidate, batch)
            request = MemoryWriteRequest.from_candidate(
                candidate,
                batch_id=batch.idempotency_key,
                candidate_index=index,
                project=batch.project,
                run_id=batch.run_id,
                source="tool",
                scope=scope,
                resolution=resolution,
                known_evidence_event_ids=known_event_ids,
                current_source_digest=current_digest,
            )
            write = self.governance.write_request(request)
            writes.append(write)
            self.bus.emit(
                EventType.MEMORY_GATE_DECIDED,
                batch_id=batch.idempotency_key,
                candidate_id=request.candidate_id,
                kind=candidate.kind,
                project=batch.project,
                decision=write.gate.decision,
                rule=write.gate.rule,
                reasons=list(write.gate.reasons),
                memory_id=write.memory_id,
            )
            if write.gate.decision == "review":
                self.bus.emit(
                    EventType.MEMORY_REVIEW_REQUIRED,
                    batch_id=batch.idempotency_key,
                    candidate_id=request.candidate_id,
                    kind=candidate.kind,
                    project=batch.project,
                    summary=candidate.statement[:240],
                    evidence_event_ids=list(candidate.evidence_event_ids),
                    reasons=list(write.gate.reasons),
                )
            if resolution.canonical_subject is not None:
                subjects.setdefault(candidate.kind, []).append(
                    resolution.canonical_subject
                )
        return writes

    def _candidate_scope(
        self,
        candidate: MemoryCandidate,
        batch: PrefilteredMemoryBatch,
    ) -> tuple[dict[str, str], str | None]:
        scope = {"project": self.ctx.memory_project}
        if candidate.source_path is None:
            return scope, None
        matching = [
            event
            for event in batch.events
            if event.source_path == candidate.source_path and event.source_digest is not None
        ]
        if len(matching) != 1:
            return scope, None
        scope.update(
            source_path=candidate.source_path,
            source_digest=str(matching[0].source_digest),
        )
        path = self.ctx.workspace.resolve(candidate.source_path)
        current = source_digest(path) if path.is_file() else None
        return scope, current


def _memory_events(
    events: list[Event],
    *,
    run_id: str,
    project: str,
) -> list[MemoryEvent]:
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
