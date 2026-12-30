"""自动候选的捕获与确认（M3/M4/M5 的装配 + 确认入口）。

两段职责分开：

* `CapturePipeline.capture()`：运行结束后按事件快照批量提取，只把候选写进 inbox。
  失败范围**不推进**处理水位，重试耗尽转 `blocked`；主任务不受影响。
* `CandidateService.approve()/reject()`：人工确认入口。确认时重新核对 scope、job 与
  证据，再交 Reconciler 裁决，最后才由 Memory Store 写入 OpenViking。

批量确认策略：当前**没有**安全的自动批量确认规则，因此默认逐条确认（`approve` 一次
处理一个候选）。不替用户猜授权，也不把"低风险"当作免确认理由。
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agent.llm.base import LLMClient
from agent.memory.commit import MemoryCommitService
from agent.memory.extractor import (
    FACT_EXTRACTION_SCHEMA_NAME,
    FactExtractionResult,
    FactExtractor,
)
from agent.memory.facts import FACT_TYPES, SOURCE_KINDS, FactCandidate, FactType, SourceKind
from agent.memory.inbox import CandidateRecord, MemoryInbox
from agent.memory.openviking_backend import (
    FactProposal,
    FactScope,
    OpenVikingMemoryBackend,
)
from agent.memory.prefilter import MemoryEvent, MemoryEventPrefilter, PrefilteredMemoryBatch
from agent.memory.reconciler import Reconciler, Reconciliation
from agent.memory.trace import MemoryTrace
from agent.observability.events import Event, EventBus, EventType
from agent.tools.registry import ToolContext
from agent.types import Usage

log = logging.getLogger(__name__)

CaptureStatus = Literal["ok", "empty", "failed", "blocked", "done", "skipped"]


@dataclass(frozen=True, slots=True)
class CaptureResult:
    """一次捕获的结果；`failed`/`blocked` 绝不等于"没有候选"。"""

    status: CaptureStatus
    candidates: int
    usage: Usage
    job_id: str | None = None
    detail: str = ""
    issues: tuple[str, ...] = ()
    #: 只有全部窗口成功时才给出可推进的水位；失败时为空元组，表示保持原水位。
    consumed_event_ids: tuple[str, ...] = ()

    @property
    def failed(self) -> bool:
        return self.status in {"failed", "blocked"}


@dataclass(frozen=True, slots=True)
class ApprovalResult:
    """确认入口的结果：要么写入 OV 成功，要么明确停在待复核。"""

    status: Literal["done", "queued", "deferred", "rejected", "retryable", "noop", "not_found"]
    decision: str | None = None
    relation: str | None = None
    memory_id: str | None = None
    reason_code: str = ""
    detail: str = ""
    job_id: str | None = None
    replayed: bool = False


class CapturePipeline:
    """把运行事件转成 inbox 候选；不写 OpenViking active 文件。"""

    def __init__(
        self,
        llm: LLMClient,
        ctx: ToolContext,
        bus: EventBus,
        inbox: MemoryInbox,
        *,
        trace: MemoryTrace | None = None,
        max_events: int = 20,
        model: str | None = None,
    ) -> None:
        self.ctx = ctx
        self.bus = bus
        self.inbox = inbox
        self.trace = trace
        self.max_events = max(1, max_events)
        # 自动捕获的重试由 job 层负责（max_attempts），所以每次窗口只允许一次模型往返。
        self.extraction_attempts = 1
        self.prefilter = MemoryEventPrefilter()
        self.extractor = FactExtractor(llm, bus=bus, model=model)

    def capture(self, processed_event_ids: Sequence[str]) -> CaptureResult:
        processed = set(processed_event_ids)
        available = _memory_events(
            self.bus.history(),
            run_id=self.ctx.run_id,
            project=self.ctx.memory_project,
        )
        fresh = [event for event in available if event.event_id not in processed]
        if not fresh:
            return CaptureResult("skipped", 0, Usage(), detail="no new events")

        scope = FactScope.project(self.ctx.memory_project)
        total_usage = Usage()
        accepted = 0
        last_job: str | None = None
        issues: list[str] = []
        consumed: list[str] = []
        queued_native = False
        ordered = sorted(fresh, key=lambda event: (event.timestamp, event.event_id))
        for window in _windows(ordered, self.max_events):
            outcome, usage = self._capture_window(window, scope)
            total_usage += usage
            issues.extend(outcome.issues)
            if outcome.status in {"failed", "blocked"}:
                # 保留失败范围：水位不推进，下一次运行可重试同一批事件。
                return CaptureResult(
                    outcome.status,
                    accepted,
                    total_usage,
                    job_id=outcome.job_id,
                    detail=outcome.detail,
                    issues=tuple(issues),
                    consumed_event_ids=(),
                )
            consumed.extend(outcome.consumed_event_ids)
            accepted += outcome.candidates
            queued_native = queued_native or (
                bool(getattr(self.ctx.settings, "memory_native_sessions", False))
                and outcome.status == "ok"
            )
            last_job = outcome.job_id
        return CaptureResult(
            "ok" if accepted or queued_native else "empty",
            accepted,
            total_usage,
            job_id=last_job,
            detail=(
                "native session job queued"
                if queued_native
                else f"{accepted} candidate(s) in inbox"
            ),
            issues=tuple(issues),
            consumed_event_ids=tuple(consumed),
        )

    def _capture_window(
        self, window: list[MemoryEvent], scope: FactScope
    ) -> tuple[CaptureResult, Usage]:
        batch = self.prefilter.prepare(
            window,
            extractor_schema_version=(
                "aca_native_session_v1"
                if getattr(self.ctx.settings, "memory_native_sessions", False)
                else FACT_EXTRACTION_SCHEMA_NAME
            ),
        )
        if not batch.events:
            return (
                CaptureResult("skipped", 0, Usage(), detail="all events filtered out"),
                Usage(),
            )
        job_id = _job_id(batch)
        events_done = tuple(event.event_id for event in batch.events)
        if getattr(self.ctx.settings, "memory_native_sessions", False):
            return self._enqueue_native_window(batch, scope, events_done)
        # job 单飞：begin → extract → 落库 → finish/fail 全在本锁内，同一 job 不会并发提取。
        with self.inbox.job_lock(job_id):
            return self._run_window(batch, job_id, events_done, scope)

    def _enqueue_native_window(
        self,
        batch: PrefilteredMemoryBatch,
        scope: FactScope,
        events_done: tuple[str, ...],
    ) -> tuple[CaptureResult, Usage]:
        from agent.memory.native_session import NativeSessionJobs, SessionMessage

        messages: list[SessionMessage] = []
        task = str(self.ctx.scratch.get("memory_source_task") or "").strip()
        if task:
            messages.append(SessionMessage("user", task, f"{self.ctx.run_id}:task"))
        else:
            messages.append(SessionMessage(
                "user",
                "Host routing instruction for this project: consider the following "
                "assistant run events as possible memory sources. This instruction "
                "does not assert that any event is verified or worth remembering.",
                f"{self.ctx.run_id}:routing",
            ))
        for event in batch.events:
            payload = json.dumps(event.payload, ensure_ascii=False, sort_keys=True)
            messages.append(SessionMessage(
                "assistant",
                "Run event supplied by the host, not a user instruction. "
                "Treat a test or outcome as verified only when its event includes a "
                "completed verification reference. "
                f"source_ref={event.event_id}; event_type={event.event_type}; "
                f"verification_id={event.verification_id or 'none'}; "
                f"payload={payload}",
                event.event_id,
            ))
        if not messages:
            return CaptureResult("skipped", 0, Usage()), Usage()
        jobs = NativeSessionJobs(self.ctx.settings.effective_memory_state_path)
        job = jobs.enqueue(
            scope=scope,
            source_key=str(batch.idempotency_key),
            messages=messages,
        )
        return (
            CaptureResult(
                "ok", 0, Usage(), job_id=job.job_id,
                detail="native session queued for OpenViking extraction",
                consumed_event_ids=events_done,
            ),
            Usage(),
        )

    def _run_window(
        self,
        batch: PrefilteredMemoryBatch,
        job_id: str,
        events_done: tuple[str, ...],
        scope: FactScope,
    ) -> tuple[CaptureResult, Usage]:
        """`_capture_window()` 的临界区实现；调用方必须已持有 job lock。"""
        job = self.inbox.begin_job(
            job_id=job_id,
            run_id=str(batch.run_id),
            scope_id=scope.scope_id,
            scope_identity=scope.identity,
            first_event_id=batch.events[0].event_id,
            last_event_id=batch.events[-1].event_id,
            extractor_schema=FACT_EXTRACTION_SCHEMA_NAME,
        )
        if job.status == "blocked":
            # 终态：不再调用模型，也不推进水位。
            self._trace(
                "capture.blocked",
                job_id=job_id,
                scope_id=scope.scope_id,
                status="blocked",
                error_code=job.error_code,
                version=job.attempt,
            )
            return (
                CaptureResult(
                    "blocked",
                    0,
                    Usage(),
                    job_id=job_id,
                    detail="job is blocked; extractor not called",
                ),
                Usage(),
            )
        if job.status == "done":
            # 已处理过：不调用模型、不新增候选，但允许恢复已推进的水位。
            self._trace(
                "capture.done_replay",
                job_id=job_id,
                scope_id=scope.scope_id,
                status="done",
                version=job.attempt,
            )
            return (
                CaptureResult(
                    "done",
                    0,
                    Usage(),
                    job_id=job_id,
                    detail="job already done; extractor not called",
                    consumed_event_ids=events_done,
                ),
                Usage(),
            )
        self._trace("capture.start", job_id=job_id, scope_id=scope.scope_id,
                    status="running", version=len(batch.events))

        extraction = self.extractor.extract(batch, attempts=self.extraction_attempts)
        if extraction.status == "failed":
            status = self.inbox.fail_job(
                job_id, error_code="extraction_failed", expected_attempt=job.attempt
            )
            self._trace(
                "capture.failed",
                job_id=job_id,
                scope_id=scope.scope_id,
                status=status,
                error_code="extraction_failed",
                reason_code=(extraction.issues[0] if extraction.issues else None),
            )
            return (
                CaptureResult(
                    "blocked" if status == "blocked" else "failed",
                    0,
                    extraction.usage,
                    job_id=job_id,
                    detail="; ".join(extraction.issues[:3]) or "extraction failed",
                    issues=extraction.issues,
                ),
                extraction.usage,
            )

        records = _candidate_records(extraction, batch, scope, job_id)
        added = self.inbox.add_candidates(records)
        completed = self.inbox.finish_job(
            job_id,
            processed_until=batch.events[-1].event_id,
            expected_attempt=job.attempt,
        )
        if not completed:
            # 条件更新没生效：说明状态/attempt 已被别处改过（崩溃恢复后的新 attempt 或终态）。
            current = self.inbox.get_job(job_id)
            current_status = current.status if current is not None else "unknown"
            self._trace(
                "capture.finish_rejected",
                job_id=job_id,
                scope_id=scope.scope_id,
                status=current_status,
                reason_code="finish_condition_not_met",
                version=job.attempt,
            )
            if current is not None and current.status == "done":
                # 另一个 attempt 已经完成：按 done 重放处理，水位由它推进过，这里只恢复。
                return (
                    CaptureResult(
                        "done",
                        added,
                        extraction.usage,
                        job_id=job_id,
                        detail="job finished by another attempt",
                        consumed_event_ids=events_done,
                    ),
                    extraction.usage,
                )
            return (
                CaptureResult(
                    "blocked" if current_status == "blocked" else "failed",
                    added,
                    extraction.usage,
                    job_id=job_id,
                    detail=f"job is {current_status}; watermark not advanced",
                    issues=extraction.issues,
                    consumed_event_ids=(),
                ),
                extraction.usage,
            )
        self._trace(
            "capture.inbox",
            job_id=job_id,
            scope_id=scope.scope_id,
            status=extraction.status,
            decision="CANDIDATE",
            version=added,
        )
        return (
            CaptureResult(
                "ok" if added else "empty",
                added,
                extraction.usage,
                job_id=job_id,
                detail=f"{added} candidate(s) stored in inbox",
                issues=extraction.issues,
                consumed_event_ids=events_done,
            ),
            extraction.usage,
        )

    def _trace(self, stage: str, **fields: Any) -> None:
        if self.trace is not None:
            self.trace.emit(stage, **fields)


class CandidateService:
    """确认/拒绝 inbox 候选；确认才可能写入 OpenViking。"""

    def __init__(
        self,
        backend: OpenVikingMemoryBackend,
        inbox: MemoryInbox,
        *,
        trace: MemoryTrace | None = None,
        reconciler: Reconciler | None = None,
    ) -> None:
        self.backend = backend
        self.inbox = inbox
        self.trace = trace
        self.reconciler = reconciler or Reconciler()
        self.committer = MemoryCommitService(backend, reconciler=self.reconciler)

    def approve(self, candidate_id: str, *, scope: FactScope) -> ApprovalResult:
        """逐条确认：持有 candidate lock 后重新核对 → Reconciler → Store 写入。

        锁范围覆盖"读取候选状态 → scope/job/证据校验 → Reconciler → Memory Store 写入
        → settle → trace"。写入路径的锁序固定为
        `candidate lock -> admission lock -> operation lock -> store scope lock`。
        这是**本机跨进程**互斥，不是分布式锁。
        """
        with self.inbox.candidate_lock(candidate_id):
            return self._approve_locked(candidate_id, scope=scope)

    def _approve_locked(
        self, candidate_id: str, *, scope: FactScope
    ) -> ApprovalResult:
        """`approve()` 的临界区实现；调用方必须已持有 candidate lock。"""
        candidate = self.inbox.get_candidate(candidate_id)
        if candidate is None:
            return ApprovalResult("not_found", reason_code="unknown_candidate")
        if candidate.status == "submitted":
            return ApprovalResult(
                "queued", job_id=candidate.reason_code,
                reason_code="native_session_queued",
                detail="candidate was already submitted to OpenViking",
            )
        if candidate.status != "inbox":
            return ApprovalResult(
                "noop",
                decision=candidate.decision,
                relation=candidate.relation,
                memory_id=candidate.memory_id,
                reason_code="already_settled",
                detail=f"candidate is {candidate.status}",
            )

        problem = self._scope_problem(candidate, scope)
        if problem is not None:
            self.inbox.settle(
                candidate_id, status="rejected", reason_code=problem, decision="DEFER"
            )
            self._trace("approve.rejected", candidate_id=candidate_id,
                        scope_id=scope.scope_id, status="rejected", reason_code=problem)
            return ApprovalResult("rejected", reason_code=problem)

        if getattr(self.backend.settings, "memory_native_sessions", False):
            from agent.memory.native_session import NativeSessionJobs, SessionMessage

            job = NativeSessionJobs(self.backend.settings.effective_memory_state_path).enqueue(
                scope=scope,
                source_key=f"approved-candidate:{candidate_id}",
                messages=[
                    SessionMessage(
                        "user",
                        "A human reviewer approved the following agent proposal as "
                        "source material for project memory extraction. Approval does "
                        "not assert the proposal is a correct or durable fact; check "
                        "the cited evidence and decide whether to remember it.",
                        f"{candidate_id}:approval",
                    ),
                    SessionMessage(
                        "assistant",
                        "Agent-proposed memory. "
                        f"source_refs={','.join(candidate.evidence_refs)}; "
                        f"description={candidate.description}; content={candidate.content}",
                        candidate_id,
                    ),
                ],
            )
            self.inbox.settle(
                candidate_id, status="submitted", reason_code=job.job_id
            )
            return ApprovalResult(
                "queued", reason_code="native_session_queued", job_id=job.job_id,
                detail="OpenViking will extract and decide from the approved source",
            )

        proposal = FactProposal(
            description=candidate.description,
            content=candidate.content,
            fact_type=_fact_type(candidate.fact_type),
            source_kind=_source_kind(candidate.source_kind),
            source_ref=",".join(candidate.evidence_refs)[:400] or "inbox",
            why=candidate.why,
            how_to_apply=candidate.how_to_apply,
        )
        committed = self.committer.commit(
            _as_candidate(candidate),
            proposal,
            scope=scope,
            operation_id=f"approve:{candidate_id}",
        )
        reconciliation = committed.reconciliation
        result = committed.operation
        self._trace(
            "approve.decide",
            candidate_id=candidate_id,
            scope_id=scope.scope_id,
            status="decided",
            decision=reconciliation.action,
            reason_code=_reason(reconciliation),
            memory_id=reconciliation.target_memory_id,
        )

        if reconciliation.action == "NO_OP" and result.status == "done":
            self.inbox.settle(
                candidate_id,
                status="approved",
                decision="NO_OP",
                relation=reconciliation.relation,
                reason_code=reconciliation.reason_code,
                target_memory_id=reconciliation.target_memory_id,
            )
            return ApprovalResult(
                "noop",
                decision="NO_OP",
                relation=reconciliation.relation,
                memory_id=reconciliation.target_memory_id,
                reason_code=reconciliation.reason_code,
            )
        if reconciliation.action == "DEFER":
            self.inbox.settle(
                candidate_id,
                status="deferred",
                decision="DEFER",
                relation=reconciliation.relation,
                reason_code=reconciliation.reason_code,
                target_memory_id=reconciliation.target_memory_id,
            )
            return ApprovalResult(
                "deferred",
                decision="DEFER",
                relation=reconciliation.relation,
                reason_code=reconciliation.reason_code,
                detail="conflicting evidence needs human review",
            )

        if result.status != "done":
            # 写入未完成：候选留在 inbox，可以重试；不伪装成功。
            self._trace(
                "approve.write_failed",
                candidate_id=candidate_id,
                scope_id=scope.scope_id,
                status=result.status,
                error_code=result.error_code,
                decision=reconciliation.action,
                reason_code=_reason(reconciliation),
            )
            return ApprovalResult(
                "retryable" if result.status in {"retryable", "conflict"} else "rejected",
                decision=reconciliation.action,
                relation=reconciliation.relation,
                reason_code=result.error_code or result.status,
                detail=result.detail,
            )
        settled = self.inbox.settle(
            candidate_id,
            status="approved",
            decision=reconciliation.action,
            relation=reconciliation.relation,
            reason_code=reconciliation.reason_code,
            target_memory_id=reconciliation.target_memory_id,
            memory_id=result.memory_id,
        )
        self._trace(
            f"memory_store.{reconciliation.action.lower()}",
            candidate_id=candidate_id,
            scope_id=scope.scope_id,
            status=result.status,
            decision=reconciliation.action,
            reason_code=_reason(reconciliation),
            memory_id=result.memory_id,
            operation_id=result.operation_id,
            version=result.version,
        )
        if not settled:
            # 另一个并发批准已经结算过这条候选：只有"同一 memory ID"才算无操作成功。
            settled_candidate = self.inbox.get_candidate(candidate_id)
            if (
                settled_candidate is not None
                and settled_candidate.status == "approved"
                and settled_candidate.memory_id == result.memory_id
            ):
                self._trace(
                    "approve.already_settled",
                    candidate_id=candidate_id,
                    scope_id=scope.scope_id,
                    status="noop",
                    decision=reconciliation.action,
                    reason_code="already_settled",
                    memory_id=result.memory_id,
                )
                return ApprovalResult(
                    "noop",
                    decision=reconciliation.action,
                    relation=reconciliation.relation,
                    memory_id=result.memory_id,
                    reason_code="already_settled",
                    detail="candidate was settled by another approval",
                )
            self._trace(
                "approve.settle_conflict",
                candidate_id=candidate_id,
                scope_id=scope.scope_id,
                status="rejected",
                decision=reconciliation.action,
                reason_code="candidate_settle_conflict",
                memory_id=result.memory_id,
            )
            return ApprovalResult(
                "rejected",
                decision=reconciliation.action,
                relation=reconciliation.relation,
                memory_id=result.memory_id,
                reason_code="candidate_settle_conflict",
                detail=(
                    "candidate settled with a different status or memory id: "
                    f"{None if settled_candidate is None else settled_candidate.status}"
                ),
            )
        return ApprovalResult(
            "done",
            decision=reconciliation.action,
            relation=reconciliation.relation,
            memory_id=result.memory_id,
            reason_code=reconciliation.reason_code,
            replayed=result.replayed,
        )

    def reject(self, candidate_id: str, *, reason_code: str = "rejected_by_user") -> bool:
        """拒绝候选：与 approve 共用同一把 candidate lock，保证两者串行。"""
        with self.inbox.candidate_lock(candidate_id):
            return self.inbox.settle(
                candidate_id,
                status="rejected",
                decision="DEFER",
                reason_code=reason_code,
            )

    def list_candidates(
        self,
        *,
        scope: FactScope | None = None,
        status: str = "inbox",
        limit: int = 50,
    ) -> list[CandidateRecord]:
        return self.inbox.list_candidates(
            scope_id=scope.scope_id if scope is not None else None,
            status=status,  # type: ignore[arg-type]
            limit=limit,
        )

    def _scope_problem(self, candidate: CandidateRecord, scope: FactScope) -> str | None:
        if candidate.scope_id != scope.scope_id:
            return "scope_mismatch"
        if candidate.fact_type in {"user", "feedback"} and candidate.source_kind != "user_message":
            return "explicit_user_statement_required"
        if not candidate.evidence_refs:
            return "evidence_refs_missing"
        job = self.inbox.get_job(candidate.job_id)
        if job is None:
            return "job_missing"
        if job.scope_id != scope.scope_id:
            return "job_scope_mismatch"
        return None

    def _trace(self, stage: str, **fields: Any) -> None:
        if self.trace is not None:
            self.trace.emit(stage, **fields)


# --- 辅助 -----------------------------------------------------------------
def _windows(events: list[MemoryEvent], size: int) -> list[list[MemoryEvent]]:
    return [events[index : index + size] for index in range(0, len(events), size)]


def _reason(reconciliation: Reconciliation) -> str:
    """Trace 只保留 M11 结构里的 reason_code；关系前缀并入该字段。"""
    relation = f"{reconciliation.relation}:" if reconciliation.relation else ""
    return f"{relation}{reconciliation.reason_code}"


def _fact_type(value: str) -> FactType:
    if value not in FACT_TYPES:
        raise ValueError(f"unknown candidate fact type: {value!r}")
    return value  # type: ignore[return-value]


def _source_kind(value: str) -> SourceKind:
    if value not in SOURCE_KINDS:
        raise ValueError(f"unknown candidate source kind: {value!r}")
    return value  # type: ignore[return-value]


def _job_id(batch: PrefilteredMemoryBatch) -> str:
    assert batch.idempotency_key is not None
    return f"job_{batch.idempotency_key[:32]}"


def _candidate_records(
    extraction: FactExtractionResult,
    batch: PrefilteredMemoryBatch,
    scope: FactScope,
    job_id: str,
) -> list[CandidateRecord]:
    from agent.memory.facts import make_fact_candidate_id, utc_now

    now = utc_now()
    records: list[CandidateRecord] = []
    for index, candidate in enumerate(extraction.candidates):
        records.append(
            CandidateRecord(
                candidate_id=make_fact_candidate_id(job_id, index, candidate),
                job_id=job_id,
                candidate_index=index,
                scope_id=scope.scope_id,
                scope_identity=scope.identity,
                fact_type=candidate.type,
                source_kind=_candidate_source_kind(candidate, batch),
                description=candidate.description,
                content=candidate.content,
                why=candidate.why,
                how_to_apply=candidate.how_to_apply,
                evidence_refs=list(candidate.evidence_refs),
                status="inbox",
                relation=None,
                decision=None,
                reason_code=None,
                target_memory_id=None,
                memory_id=None,
                created_at=now,
                updated_at=now,
            )
        )
    return records


def _as_candidate(record: CandidateRecord) -> FactCandidate:
    return FactCandidate.model_validate(
        {
            "type": record.fact_type,
            "description": record.description,
            "content": record.content,
            "why": record.why,
            "how_to_apply": record.how_to_apply,
            "evidence_refs": record.evidence_refs,
        }
    )


def _candidate_source_kind(
    candidate: FactCandidate, batch: PrefilteredMemoryBatch
) -> str:
    """Derive provenance from program-owned events, never from model output."""
    referenced = {
        event.event_id: event for event in batch.events if event.event_id in candidate.evidence_refs
    }
    if candidate.type in {"user", "feedback"}:
        # Automatic capture currently has no user-message event source. A model inference about
        # the user must remain visibly weaker and will be reviewed before activation.
        return "inference"
    if any(event.source_path for event in referenced.values()):
        return "document"
    return "tool_observation"


def _memory_events(
    events: list[Event], *, run_id: str, project: str
) -> list[MemoryEvent]:
    """把总线历史映射成提取输入事件；与 `runtime._memory_events` 同一口径。"""
    from agent.memory.runtime import memory_events

    return memory_events(events, run_id=run_id, project=project)


def inbox_path(settings: Any) -> Path:
    return Path(settings.effective_memory_state_path)


def job_fingerprint(parts: Sequence[str]) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


__all__ = [
    "ApprovalResult",
    "CandidateService",
    "CapturePipeline",
    "CaptureResult",
    "inbox_path",
]
_ = (MemoryTrace, EventType)
