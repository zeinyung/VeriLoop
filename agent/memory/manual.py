"""Shared policy for memory entered by a person through CLI or HTTP."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

from agent.config import Settings
from agent.memory.audit import append_memory_audit
from agent.memory.capture import ApprovalResult, CandidateService
from agent.memory.commit import MemoryCommitService
from agent.memory.facts import (
    FACT_STATUSES,
    FACT_TYPES,
    FactCandidate,
    FactStatus,
    FactType,
    MemoryFact,
    SourceKind,
    utc_now,
)
from agent.memory.inbox import CandidateRecord, MemoryInbox
from agent.memory.openviking_backend import (
    FactProposal,
    FactScope,
    MemoryOpResult,
    OpenVikingMemoryBackend,
    RecallOutcome,
)
from agent.memory.scope import memory_project
from agent.memory.trace import MemoryTrace
from agent.observability.events import EventType


def _scope(settings: Settings, project: str | None) -> FactScope:
    if project is not None and not project.strip():
        raise ValueError("project must not be blank")
    return FactScope.project(
        memory_project(
            settings.workspace_root,
            explicit=project if project is not None else settings.memory_project,
        )
    )


# --- 原生四类事实入口（CLI/API 的显式记住、修改、忘记、召回） -------------
def _fact_backend(backend: OpenVikingMemoryBackend) -> OpenVikingMemoryBackend:
    if not isinstance(backend, OpenVikingMemoryBackend):
        raise ValueError(
            "this operation needs the OpenViking backend; "
            f"current backend is {getattr(backend, 'backend', 'unknown')!r}"
        )
    return backend


def _fact_scope(backend: OpenVikingMemoryBackend, settings: Settings,
                project: str | None) -> FactScope:
    scope = _scope(settings, project)
    backend.state.remember_scope(scope_id=scope.scope_id, identity=scope.identity)
    return scope


def fact_scope_for(
    backend: OpenVikingMemoryBackend, settings: Settings, project: str | None = None
) -> FactScope:
    """公开的作用域解析入口（CLI/API 共用），不写任何事实。"""
    return _fact_scope(_fact_backend(backend), settings, project)


def _require_fact_type(fact_type: str) -> FactType:
    if fact_type not in FACT_TYPES:
        raise ValueError(f"type must be one of {list(FACT_TYPES)}")
    return fact_type  # type: ignore[return-value]


def _require_fact_status(status: str) -> FactStatus:
    if status not in FACT_STATUSES:
        raise ValueError(f"status must be one of {list(FACT_STATUSES)}")
    return status  # type: ignore[return-value]


def remember_project_fact(
    backend: OpenVikingMemoryBackend,
    settings: Settings,
    *,
    description: str,
    content: str,
    fact_type: str = "project",
    why: str | None = None,
    how_to_apply: str | None = None,
    source_kind: SourceKind = "user_message",
    source_ref: str = "manual",
    project: str | None = None,
    operation_id: str | None = None,
    audit_dir: str | Path | None = None,
) -> MemoryOpResult:
    """显式记住一条四类事实，返回 `done/conflict/retryable/rejected`。"""
    if not description.strip() or not content.strip():
        raise ValueError("description and content must not be blank")
    store = _fact_backend(backend)
    scope = _fact_scope(store, settings, project)
    fact_type_value = _require_fact_type(fact_type)
    if settings.memory_native_sessions:
        from agent.memory.native_session import NativeSessionJobs, SessionMessage

        source_id = operation_id or f"manual:{uuid.uuid4().hex}"
        message = SessionMessage(
            "user",
            f"Please remember this for the current project. {description.strip()}\n"
            f"{content.strip()}\n"
            f"Suggested category: {fact_type_value}. OpenViking should classify it "
            "according to the enabled schemas."
            + (f"\nReason supplied by user: {why.strip()}" if why else "")
            + (f"\nApplication supplied by user: {how_to_apply.strip()}" if how_to_apply else ""),
            source_id,
        )
        job = NativeSessionJobs(settings.effective_memory_state_path).enqueue(
            scope=scope, source_key=source_id, messages=[message]
        )
        return MemoryOpResult(
            status="queued", operation_id=job.job_id, scope_id=scope.scope_id,
            detail="OpenViking session extraction queued",
        )
    proposal = FactProposal(
        description=description.strip(),
        content=content.strip(),
        fact_type=fact_type_value,
        source_kind=source_kind,
        source_ref=source_ref,
        why=why,
        how_to_apply=how_to_apply,
    )
    op_id = operation_id or f"op_{uuid.uuid4().hex[:16]}"
    committed = MemoryCommitService(store).commit(
        FactCandidate(
            type=fact_type_value,
            description=proposal.description,
            content=proposal.content,
            why=proposal.why,
            how_to_apply=proposal.how_to_apply,
            evidence_refs=[source_ref],
        ),
        proposal,
        scope=scope,
        operation_id=op_id,
    )
    result = committed.operation
    if (
        audit_dir is not None
        and committed.reconciliation.writes
        and result.done
        and not result.replayed
        and result.memory_id is not None
    ):
        append_memory_audit(
            audit_dir,
            EventType.MEMORY_WRITE,
            memory_id=result.memory_id,
            project=scope.identity,
            kind=f"fact:{fact_type}",
            source="user",
        )
    return result


def revise_project_fact(
    backend: OpenVikingMemoryBackend,
    settings: Settings,
    memory_id: str,
    *,
    expected_version: int,
    description: str | None = None,
    content: str | None = None,
    why: str | None = None,
    how_to_apply: str | None = None,
    status: str | None = None,
    project: str | None = None,
    operation_id: str | None = None,
    audit_dir: str | Path | None = None,
) -> MemoryOpResult:
    """显式修改一条事实：必须带 `expected_version`，版本不符返回 conflict。"""
    store = _fact_backend(backend)
    scope = _fact_scope(store, settings, project)
    current = store.get_fact(memory_id, scope=scope)
    if current is None:
        return MemoryOpResult(
            status="rejected",
            operation_id=operation_id or f"op_{memory_id}",
            memory_id=memory_id,
            scope_id=scope.scope_id,
            error_code="not_found",
            detail="当前作用域内找不到该记忆",
        )
    if settings.memory_native_sessions:
        if store._find_native_uri(memory_id, scope=scope) is None:
            return MemoryOpResult(
                status="rejected", operation_id=operation_id or f"revise:{memory_id}",
                memory_id=memory_id, scope_id=scope.scope_id,
                error_code="legacy_memory_requires_migration",
                detail="旧目录记忆不在 OpenViking 原生提取的更新范围内；请先完成迁移",
            )
        if current.metadata.version != expected_version:
            return MemoryOpResult(
                status="conflict", operation_id=operation_id or f"revise:{memory_id}",
                memory_id=memory_id, version=current.metadata.version,
                scope_id=scope.scope_id, error_code="version_mismatch",
            )
        if status is not None:
            raise ValueError("native session correction cannot directly change memory status")
        from agent.memory.native_session import NativeSessionJobs, SessionMessage

        source_id = operation_id or f"correction:{uuid.uuid4().hex}"
        corrected = (content if content is not None else current.content).strip()
        message = SessionMessage(
            "user",
            f"Correction to an existing project memory (id {memory_id}, "
            f"version {expected_version}): {current.content}\n"
            f"The corrected information is: {corrected}"
            + (f"\nDescription: {description.strip()}" if description else "")
            + (f"\nReason supplied by user: {why.strip()}" if why else "")
            + (f"\nApplication supplied by user: {how_to_apply.strip()}" if how_to_apply else ""),
            source_id,
        )
        job = NativeSessionJobs(settings.effective_memory_state_path).enqueue(
            scope=scope, source_key=source_id, messages=[message]
        )
        return MemoryOpResult(
            status="queued", operation_id=job.job_id, scope_id=scope.scope_id,
            detail="OpenViking session correction queued; target update is model-decided",
        )
    proposal = FactProposal(
        description=(description or current.description).strip(),
        content=(content or current.content).strip(),
        fact_type=current.metadata.type,
        source_kind="user_message",
        source_ref="manual-revision",
        why=why if why is not None else current.why,
        how_to_apply=how_to_apply if how_to_apply is not None else current.how_to_apply,
    )
    result = store.revise_fact(
        memory_id,
        expected_version=expected_version,
        proposal=proposal,
        scope=scope,
        operation_id=operation_id,
        status=_require_fact_status(status) if status is not None else None,
    )
    if audit_dir is not None and result.done and not result.replayed:
        append_memory_audit(
            audit_dir,
            EventType.MEMORY_WRITE,
            memory_id=memory_id,
            project=scope.identity,
            kind=f"fact:{current.metadata.type}",
            source="user",
        )
    return result


def forget_project_fact(
    backend: OpenVikingMemoryBackend,
    settings: Settings,
    memory_id: str,
    *,
    expected_version: int | None = None,
    project: str | None = None,
    operation_id: str | None = None,
    audit_dir: str | Path | None = None,
) -> MemoryOpResult:
    """显式忘记：先写墓碑再物理删除，回读确认读不到才算 done。"""
    store = _fact_backend(backend)
    scope = _fact_scope(store, settings, project)
    result = store.forget_fact(
        memory_id,
        scope=scope,
        operation_id=operation_id,
        expected_version=expected_version,
    )
    if result.done:
        # M10：删除同时清理受控副本——inbox 候选与按 ID 关联的 Trace。
        memory_inbox(settings).purge_memory(memory_id)
        memory_trace(settings, trace_id="forget").purge_memory(memory_id)
        if audit_dir is not None:
            append_memory_audit(
                audit_dir,
                EventType.MEMORY_FORGOTTEN,
                memory_id=memory_id,
                project=scope.identity,
                kind="fact",
                source="user",
            )
    return result


def recall_project_facts(
    backend: OpenVikingMemoryBackend,
    settings: Settings,
    query: str,
    *,
    k: int | None = None,
    project: str | None = None,
    on_signal: Any = None,
) -> RecallOutcome:
    """按授权 scope 使用 OpenViking 索引召回。

    `on_signal` 用于把召回期的 Review 信号交给装配处（写事件/Trace），召回层自己
    不修改任何事实状态。
    """
    store = _fact_backend(backend)
    scope = _fact_scope(store, settings, project)
    outcome = store.recall_facts(
        query,
        scope=scope,
        k=k or settings.memory_recall_k,
        token_budget=settings.memory_recall_tokens,
    )
    if on_signal is not None:
        for signal in outcome.review_signals:
            on_signal(signal)
    return outcome


def list_project_facts(
    backend: OpenVikingMemoryBackend,
    settings: Settings,
    *,
    project: str | None = None,
    status: str = "active",
    limit: int = 20,
) -> list[MemoryFact]:
    """按状态列举当前作用域的事实（只读，不含墓碑）。"""
    if limit < 1 or limit > 200:
        raise ValueError("limit must be between 1 and 200")
    store = _fact_backend(backend)
    scope = _fact_scope(store, settings, project)
    return store.list_facts(
        scope=scope, statuses=[_require_fact_status(status)], limit=limit
    )


def fact_view(fact: MemoryFact) -> dict[str, Any]:
    """API/CLI 共用的展示结构；不隐藏状态和版本。"""
    return {
        "id": fact.id,
        "type": fact.metadata.type,
        "scope_id": fact.metadata.scope_id,
        "version": fact.metadata.version,
        "status": fact.metadata.status,
        "description": fact.description,
        "content": fact.content,
        "why": fact.why,
        "how_to_apply": fact.how_to_apply,
        "source": {"kind": fact.metadata.source.kind, "ref": fact.metadata.source.ref},
        "created_at": fact.metadata.created_at,
        "updated_at": fact.metadata.updated_at,
    }


# --- 自动候选 inbox（批次 B）---------------------------------------------
def memory_inbox(settings: Settings) -> MemoryInbox:
    return MemoryInbox(settings.effective_memory_state_path, max_attempts=2)


def memory_trace(settings: Settings, *, trace_id: str = "manual") -> MemoryTrace:
    return MemoryTrace(
        settings.trace_dir,
        trace_id=trace_id,
        retention_days=settings.memory_trace_retention_days,
    )


def candidate_service(
    backend: OpenVikingMemoryBackend, settings: Settings, *, trace_id: str = "manual"
) -> CandidateService:
    return CandidateService(
        _fact_backend(backend),
        memory_inbox(settings),
        trace=memory_trace(settings, trace_id=trace_id),
    )


def submit_agent_candidate(
    backend: OpenVikingMemoryBackend,
    settings: Settings,
    *,
    run_id: str,
    description: str,
    content: str,
    fact_type: str = "project",
    why: str | None = None,
    how_to_apply: str | None = None,
    project: str | None = None,
) -> CandidateRecord:
    """Persist an Agent proposal in the inbox without writing an active fact.

    The project derives scope, provenance, IDs, job state, and status. Model supplied text is
    limited to the four fact content fields and remains unavailable to recall until approval.
    """
    if not description.strip() or not content.strip():
        raise ValueError("description and content must not be blank")
    fact_type_value = _require_fact_type(fact_type)
    store = _fact_backend(backend)
    scope = _fact_scope(store, settings, project)
    digest = hashlib.sha256(
        "\0".join((run_id, scope.scope_id, fact_type_value, description, content)).encode()
    ).hexdigest()
    job_id = f"job_agent_{digest[:32]}"
    evidence_ref = f"agent-run:{run_id}"
    inbox = memory_inbox(settings)
    with inbox.job_lock(job_id):
        job = inbox.begin_job(
            job_id=job_id,
            run_id=run_id,
            scope_id=scope.scope_id,
            scope_identity=scope.identity,
            first_event_id=evidence_ref,
            last_event_id=evidence_ref,
            extractor_schema="agent-remember-v1",
        )
        now = utc_now()
        record = CandidateRecord(
            candidate_id=f"candidate_{digest[:32]}",
            job_id=job_id,
            candidate_index=0,
            scope_id=scope.scope_id,
            scope_identity=scope.identity,
            fact_type=fact_type_value,
            source_kind="inference",
            description=description.strip(),
            content=content.strip(),
            why=why.strip() if why else None,
            how_to_apply=how_to_apply.strip() if how_to_apply else None,
            evidence_refs=[evidence_ref],
            status="inbox",
            relation=None,
            decision=None,
            reason_code=None,
            target_memory_id=None,
            memory_id=None,
            created_at=now,
            updated_at=now,
        )
        inbox.add_candidates([record])
        if job.status == "running":
            inbox.finish_job(
                job_id, processed_until=evidence_ref, expected_attempt=job.attempt
            )
    return inbox.get_candidate(record.candidate_id) or record


def list_candidates(
    backend: OpenVikingMemoryBackend,
    settings: Settings,
    *,
    project: str | None = None,
    status: str = "inbox",
    limit: int = 50,
) -> list[CandidateRecord]:
    """列出待确认候选；自动通道的产物只能从这里被看到。"""
    if status not in {"inbox", "approved", "rejected", "deferred"}:
        raise ValueError("status must be inbox, approved, rejected or deferred")
    if not 1 <= limit <= 200:
        raise ValueError("limit must be between 1 and 200")
    store = _fact_backend(backend)
    scope = _fact_scope(store, settings, project)
    return candidate_service(store, settings).list_candidates(
        scope=scope, status=status, limit=limit
    )


def approve_candidate(
    backend: OpenVikingMemoryBackend,
    settings: Settings,
    candidate_id: str,
    *,
    project: str | None = None,
    trace_id: str = "manual",
) -> ApprovalResult:
    """逐条确认：重新核对 scope/job/证据 → Reconciler → 写入 OpenViking。"""
    store = _fact_backend(backend)
    scope = _fact_scope(store, settings, project)
    service = candidate_service(store, settings, trace_id=trace_id)
    result = service.approve(candidate_id, scope=scope)
    if (
        result.status == "done"
        and result.decision in {"ADD", "UPDATE"}
        and not result.replayed
        and result.memory_id is not None
    ):
        append_memory_audit(
            settings.trace_dir,
            EventType.MEMORY_WRITE,
            memory_id=result.memory_id,
            project=scope.identity,
            kind=f"candidate:{result.decision}",
            source="inbox-approval",
        )
    return result


def reject_candidate(
    backend: OpenVikingMemoryBackend,
    settings: Settings,
    candidate_id: str,
    *,
    reason_code: str = "rejected_by_user",
) -> bool:
    store = _fact_backend(backend)
    return candidate_service(store, settings).reject(
        candidate_id, reason_code=reason_code
    )


def candidate_view(record: CandidateRecord) -> dict[str, Any]:
    return {
        "candidate_id": record.candidate_id,
        "job_id": record.job_id,
        "scope_id": record.scope_id,
        "type": record.fact_type,
        "source_kind": record.source_kind,
        "description": record.description,
        "content": record.content,
        "why": record.why,
        "how_to_apply": record.how_to_apply,
        "evidence_refs": list(record.evidence_refs),
        "status": record.status,
        "decision": record.decision,
        "relation": record.relation,
        "reason_code": record.reason_code,
        "memory_id": record.memory_id,
    }
