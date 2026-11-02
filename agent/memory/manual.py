"""Shared policy for memory entered by a person through CLI or HTTP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.config import Settings
from agent.memory.audit import append_memory_audit
from agent.memory.backend import VALID_KINDS, VALID_STATUSES, MemoryBackend
from agent.memory.capture import ApprovalResult, CandidateService
from agent.memory.facts import (
    FACT_STATUSES,
    FACT_TYPES,
    FactStatus,
    FactType,
    MemoryFact,
)
from agent.memory.governance import MemoryGovernance, memory_project
from agent.memory.inbox import CandidateRecord, MemoryInbox
from agent.memory.models import MemoryCandidate
from agent.memory.openviking_backend import (
    FactProposal,
    FactScope,
    MemoryOpResult,
    OpenVikingMemoryBackend,
    RecallOutcome,
)
from agent.memory.store import source_digest
from agent.memory.subject import SubjectResolver
from agent.memory.trace import MemoryTrace
from agent.observability.events import EventType
from agent.types import MemoryRecord

_KEYED_KINDS = frozenset({"preference", "project_config", "decision"})


def _scope(settings: Settings, project: str | None) -> dict[str, str]:
    if project is not None and not project.strip():
        raise ValueError("project must not be blank")
    return {
        "project": memory_project(
            settings.workspace_root,
            explicit=project if project is not None else settings.memory_project,
        )
    }


def add_user_memory(
    backend: MemoryBackend,
    settings: Settings,
    text: str,
    *,
    kind: str = "fact",
    project: str | None = None,
    subject: str | None = None,
    stability: str | None = None,
    source_path: str | None = None,
    audit_dir: str | Path | None = None,
) -> str:
    """A manual fact needs an explicit stable claim or a verified source file."""
    if kind not in VALID_KINDS:
        raise ValueError(f"kind must be one of {sorted(VALID_KINDS)}")
    if not text.strip():
        raise ValueError("memory text must not be blank")
    scope = _scope(settings, project)
    if kind in _KEYED_KINDS:
        if not (subject or "").strip():
            raise ValueError(f"{kind} memories require subject")
        candidate = MemoryCandidate.model_validate(
            {
                "kind": kind,
                "statement": text,
                "evidence_event_ids": ["manual"],
            }
        )
        resolution = SubjectResolver().resolve(
            candidate,
            explicit_subject=subject,
        )
        if resolution.outcome != "resolved" or resolution.canonical_subject is None:
            raise ValueError(f"invalid {kind} subject: {resolution.reason}")
        subject = resolution.canonical_subject
    elif subject is not None:
        raise ValueError("subject applies to keyed memory kinds only")

    if kind == "fact":
        if stability == "stable":
            if source_path is not None:
                raise ValueError("stable facts cannot also bind a source file")
        elif stability in (None, "volatile") and source_path:
            root = Path(settings.workspace_root).expanduser().resolve()
            path = (root / source_path).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("source_path must be an existing file inside workspace_root")
            scope["source_path"] = path.relative_to(root).as_posix()
            scope["source_digest"] = source_digest(path)
            stability = "volatile"
        else:
            raise ValueError("facts require stability='stable' or an existing source_path")
    elif stability is not None or source_path is not None:
        raise ValueError("stability and source_path apply to facts only")

    memory_id = MemoryGovernance(backend).add(
        text.strip(),
        kind=kind,
        scope=scope,
        source="user",
        subject=subject.strip() if subject else None,
        stability=stability,
    )
    if audit_dir is not None:
        append_memory_audit(
            audit_dir,
            EventType.MEMORY_WRITE,
            memory_id=memory_id,
            project=scope["project"],
            kind=kind,
            source="user",
        )
    return memory_id


def forget_user_memory(
    backend: MemoryBackend,
    settings: Settings,
    memory_id: str,
    *,
    project: str | None = None,
    audit_dir: str | Path | None = None,
) -> bool:
    """Forget one record only when it belongs to the selected project."""
    scope = _scope(settings, project)
    record = next(
        (
            item
            for item in backend.list(scope=scope, limit=1000)
            if item.id == memory_id
        ),
        None,
    )
    if record is None or not backend.forget(memory_id):
        return False
    if audit_dir is not None:
        append_memory_audit(
            audit_dir,
            EventType.MEMORY_FORGOTTEN,
            memory_id=memory_id,
            project=scope["project"],
            kind=record.kind,
            source="user",
        )
    return True


def browse_user_memory(
    backend: MemoryBackend,
    settings: Settings,
    *,
    project: str | None = None,
    status: str = "active",
    query: str | None = None,
    limit: int = 20,
) -> list[MemoryRecord]:
    """Administrative browse, scoped to one project and one status."""
    if status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {sorted(VALID_STATUSES)}")
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")
    scope = _scope(settings, project)
    if query:
        return backend.search(
            query, k=limit, scope=scope, statuses=[status],
        )
    return backend.list(scope=scope, statuses=[status], limit=limit)


# --- 原生四类事实入口（CLI/API 的显式记住、修改、忘记、召回） -------------
def _fact_backend(backend: MemoryBackend) -> OpenVikingMemoryBackend:
    if not isinstance(backend, OpenVikingMemoryBackend):
        raise ValueError(
            "this operation needs the OpenViking backend; "
            f"current backend is {getattr(backend, 'backend', 'unknown')!r}"
        )
    return backend


def _fact_scope(backend: OpenVikingMemoryBackend, settings: Settings,
                project: str | None) -> FactScope:
    scope = backend.scope_for(_scope(settings, project))
    backend.state.remember_scope(scope_id=scope.scope_id, identity=scope.identity)
    return scope


def fact_scope_for(
    backend: MemoryBackend, settings: Settings, project: str | None = None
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
    backend: MemoryBackend,
    settings: Settings,
    *,
    description: str,
    content: str,
    fact_type: str = "project",
    why: str | None = None,
    how_to_apply: str | None = None,
    source_kind: str = "user_message",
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
    result = store.remember_fact(
        FactProposal(
            description=description.strip(),
            content=content.strip(),
            fact_type=_require_fact_type(fact_type),
            source_kind=source_kind,
            source_ref=source_ref,
            why=why,
            how_to_apply=how_to_apply,
        ),
        scope=scope,
        operation_id=operation_id,
    )
    if audit_dir is not None and result.memory_id is not None:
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
    backend: MemoryBackend,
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
    if audit_dir is not None and result.done:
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
    backend: MemoryBackend,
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
    backend: MemoryBackend,
    settings: Settings,
    query: str,
    *,
    k: int | None = None,
    project: str | None = None,
    on_signal: Any = None,
) -> RecallOutcome:
    """按授权 scope 召回；索引未就绪时会说明退化到 ls/read。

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
    backend: MemoryBackend,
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
    backend: MemoryBackend, settings: Settings, *, trace_id: str = "manual"
) -> CandidateService:
    return CandidateService(
        _fact_backend(backend),
        memory_inbox(settings),
        trace=memory_trace(settings, trace_id=trace_id),
    )


def list_candidates(
    backend: MemoryBackend,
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
    backend: MemoryBackend,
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
    if result.status == "done" and result.memory_id is not None:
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
    backend: MemoryBackend,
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
