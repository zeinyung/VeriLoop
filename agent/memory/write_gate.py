"""长期记忆写入的确定性准入、去重与冲突裁决。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Literal

from agent.memory.backend import content_hash
from agent.memory.models import (
    MEMORY_CANDIDATE_SCHEMA_VERSION,
    GateDecision,
    IdentityMode,
    MemoryCandidate,
)
from agent.memory.subject import SubjectResolution
from agent.observability.tracing import redact
from agent.types import MemoryRecord

GateStatus = Literal["active", "pending"]

_SUPPORTED_KINDS = frozenset(
    {"preference", "project_config", "decision", "fact", "lesson", "failure"}
)
_KEYED_KINDS = frozenset({"preference", "project_config", "decision"})
_EPISODIC_KINDS = frozenset({"lesson", "failure"})
_TRUSTED_ACTIVE_SOURCES = frozenset({"user", "verified-task"})
_VALID_SOURCES = _TRUSTED_ACTIVE_SOURCES | {"tool"}
_VALID_STABILITIES = frozenset({"stable", "volatile"})
_MIN_STATEMENT_CHARS = 10
_MAX_STATEMENT_CHARS = 2_000


@dataclass(frozen=True, slots=True)
class MemoryWriteRequest:
    """模型不可控制的写入上下文与已解析候选。"""

    schema_version: str
    candidate_id: str
    idempotency_key: str
    kind: str
    statement: str
    source: str
    project: str
    run_id: str | None
    scope: Mapping[str, str]
    resolution: SubjectResolution
    evidence_event_ids: tuple[str, ...] = ()
    known_evidence_event_ids: frozenset[str] = frozenset()
    source_path: str | None = None
    source_digest: str | None = None
    current_source_digest: str | None = None
    stability: str | None = None
    problem_signature: str | None = None
    action: str | None = None
    outcome: str | None = None
    environment: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_candidate(
        cls,
        candidate: MemoryCandidate,
        *,
        batch_id: str,
        candidate_index: int,
        project: str,
        run_id: str,
        source: str,
        scope: Mapping[str, str],
        resolution: SubjectResolution,
        known_evidence_event_ids: Sequence[str],
        current_source_digest: str | None = None,
    ) -> MemoryWriteRequest:
        """为提取候选生成稳定 ID；恢复执行会得到同一请求键。"""
        candidate_id = make_candidate_id(batch_id, candidate_index, candidate)
        idempotency_key = _digest({"batch_id": batch_id, "candidate_id": candidate_id})
        return cls(
            schema_version=MEMORY_CANDIDATE_SCHEMA_VERSION,
            candidate_id=candidate_id,
            idempotency_key=idempotency_key,
            kind=candidate.kind,
            statement=candidate.statement,
            source=source,
            project=project,
            run_id=run_id,
            scope=dict(scope),
            resolution=resolution,
            evidence_event_ids=tuple(candidate.evidence_event_ids),
            known_evidence_event_ids=frozenset(known_evidence_event_ids),
            source_path=candidate.source_path,
            source_digest=scope.get("source_digest"),
            current_source_digest=current_source_digest,
            stability=candidate.stability,
            problem_signature=candidate.problem_signature,
            action=candidate.action,
            outcome=candidate.outcome,
            environment=dict(candidate.environment),
        )


@dataclass(frozen=True, slots=True)
class MemoryGateResult:
    """可持久化或审计的 Gate 裁决。"""

    decision: GateDecision
    rule: str
    reasons: tuple[str, ...]
    content_hash: str
    identity_mode: IdentityMode | None = None
    canonical_subject: str | None = None
    status: GateStatus | None = None
    duplicate_id: str | None = None
    supersedes_id: str | None = None

    @property
    def persists(self) -> bool:
        return self.decision in {"admit", "supersede_pending"}


def make_candidate_id(
    batch_id: str,
    candidate_index: int,
    candidate: MemoryCandidate | Mapping[str, Any],
) -> str:
    """批次、序号和规范化候选共同确定候选 ID。"""
    body = (
        candidate.model_dump(mode="json")
        if isinstance(candidate, MemoryCandidate)
        else dict(candidate)
    )
    return f"cand_{_digest({'batch_id': batch_id, 'index': candidate_index, 'body': body})}"


class MemoryWriteGate:
    """按架构规定的固定顺序裁决写入，不执行后端操作。"""

    def decide(
        self,
        request: MemoryWriteRequest,
        existing: Sequence[MemoryRecord] = (),
    ) -> MemoryGateResult:
        digest = content_hash(request.statement)

        if request.schema_version != MEMORY_CANDIDATE_SCHEMA_VERSION:
            return _result("reject", "schema_version", "unknown_schema_version", digest)

        source_issue = _source_scope_issue(request)
        if source_issue is not None:
            return _result("reject", "source_scope", source_issue, digest)

        if _contains_sensitive_data(request):
            return _result("reject", "sensitive_data", "unredacted_sensitive_data", digest)

        quality_issue = _quality_issue(request.statement)
        if quality_issue is not None:
            return _result("reject", "content_quality", quality_issue, digest)

        evidence_issue = _evidence_issue(request)
        if evidence_issue is not None:
            return _result("reject", "evidence", evidence_issue, digest)

        identity = _identity_result(request, digest)
        if identity is not None:
            return identity

        freshness_issue = _freshness_issue(request)
        if freshness_issue is not None:
            return _result("reject", "freshness", freshness_issue, digest)

        relevant = [record for record in existing if _is_current(record, request.project)]
        replay = [
            record
            for record in relevant
            if record.metadata.get("candidate_id") == request.candidate_id
            or record.metadata.get("idempotency_key") == request.idempotency_key
        ]
        if len(replay) > 1:
            return _review("idempotency", "candidate_id_conflict", request, digest)
        if replay:
            return _duplicate("idempotency", "candidate_id_replay", request, digest, replay[0])

        exact = [
            record
            for record in relevant
            if _same_identity(record, request)
            and record.metadata.get("content_hash") == digest
            and _same_episodic_context(record, request)
        ]
        if len(exact) > 1:
            return _review("exact_duplicate", "multiple_exact_records", request, digest)
        if exact:
            return _duplicate("exact_duplicate", "exact_duplicate", request, digest, exact[0])

        status: GateStatus = "active" if request.source in _TRUSTED_ACTIVE_SOURCES else "pending"
        if request.resolution.identity_mode == "episodic":
            return _admit("status", "new_episodic_record", request, digest, status)

        conflicts = [record for record in relevant if _same_identity(record, request)]
        active = [record for record in conflicts if _status(record) == "active"]
        pending = [record for record in conflicts if _status(record) == "pending"]
        if len(active) > 1 or pending:
            return _review("conflict", "ambiguous_keyed_conflict", request, digest)
        if not active:
            return _admit("status", "new_keyed_record", request, digest, status)

        previous = active[0]
        if status == "pending":
            return MemoryGateResult(
                decision="supersede_pending",
                rule="conflict",
                reasons=("keyed_value_changed",),
                content_hash=digest,
                identity_mode="keyed",
                canonical_subject=request.resolution.canonical_subject,
                status="pending",
                supersedes_id=previous.id,
            )
        return _admit(
            "conflict",
            "trusted_keyed_replacement",
            request,
            digest,
            "active",
            supersedes_id=previous.id,
        )


def _source_scope_issue(request: MemoryWriteRequest) -> str | None:
    if request.source not in _VALID_SOURCES:
        return "invalid_source"
    if not request.project.strip() or request.scope.get("project") != request.project:
        return "invalid_project_scope"
    if not request.candidate_id or not request.idempotency_key:
        return "missing_idempotency_identity"
    if request.source == "tool" and not request.run_id:
        return "derived_write_requires_run_id"
    return None


def _contains_sensitive_data(request: MemoryWriteRequest) -> bool:
    business_data = {
        "statement": request.statement,
        "problem_signature": request.problem_signature,
        "action": request.action,
        "outcome": request.outcome,
        "environment": dict(request.environment),
    }
    return redact(business_data) != business_data


def _quality_issue(statement: str) -> str | None:
    normalized = " ".join(statement.split())
    if len(normalized) < _MIN_STATEMENT_CHARS:
        return "content_too_thin"
    if len(normalized) > _MAX_STATEMENT_CHARS:
        return "content_too_large"
    return None


def _evidence_issue(request: MemoryWriteRequest) -> str | None:
    if len(set(request.evidence_event_ids)) != len(request.evidence_event_ids):
        return "duplicate_evidence_id"
    if not set(request.evidence_event_ids) <= request.known_evidence_event_ids:
        return "unknown_evidence_id"
    return None


def _identity_result(
    request: MemoryWriteRequest,
    digest: str,
) -> MemoryGateResult | None:
    if request.kind not in _SUPPORTED_KINDS:
        return _result("reject", "identity", "unsupported_kind", digest)
    resolution = request.resolution
    if resolution.outcome == "review":
        return _review("identity", resolution.reason, request, digest)
    if resolution.outcome == "reject":
        return _result("reject", "identity", resolution.reason, digest)

    expected: set[IdentityMode]
    if request.kind in _KEYED_KINDS:
        expected = {"keyed"}
    elif request.kind in _EPISODIC_KINDS:
        expected = {"episodic"}
    else:
        expected = {"keyed", "episodic"}
    if resolution.identity_mode not in expected:
        return _result("reject", "identity", "identity_mode_mismatch", digest)
    if resolution.identity_mode == "keyed" and not resolution.canonical_subject:
        return _review("identity", "canonical_subject_required", request, digest)
    if resolution.identity_mode == "episodic" and resolution.canonical_subject is not None:
        return _result("reject", "identity", "episodic_subject_forbidden", digest)
    return None


def _freshness_issue(request: MemoryWriteRequest) -> str | None:
    if request.kind != "fact":
        return "stability_only_applies_to_fact" if request.stability is not None else None
    stability = request.stability or "volatile"
    if stability not in _VALID_STABILITIES:
        return "invalid_stability"
    path = request.source_path or request.scope.get("source_path")
    digest = request.source_digest or request.scope.get("source_digest")
    if stability == "stable":
        return "stable_fact_has_source" if path is not None else None
    if path is None or not _safe_relative_path(path):
        return "volatile_fact_requires_safe_source_path"
    if request.source_path is not None and request.scope.get("source_path") not in {
        None,
        request.source_path,
    }:
        return "source_path_mismatch"
    if not digest:
        return "volatile_fact_requires_source_digest"
    if request.current_source_digest is not None and digest != request.current_source_digest:
        return "stale_source_digest"
    return None


def _safe_relative_path(value: str) -> bool:
    if "\\" in value:
        return False
    path = PurePosixPath(value)
    return bool(value.strip()) and not path.is_absolute() and ".." not in path.parts


def _is_current(record: MemoryRecord, project: str) -> bool:
    return (
        _status(record) in {"active", "pending"}
        and (record.metadata.get("scope") or {}).get("project") == project
    )


def _status(record: MemoryRecord) -> str:
    return str(record.metadata.get("status", "active"))


def _same_identity(record: MemoryRecord, request: MemoryWriteRequest) -> bool:
    mode = request.resolution.identity_mode
    stored_mode = record.metadata.get("identity_mode")
    if stored_mode is None:
        stored_mode = (
            "keyed"
            if record.metadata.get("canonical_subject") or record.metadata.get("subject")
            else "episodic"
        )
    if stored_mode != mode or record.kind != request.kind:
        return False
    if mode == "keyed":
        stored_subject = record.metadata.get("canonical_subject") or record.metadata.get("subject")
        return stored_subject == request.resolution.canonical_subject
    return True


def _same_episodic_context(record: MemoryRecord, request: MemoryWriteRequest) -> bool:
    if request.resolution.identity_mode != "episodic":
        return True
    metadata = record.metadata
    stored_evidence = metadata.get("evidence_event_ids", metadata.get("evidence_ids", []))
    return (
        metadata.get("problem_signature") == request.problem_signature
        and metadata.get("action") == request.action
        and metadata.get("outcome") == request.outcome
        and (metadata.get("environment") or {}) == dict(request.environment)
        and tuple(stored_evidence or ()) == request.evidence_event_ids
        and (metadata.get("scope") or {}) == dict(request.scope)
    )


def _result(
    decision: GateDecision,
    rule: str,
    reason: str,
    digest: str,
) -> MemoryGateResult:
    return MemoryGateResult(decision, rule, (reason,), digest)


def _review(
    rule: str,
    reason: str,
    request: MemoryWriteRequest,
    digest: str,
) -> MemoryGateResult:
    return MemoryGateResult(
        "review",
        rule,
        (reason,),
        digest,
        identity_mode=request.resolution.identity_mode,
        canonical_subject=request.resolution.canonical_subject,
    )


def _duplicate(
    rule: str,
    reason: str,
    request: MemoryWriteRequest,
    digest: str,
    record: MemoryRecord,
) -> MemoryGateResult:
    return MemoryGateResult(
        "duplicate",
        rule,
        (reason,),
        digest,
        identity_mode=request.resolution.identity_mode,
        canonical_subject=request.resolution.canonical_subject,
        duplicate_id=record.id,
    )


def _admit(
    rule: str,
    reason: str,
    request: MemoryWriteRequest,
    digest: str,
    status: GateStatus,
    *,
    supersedes_id: str | None = None,
) -> MemoryGateResult:
    return MemoryGateResult(
        "admit",
        rule,
        (reason,),
        digest,
        identity_mode=request.resolution.identity_mode,
        canonical_subject=request.resolution.canonical_subject,
        status=status,
        supersedes_id=supersedes_id,
    )


def _digest(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
