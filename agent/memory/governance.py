"""长期记忆的持久化薄适配、生命周期和召回治理。

新增写入全部先交给 `MemoryWriteGate` 裁决；本模块只执行确定的持久化动作，并继续负责
pending 激活/拒绝、来源失效、归档、遗忘和 active-only 召回。Mem0 与 PostgreSQL
因此共享同一套准入语义，而不会在后端内重新推断 kind、身份或冲突关系。
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent.errors import StoreError
from agent.memory.backend import MemoryBackend
from agent.memory.models import MEMORY_CANDIDATE_SCHEMA_VERSION
from agent.memory.subject import SubjectResolution
from agent.memory.write_gate import (
    MemoryGateResult,
    MemoryWriteGate,
    MemoryWriteRequest,
    make_candidate_id,
)
from agent.types import MemoryRecord

if TYPE_CHECKING:
    from agent.tools.registry import ToolContext

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GovernedMemoryWrite:
    """一次 Write Gate 裁决及其可选持久化结果。"""

    gate: MemoryGateResult
    memory_id: str | None


def memory_project(project_root: str | Path, *, explicit: str = "") -> str:
    """Use a logical project ID when supplied, else a canonical stable root."""
    chosen = explicit.strip()
    return chosen or os.path.normcase(str(Path(project_root).expanduser().resolve()))


def run_scope(ctx: ToolContext) -> dict[str, str]:
    """A run carries the same project ID through tools and the completion gate."""
    explicit = ctx.memory_project or ctx.settings.memory_project
    return {"project": memory_project(ctx.workspace.root, explicit=explicit)}


def run_governance(ctx: ToolContext) -> MemoryGovernance | None:
    """Use the governed contract; never fall back to a direct active write."""
    return MemoryGovernance(ctx.memory) if isinstance(ctx.memory, MemoryBackend) else None


# 各 kind 召回时必须匹配的作用域键；记录里为 None 的键视为跨作用域。
_SCOPE_KEYS = {
    "preference": ("project",),
    "lesson": ("project", "branch"),
    "failure": ("project", "branch"),
}
_FACT_STABLE_KEYS = ("project",)
_FACT_VOLATILE_KEYS = ("project", "source_path", "source_digest")


def _scope_keys(kind: str, metadata: dict[str, Any]) -> tuple[str, ...]:
    """fact 默认按 volatile 保守处理：绑来源文件摘要，摘要不一致即不召回。"""
    if kind == "fact":
        stability = str(metadata.get("stability", "volatile"))
        return _FACT_STABLE_KEYS if stability == "stable" else _FACT_VOLATILE_KEYS
    return _SCOPE_KEYS.get(kind, ("project", "branch"))


def _scope_matches(record: MemoryRecord, scope: dict[str, Any], keys: Sequence[str]) -> bool:
    stored = record.metadata.get("scope") or {}
    for key in keys:
        actual = stored.get(key)
        if actual is None:
            continue
        expected = scope.get(key)
        if expected is None or str(actual) != str(expected):
            return False
    return True


def _is_expired(value: Any, now: datetime) -> bool:
    """payload 里的 ISO 过期时间；无法解析时按未过期处理，不误删可召回记录。"""
    if not value:
        return False
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return False
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment <= now


class MemoryGovernance:
    """Write Gate 的持久化薄适配，以及记忆生命周期与召回入口。"""

    def __init__(self, backend: MemoryBackend) -> None:
        self.backend = backend
        self.write_gate = MemoryWriteGate()

    @property
    def backend_name(self) -> str:
        return self.backend.backend

    def add(
        self,
        text: str,
        *,
        kind: str = "lesson",
        scope: dict[str, Any] | None = None,
        source: str = "tool",
        subject: str | None = None,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        expires_at: datetime | None = None,
        evidence_ids: Sequence[str] | None = None,
        run_id: str | None = None,
        stability: str | None = None,
    ) -> str:
        """把受信入口转换为 Gate 请求，并只持久化 Gate 准入的记录。"""
        write_scope = dict(scope or {})
        project = str(write_scope.get("project") or "")
        subject = subject.strip() if subject else None
        payload = dict(metadata or {})
        evidence = tuple(evidence_ids or ())
        declared_stability = stability or payload.get("stability")
        gate_source = "verified-task" if source == "tool" and status == "active" else source
        resolution = _legacy_resolution(kind, subject)
        candidate_body = {
            "kind": kind,
            "statement": text,
            "subject": subject,
            "scope": write_scope,
            "source": source,
            "run_id": run_id,
            "evidence_event_ids": evidence,
        }
        candidate_id = make_candidate_id(run_id or f"manual:{project}", 0, candidate_body)
        request = MemoryWriteRequest(
            schema_version=MEMORY_CANDIDATE_SCHEMA_VERSION,
            candidate_id=candidate_id,
            idempotency_key=candidate_id,
            kind=kind,
            statement=text,
            source=gate_source,
            project=project,
            run_id=run_id,
            scope=write_scope,
            resolution=resolution,
            evidence_event_ids=evidence,
            known_evidence_event_ids=frozenset(evidence),
            source_path=write_scope.get("source_path"),
            source_digest=write_scope.get("source_digest"),
            current_source_digest=write_scope.get("source_digest"),
            stability=str(declared_stability) if declared_stability is not None else None,
            problem_signature=payload.get("problem_signature"),
            action=payload.get("action"),
            outcome=payload.get("outcome"),
            environment=payload.get("environment") or {},
        )
        if evidence_ids is not None:
            payload["evidence_ids"] = list(evidence)
        if expires_at is not None:
            payload["expires_at"] = expires_at.astimezone(UTC).isoformat(timespec="seconds")
        write = self.write_request(
            request,
            metadata=payload,
            persistence_source=source,
            expires_at=expires_at,
        )
        if write.memory_id is not None:
            return write.memory_id
        prefix = "M1: " if write.gate.rule == "source_scope" else "memory write denied: "
        raise ValueError(prefix + ", ".join(write.gate.reasons))

    def write_request(
        self,
        request: MemoryWriteRequest,
        *,
        metadata: dict[str, Any] | None = None,
        persistence_source: str | None = None,
        expires_at: datetime | None = None,
    ) -> GovernedMemoryWrite:
        """裁决一个已解析请求；reject/review 只返回审计结果，不写后端。"""
        result = self.write_gate.decide(
            request,
            self._current_records(request.project),
        )
        if result.decision == "duplicate":
            if result.duplicate_id is None:
                raise StoreError("Write Gate returned duplicate without a record id")
            return GovernedMemoryWrite(result, result.duplicate_id)
        if not result.persists:
            return GovernedMemoryWrite(result, None)

        payload = dict(metadata or {})
        payload.update(
            {
                "schema_version": request.schema_version,
                "candidate_id": request.candidate_id,
                "idempotency_key": request.idempotency_key,
                "identity_mode": result.identity_mode,
                "canonical_subject": result.canonical_subject,
                "evidence_event_ids": list(request.evidence_event_ids),
                "gate_decision": result.decision,
                "gate_reasons": list(result.reasons),
                "problem_signature": request.problem_signature,
                "action": request.action,
                "outcome": request.outcome,
                "environment": dict(request.environment),
            }
        )
        if request.stability is not None:
            payload["stability"] = request.stability
        elif request.kind == "fact":
            payload["stability"] = "volatile"
        if request.run_id:
            payload["run_id"] = request.run_id
        if expires_at is not None:
            payload["expires_at"] = expires_at.astimezone(UTC).isoformat(timespec="seconds")

        memory_id = self.backend.add(
            request.statement,
            kind=request.kind,
            scope=dict(request.scope),
            source=persistence_source or request.source,
            subject=result.canonical_subject,
            status=result.status or "pending",
            metadata=payload,
            expires_at=expires_at,
            supersedes_id=result.supersedes_id,
        )
        if (
            result.status == "active"
            and result.supersedes_id is not None
            and not self.backend.update(result.supersedes_id, status="superseded")
        ):
            self.backend.update(memory_id, status="pending")
            raise StoreError(f"cannot supersede active memory {result.supersedes_id}")
        return GovernedMemoryWrite(result, memory_id)

    def active_user_preference(self, *, scope: dict[str, Any], subject: str) -> bool:
        """Conservatively detect an explicit preference before tool execution."""
        return self.active_user_preference_id(scope=scope, subject=subject) is not None

    def active_user_preference_id(self, *, scope: dict[str, Any], subject: str) -> str | None:
        """Return the sole active user preference for a subject, or fail closed."""
        records = self.backend.list(
            scope={"project": str(scope["project"])},
            statuses=["active"],
            limit=1000,
        )
        if len(records) == 1000:
            raise StoreError("cannot classify preference override: active memory scan truncated")
        matches = [
            record.id
            for record in records
            if record.kind == "preference"
            and record.metadata.get("source") == "user"
            and record.metadata.get("subject") == subject
        ]
        if len(matches) > 1:
            raise StoreError(
                "cannot classify preference override: multiple active user preferences"
            )
        return matches[0] if matches else None

    def recall(
        self,
        query: str,
        *,
        scope: dict[str, Any],
        k: int = 5,
        kinds: Sequence[str] | None = None,
        include_failures: bool = False,
    ) -> list[MemoryRecord]:
        """M5 分级作用域 + 强制 active；M6 failure 默认排除。"""
        project = (scope or {}).get("project")
        if not project:
            raise ValueError("recall requires scope.project")
        effective = list(kinds) if kinds else ["preference", "lesson", "fact"]
        if include_failures and (kinds is None or "failure" in effective):
            if "failure" not in effective:
                effective.append("failure")
        elif "failure" in effective:
            effective.remove("failure")
        if not effective:
            return []

        records = self.backend.search(
            query,
            k=max(k * 3, k),
            kinds=effective,
            scope={"project": str(project)},
            statuses=["active"],
        )
        now = datetime.now(UTC)
        picked: list[MemoryRecord] = []
        for record in records:
            kind = record.kind
            if kind == "failure" and not include_failures:
                continue
            if str(record.metadata.get("status", "active")) != "active":
                continue
            stored_scope = record.metadata.get("scope") or {}
            if (
                kind == "fact"
                and record.metadata.get("stability", "volatile") == "volatile"
                and scope.get("source_digest") is not None
                and (
                    stored_scope.get("source_path") is None
                    or stored_scope.get("source_path") == scope.get("source_path")
                )
                and stored_scope.get("source_digest") != scope.get("source_digest")
            ):
                self._invalidate_source_record(record)
                continue
            expires = record.metadata.get("expires_at")
            if expires and _is_expired(expires, now):
                # M7：过期记录不返回，但置为 expired 保留审计，不物理删除。
                self.backend.update(record.id, status="expired")
                continue
            if not _scope_matches(record, scope, _scope_keys(kind, record.metadata)):
                continue
            picked.append(record)
            if len(picked) >= k:
                break
        return picked

    def invalidate_sources(
        self,
        *,
        scope: dict[str, Any],
        changed_paths: Sequence[str],
    ) -> list[str]:
        """Permanently retire file-bound facts after an observed source change."""
        paths = set(changed_paths)
        if not paths:
            return []
        project = str(scope["project"])
        records_by_status: list[list[MemoryRecord]] = []
        for status in ("active", "pending"):
            # Mem0 filters a single status server-side; combined statuses can truncate
            # before filtering and silently miss a candidate.
            records = self.backend.list(
                scope={"project": project},
                statuses=[status],
                limit=1001,
            )
            if len(records) == 1001:
                raise StoreError(
                    f"cannot safely scan more than 1000 {status} memories for source changes"
                )
            records_by_status.append(records)
        invalidated: list[str] = []
        for records in records_by_status:
            for record in records:
                stored = record.metadata.get("scope") or {}
                if (
                    record.kind == "fact"
                    and record.metadata.get("stability", "volatile") == "volatile"
                    and stored.get("source_path") in paths
                ):
                    self._invalidate_source_record(record)
                    invalidated.append(record.id)
        return invalidated

    def _invalidate_source_record(self, record: MemoryRecord) -> None:
        status = "rejected" if record.metadata.get("status") == "pending" else "superseded"
        if not self.backend.update(record.id, status=status):
            raise StoreError(f"cannot invalidate changed-source memory {record.id}")
        if not self.backend.update(record.id, metadata={"invalidated_by": "source_change"}):
            raise StoreError(f"cannot audit changed-source memory {record.id}")

    def activate(
        self,
        memory_id: str,
        *,
        evidence_ids: Sequence[str] | None = None,
    ) -> bool:
        """M3：gate 接受提交后把候选提升为 active，并绑定实际验收证据。"""
        pending = self.backend.list(statuses=["pending"], limit=1000)
        candidate = next((record for record in pending if record.id == memory_id), None)
        if candidate is None:
            return False
        subject = candidate.metadata.get("canonical_subject") or candidate.metadata.get(
            "subject"
        )
        previous = None
        if subject:
            project = str(candidate.metadata.get("scope", {}).get("project", ""))
            previous = self._find_active(
                project,
                lambda record: (
                    record.kind == candidate.kind
                    and (
                        record.metadata.get("canonical_subject")
                        or record.metadata.get("subject")
                    )
                    == subject
                ),
            )
            expected = candidate.metadata.get("supersedes")
            if (previous.id if previous is not None else None) != expected:
                return False  # a newer active value appeared after the candidate
        return self.backend.activate_pending(
            memory_id,
            supersedes_id=previous.id if previous is not None else None,
            evidence_ids=list(evidence_ids or ()),
        )

    def reject(self, memory_id: str) -> bool:
        """M3：验证失败或被拒时把候选标记为 rejected。"""
        return self.backend.update(memory_id, status="rejected")

    def pending_for_run(
        self,
        *,
        run_id: str,
        scope: dict[str, Any],
    ) -> list[MemoryRecord]:
        """Find durable candidates even when a checkpoint missed a tool result."""
        records = self.backend.list(
            scope={"project": str(scope["project"])},
            statuses=["pending"],
            limit=1000,
        )
        if len(records) == 1000:
            raise StoreError("cannot inspect all pending memories: scan truncated")
        return [record for record in records if record.metadata.get("run_id") == run_id]

    def reject_pending_for_run(
        self,
        *,
        run_id: str,
        scope: dict[str, Any],
    ) -> list[str]:
        """Settle only this project's candidates for an explicitly ended run."""
        rejected: list[str] = []
        for record in self.pending_for_run(run_id=run_id, scope=scope):
            if not self.reject(record.id):
                raise StoreError(f"cannot reject orphan memory candidate {record.id}")
            rejected.append(record.id)
        return rejected

    def archive_overflow(self, *, scope: dict[str, Any], limit: int) -> list[str]:
        """M8：容量淘汰，最久未用先归档；默认不自动调用，由调用方显式触发。

        设计 §十二 已结案"不加 `ACA_MEMORY_MAX_ACTIVE` 开关"，所以这里只提供显式
        方法，生产召回路径不会自动淘汰；`limit <= 0` 表示不限。
        """
        project = str((scope or {}).get("project") or "")
        if not project or limit <= 0:
            return []
        active = self.backend.list(scope={"project": project}, statuses=["active"], limit=1000)
        ordered = sorted(
            active,
            key=lambda record: (
                str(record.metadata.get("last_used_at") or ""),
                int(record.metadata.get("use_count", 0)),
                record.created_at,
            ),
        )
        archived: list[str] = []
        for record in ordered[: max(0, len(ordered) - limit)]:
            if self.backend.update(record.id, status="archived"):
                archived.append(record.id)
        return archived

    def forget(self, memory_id: str) -> bool:
        """M9：先置 deleted 保留审计，再物理删除，避免直接丢审计线索。"""
        if not self.backend.update(memory_id, status="deleted"):
            return False
        return self.backend.forget(memory_id)

    def forget_by_subject(self, *, scope: dict[str, Any], subject: str) -> list[str]:
        """遗忘某个 subject 的全部记录（含 superseded/expired/archived），而不只是 active。"""
        project = str((scope or {}).get("project") or "")
        if not project or not subject:
            return []
        records = self.backend.list(scope={"project": project}, limit=1000)
        forgotten: list[str] = []
        for record in records:
            if record.metadata.get("subject") == subject and self.forget(record.id):
                forgotten.append(record.id)
        return forgotten

    def orphans(self, *, scope: dict[str, Any], digest: str) -> int:
        """M9 孤儿检查：同一内容摘要仍有可召回记录的数量，遗忘后应为 0。"""
        project = str((scope or {}).get("project") or "")
        if not project:
            return 0
        records = self.backend.list(scope={"project": project}, limit=1000)
        return sum(
            1
            for record in records
            if record.metadata.get("content_hash") == digest
            and record.metadata.get("status") in {"active", "pending"}
        )

    def _find_active(self, project: str, predicate: Any) -> MemoryRecord | None:
        active = self.backend.list(scope={"project": project}, statuses=["active"], limit=1000)
        for record in active:
            if predicate(record):
                return record
        if len(active) == 1000:
            raise StoreError("cannot inspect all active memories: scan truncated")
        return None

    def _current_records(self, project: str) -> list[MemoryRecord]:
        records: list[MemoryRecord] = []
        for status in ("active", "pending"):
            current = self.backend.list(scope={"project": project}, statuses=[status], limit=1001)
            if len(current) == 1001:
                raise StoreError(f"cannot inspect more than 1000 {status} memories for Write Gate")
            records.extend(current)
        return records

    def current_records(self, project: str) -> list[MemoryRecord]:
        """为运行时 Resolver 提供与 Write Gate 完全相同的当前记录视图。"""
        return self._current_records(project)


def _legacy_resolution(kind: str, subject: str | None) -> SubjectResolution:
    if kind in {"preference", "project_config", "decision"}:
        if subject is None:
            return SubjectResolution("review", None, None, "canonical_subject_required")
        return SubjectResolution("resolved", "keyed", subject, "trusted_subject")
    if kind == "fact" and subject is not None:
        return SubjectResolution("resolved", "keyed", subject, "trusted_subject")
    if kind in {"fact", "lesson", "failure"}:
        return SubjectResolution("episodic", "episodic", None, "legacy_episodic")
    return SubjectResolution("reject", None, None, "unsupported_kind")
