"""记忆后端协议。

OpenViking 是默认的长期记忆后端，Mem0 与项目自带 pgvector 后端只作为旧数据只读导出和
回滚对照保留。治理规则（去重、作用域、生命周期）只依赖这份协议，不直接触达某个后端。
协议方法一律显式携带作用域与来源，避免调用方顺手写出一条没有归属的记忆。

四类 type / 三态 status 的新契约在 `agent.memory.facts` 与
`agent.memory.openviking_backend` 中：显式写入返回 `done/conflict/retryable/rejected`，
不再用 bool 表达“部分提交”。
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol, TypeAlias, cast, runtime_checkable

from agent.types import MemoryRecord

MemoryRecordList: TypeAlias = list[MemoryRecord]

VALID_KINDS = {
    "preference",
    "project_config",
    "decision",
    "fact",
    "lesson",
    "failure",
}
VALID_STATUSES = {
    "pending",
    "active",
    "superseded",
    "rejected",
    "expired",
    "archived",
    "deleted",
}
VALID_SOURCES = {"user", "tool", "verified-task"}
VALID_IDENTITY_MODES = {"keyed", "episodic"}
VALID_GATE_DECISIONS = {
    "admit",
    "duplicate",
    "supersede_pending",
    "review",
    "reject",
}
IDEMPOTENCY_BLOCKING_STATUSES = ("pending", "active", "superseded")

IdentityMode: TypeAlias = Literal["keyed", "episodic"]


@dataclass(frozen=True, slots=True)
class PreparedMemoryWrite:
    """两个持久化后端共享的、已经校验并规范化的写入信封。"""

    text: str
    kind: str
    scope: dict[str, Any]
    source: str
    subject: str | None
    status: str
    metadata: dict[str, Any]
    expires_at: datetime | None
    supersedes_id: str | None
    schema_version: str | None
    identity_mode: IdentityMode | None
    canonical_subject: str | None
    candidate_id: str | None
    idempotency_key: str | None
    evidence_event_ids: list[str]
    gate_decision: str | None
    gate_reasons: list[str]
    problem_signature: str | None
    action: str | None
    outcome: str | None
    environment: dict[str, str]

    @property
    def project(self) -> str:
        return str(self.scope["project"])


def content_hash(text: str) -> str:
    """同一作用域内的内容指纹；用于 M2 去重，不依赖后端自带的 hash 字段。"""
    normalized = " ".join((text or "").split())
    return "sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def prepare_memory_write(
    text: str,
    *,
    kind: str,
    scope: dict[str, Any] | None,
    source: str,
    subject: str | None,
    status: str,
    metadata: dict[str, Any] | None,
    expires_at: datetime | None,
    supersedes_id: str | None,
) -> PreparedMemoryWrite:
    """校验后端边界并把治理字段同步到统一 payload。"""
    if kind not in VALID_KINDS:
        raise ValueError(f"unknown memory kind: {kind!r}")
    if status not in VALID_STATUSES:
        raise ValueError(f"unknown memory status: {status!r}")
    if source not in VALID_SOURCES:
        raise ValueError(f"unknown memory source: {source!r}")

    write_scope = dict(scope or {})
    if not str(write_scope.get("project") or "").strip():
        raise ValueError("memory writes require a scope.project")

    raw = dict(metadata or {})
    schema_version = _optional_text(raw.get("schema_version"), "schema_version")
    identity_mode = _identity_mode(raw.get("identity_mode"))
    canonical_subject = _optional_text(
        raw.get("canonical_subject"), "canonical_subject"
    )
    candidate_id = _optional_text(raw.get("candidate_id"), "candidate_id")
    idempotency_key = _optional_text(raw.get("idempotency_key"), "idempotency_key")
    gate_decision = _optional_text(raw.get("gate_decision"), "gate_decision")
    if gate_decision is not None and gate_decision not in VALID_GATE_DECISIONS:
        raise ValueError(f"unknown gate_decision: {gate_decision!r}")
    if identity_mode == "keyed" and canonical_subject is None:
        raise ValueError("keyed memory writes require canonical_subject")
    if identity_mode == "episodic" and canonical_subject is not None:
        raise ValueError("episodic memory writes cannot set canonical_subject")
    if (candidate_id is None) != (idempotency_key is None):
        raise ValueError("candidate_id and idempotency_key must be supplied together")

    evidence_event_ids = _string_list(
        raw.get("evidence_event_ids", []), "evidence_event_ids"
    )
    gate_reasons = _string_list(raw.get("gate_reasons", []), "gate_reasons")
    environment = _string_mapping(raw.get("environment", {}), "environment")
    digest = content_hash(text)
    payload = {
        **raw,
        "scope": write_scope,
        "source": source,
        "content_hash": digest,
        "subject": subject,
        "status": status,
        "supersedes": supersedes_id,
    }
    return PreparedMemoryWrite(
        text=text,
        kind=kind,
        scope=write_scope,
        source=source,
        subject=subject,
        status=status,
        metadata=payload,
        expires_at=expires_at,
        supersedes_id=supersedes_id,
        schema_version=schema_version,
        identity_mode=identity_mode,
        canonical_subject=canonical_subject,
        candidate_id=candidate_id,
        idempotency_key=idempotency_key,
        evidence_event_ids=evidence_event_ids,
        gate_decision=gate_decision,
        gate_reasons=gate_reasons,
        problem_signature=_optional_text(raw.get("problem_signature"), "problem_signature"),
        action=_optional_text(raw.get("action"), "action"),
        outcome=_optional_text(raw.get("outcome"), "outcome"),
        environment=environment,
    )


def _optional_text(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _identity_mode(value: Any) -> IdentityMode | None:
    mode = _optional_text(value, "identity_mode")
    if mode is None:
        return None
    if mode not in VALID_IDENTITY_MODES:
        raise ValueError(f"unknown identity_mode: {mode!r}")
    return cast(IdentityMode, mode)


def _string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ValueError(f"{field} must be a list of non-empty strings")
    return list(value)


def _string_mapping(value: Any, field: str) -> dict[str, str]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not isinstance(item, str)
        for key, item in value.items()
    ):
        raise ValueError(f"{field} must be a string mapping")
    return dict(value)


@runtime_checkable
class MemoryBackend(Protocol):
    """记忆后端的公共契约：写入、列举、检索、更新、遗忘、统计。"""

    backend: str

    def add(
        self,
        text: str,
        *,
        kind: str = "lesson",
        scope: dict[str, Any] | None = None,
        source: str = "tool",
        subject: str | None = None,
        status: str = "active",
        metadata: dict[str, Any] | None = None,
        expires_at: datetime | None = None,
        supersedes_id: str | None = None,
    ) -> str: ...

    def list(
        self,
        *,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 20,
    ) -> MemoryRecordList: ...

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        kinds: Sequence[str] | None = None,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
    ) -> MemoryRecordList: ...

    def update(
        self,
        memory_id: str,
        *,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        text: str | None = None,
    ) -> bool: ...

    def activate_pending(
        self,
        memory_id: str,
        *,
        supersedes_id: str | None,
        evidence_ids: Sequence[str],
    ) -> bool: ...

    def forget(self, memory_id: str) -> bool: ...

    def stats(self) -> dict[str, Any]: ...
