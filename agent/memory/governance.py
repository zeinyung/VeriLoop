"""记忆治理层 M1–M6。

治理规则与后端无关：`MemoryBackend` 只负责存取，本项目自己的规则（必须带作用域、
同内容幂等、候选→激活、同 subject 覆盖、按 kind 分级召回、失败默认不召回）集中在
这里，Mem0 与 pg 两个后端共用同一套判定。

规则编号与设计文档一致：
- M1 写入必须带 `scope.project` 与合法 `source`，缺失直接拒绝。
- M2 同 `scope + content_hash` 已有 active → 返回原 id（幂等去重）。
- M3 `source=user` 的显式偏好直接 active；任务推导事实写 pending，由 gate 决定激活或拒绝。
- M4 同 `scope + kind + subject` 的新事实 → 新记录 active + supersedes 旧 id，旧记录 superseded。
- M5 召回只取 active，并按 kind 分级匹配作用域（preference 跨分支、lesson 绑 branch、
  fact 默认按 volatile 绑 `source_digest`）。
- M6 `failure` 默认不进常规召回，只有显式失败排查查询才返回。
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent.errors import StoreError
from agent.memory.backend import VALID_KINDS, VALID_SOURCES, MemoryBackend, content_hash
from agent.types import MemoryRecord

if TYPE_CHECKING:
    from agent.tools.registry import ToolContext

log = logging.getLogger(__name__)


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


def _scope_matches(
    record: MemoryRecord, scope: dict[str, Any], keys: Sequence[str]
) -> bool:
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
    """治理入口：所有写入与召回都先经过 M1–M6，再落到具体后端。"""

    def __init__(self, backend: MemoryBackend) -> None:
        self.backend = backend

    @property
    def backend_name(self) -> str:
        return getattr(self.backend, "backend", "unknown")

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
        """M1 校验 → M2 去重 → M4 覆盖 → 写候选/激活记录。"""
        if not (scope or {}).get("project"):
            raise ValueError("M1: memory writes require scope.project")
        if source not in VALID_SOURCES:
            raise ValueError(f"M1: source must be one of {sorted(VALID_SOURCES)}")
        kind = kind if kind in VALID_KINDS else "lesson"
        project = str(scope["project"])
        subject = subject.strip() if subject else None
        digest = content_hash(text)
        payload = dict(metadata or {})
        if kind == "fact":
            # M5：fact 默认保守按 volatile 处理；volatile 必须绑来源文件摘要。
            declared = stability or str(payload.get("stability", "volatile"))
            if declared not in {"stable", "volatile"}:
                raise ValueError("stability must be 'stable' or 'volatile'")
            if declared == "volatile" and not scope.get("source_digest"):
                raise ValueError(
                    "volatile facts require scope.source_digest; "
                    "mark the fact stable only if it does not depend on file contents"
                )
            payload["stability"] = declared
        elif stability is not None:
            raise ValueError("stability only applies to facts")

        duplicate = self._find_active(project, lambda record: (
            record.metadata.get("content_hash") == digest
            and _scope_matches(record, {"project": project}, ("project",))
            and (kind != "preference" or (
                record.kind == kind
                and record.metadata.get("subject") == subject
                and (source != "user" or record.metadata.get("source") == "user")
            ))
        ))
        if duplicate is not None:
            return duplicate.id

        supersedes = None
        if subject:
            previous = self._find_active(project, lambda record: (
                record.kind == kind
                and record.metadata.get("subject") == subject
                and _scope_matches(record, {"project": project}, ("project",))
            ))
            if previous is not None:
                supersedes = previous.id

        replaced_ids = [supersedes] if supersedes is not None else []
        if kind == "preference" and source == "user":
            old_tool = self._find_active(project, lambda record: (
                record.metadata.get("content_hash") == digest
                and record.metadata.get("source") != "user"
            ))
            if old_tool is not None and old_tool.id not in replaced_ids:
                replaced_ids.append(old_tool.id)
                supersedes = supersedes or old_tool.id

        if status is not None:
            record_status = status
        elif source == "tool" and run_id:
            record_status = "pending"
        elif supersedes is not None:
            # M4：覆盖旧事实的新记录必须是可召回的 active，而不是候选。
            record_status = "active"
        else:
            # M3：显式偏好直接生效，任务推导事实先写候选。
            record_status = "active" if source == "user" else "pending"

        if evidence_ids is not None:
            payload["evidence_ids"] = list(evidence_ids)
        if run_id:
            payload["run_id"] = run_id
        if expires_at is not None:
            # M7：过期时间同时写进 payload，治理层召回时按它过滤并保留审计。
            payload["expires_at"] = expires_at.astimezone(UTC).isoformat(timespec="seconds")
        memory_id = self.backend.add(
            text,
            kind=kind,
            scope=dict(scope),
            source=source,
            subject=subject,
            status=record_status,
            metadata=payload,
            expires_at=expires_at,
            supersedes_id=supersedes,
        )
        if record_status == "active":
            for old_id in replaced_ids:
                self.backend.update(old_id, status="superseded")
        return memory_id

    def active_user_preference(self, *, scope: dict[str, Any], subject: str) -> bool:
        """Conservatively detect an explicit preference before tool execution."""
        return self.active_user_preference_id(scope=scope, subject=subject) is not None

    def active_user_preference_id(self, *, scope: dict[str, Any], subject: str) -> str | None:
        """Return the sole active user preference for a subject, or fail closed."""
        records = self.backend.list(
            scope={"project": str(scope["project"])}, statuses=["active"], limit=1000,
        )
        if len(records) == 1000:
            raise StoreError("cannot classify preference override: active memory scan truncated")
        matches = [record.id for record in records
                   if record.kind == "preference"
                   and record.metadata.get("source") == "user"
                   and record.metadata.get("subject") == subject]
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
        self, *, scope: dict[str, Any], changed_paths: Sequence[str],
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
                scope={"project": project}, statuses=[status], limit=1001,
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
        self, memory_id: str, *, evidence_ids: Sequence[str] | None = None,
    ) -> bool:
        """M3：gate 接受提交后把候选提升为 active，并绑定实际验收证据。"""
        pending = self.backend.list(statuses=["pending"], limit=1000)
        candidate = next((record for record in pending if record.id == memory_id), None)
        if candidate is None:
            return False
        subject = candidate.metadata.get("subject")
        previous = None
        if subject:
            project = str(candidate.metadata.get("scope", {}).get("project", ""))
            previous = self._find_active(project, lambda record: (
                record.kind == candidate.kind
                and record.metadata.get("subject") == subject
            ))
            if previous is not None and previous.id != candidate.metadata.get("supersedes"):
                return False  # a newer active value appeared after the candidate
        metadata = {"evidence_ids": list(evidence_ids)} if evidence_ids is not None else None
        if not self.backend.update(memory_id, status="active", metadata=metadata):
            return False
        if previous is not None and not self.backend.update(previous.id, status="superseded"):
            self.backend.update(memory_id, status="pending")
            raise StoreError(f"cannot supersede active memory {previous.id}")
        return True

    def reject(self, memory_id: str) -> bool:
        """M3：验证失败或被拒时把候选标记为 rejected。"""
        return self.backend.update(memory_id, status="rejected")

    def pending_for_run(
        self, *, run_id: str, scope: dict[str, Any],
    ) -> list[MemoryRecord]:
        """Find durable candidates even when a checkpoint missed a tool result."""
        records = self.backend.list(
            scope={"project": str(scope["project"])}, statuses=["pending"], limit=1000,
        )
        if len(records) == 1000:
            raise StoreError("cannot inspect all pending memories: scan truncated")
        return [record for record in records
                if record.metadata.get("run_id") == run_id]

    def reject_pending_for_run(
        self, *, run_id: str, scope: dict[str, Any],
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
        active = self.backend.list(
            scope={"project": project}, statuses=["active"], limit=1000
        )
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
        active = self.backend.list(
            scope={"project": project}, statuses=["active"], limit=1000
        )
        for record in active:
            if predicate(record):
                return record
        if len(active) == 1000:
            raise StoreError("cannot inspect all active memories: scan truncated")
        return None
