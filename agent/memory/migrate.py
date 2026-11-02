"""批次 C：旧 mem0 / 显式 PG 数据的只读导出、对账与幂等迁移。

三条硬约束：

1. **只读旧库**：导出只调用旧后端的 `list()`，不调用 `update/forget/add`。
2. **不静默映射**：6 kind → 4 type 走 `facts.LEGACY_KIND_RULES`，无法证明的记录
   （`preference`、`fact`、`lesson`、`failure`，以及任何非 active 状态）以
   `needs_review` 导入；旧 `project=default`／空项目**不自动映射到当前项目**。
3. **幂等**：迁移 ID 由 `migrate|<source>|<legacy_id>` 的 sha256 决定，重跑时
   `remember_fact(memory_id=…)` 发现同 ID 同正文即按重放处理，不产生副本；正文不一致
   返回 `conflict`，绝不覆盖。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from agent.memory.backend import MemoryBackend
from agent.memory.facts import (
    FactStatus,
    FactType,
    MemoryFact,
    plan_legacy_migration,
)
from agent.memory.openviking_backend import (
    FactProposal,
    FactScope,
    OpenVikingMemoryBackend,
)

_EXCERPT_CHARS = 120
#: 旧库里语焉不详的项目标识：不能自动当成"当前项目"。
AMBIGUOUS_PROJECTS = frozenset({"", "default", "none", "unknown"})


@dataclass(frozen=True, slots=True)
class LegacyRecord:
    """旧库一条记录的非敏感快照（正文只用于迁移，不写进报告）。"""

    legacy_id: str
    legacy_kind: str
    legacy_status: str
    project: str
    source: str
    text: str
    subject: str | None = None
    created_at: str | None = None

    @property
    def text_digest(self) -> str:
        normalized = " ".join(self.text.split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @property
    def excerpt(self) -> str:
        cleaned = " ".join(self.text.split())
        return cleaned[:_EXCERPT_CHARS]


@dataclass(frozen=True, slots=True)
class ExportReport:
    source: str
    total: int
    by_kind: dict[str, int]
    by_status: dict[str, int]
    by_project: dict[str, int]
    records: tuple[LegacyRecord, ...]
    warnings: tuple[str, ...] = ()

    def digest_index(self) -> dict[str, str]:
        """legacy_id → 正文摘要，用于导入后逐条对账。"""
        return {record.legacy_id: record.text_digest for record in self.records}

    def summary(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "total": self.total,
            "by_kind": self.by_kind,
            "by_status": self.by_status,
            "by_project": self.by_project,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class MigrationPlan:
    legacy_id: str
    memory_id: str
    action: Literal["import", "tombstone", "skip"]
    fact_type: FactType | None
    fact_status: FactStatus | None
    requires_review: bool
    reason: str
    project: str

    @property
    def scope_identity(self) -> str:
        return self.project


@dataclass(slots=True)
class MigrationOutcome:
    imported: int = 0
    replayed: int = 0
    conflicts: list[str] = field(default_factory=list)
    failed: list[dict[str, str]] = field(default_factory=list)
    tombstones: int = 0
    skipped: int = 0


@dataclass(frozen=True, slots=True)
class MigrationReport:
    generated_at: str
    dry_run: bool
    export: ExportReport
    plans: tuple[MigrationPlan, ...]
    outcome: MigrationOutcome
    reconciliation: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "dry_run": self.dry_run,
            "target": "openviking",
            "export": self.export.summary(),
            "plans": {
                "import": sum(1 for plan in self.plans if plan.action == "import"),
                "tombstone": sum(1 for plan in self.plans if plan.action == "tombstone"),
                "skip": sum(1 for plan in self.plans if plan.action == "skip"),
                "needs_review": sum(1 for plan in self.plans if plan.requires_review),
            },
            "outcome": {
                "imported": self.outcome.imported,
                "replayed": self.outcome.replayed,
                "conflicts": list(self.outcome.conflicts),
                "failed": list(self.outcome.failed),
                "tombstones": self.outcome.tombstones,
                "skipped": self.outcome.skipped,
            },
            "reconciliation": self.reconciliation,
        }


# --- 只读导出 -------------------------------------------------------------
def export_legacy(backend: MemoryBackend, *, limit: int = 5_000) -> ExportReport:
    """从旧后端只读导出；不修改任何旧记录。"""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    records = backend.list(statuses=None, limit=limit)
    warnings: list[str] = []
    if len(records) >= limit:
        warnings.append(
            f"scan truncated at {limit} records; raise --limit before a real migration"
        )

    snapshot: list[LegacyRecord] = []
    by_kind: dict[str, int] = {}
    by_status: dict[str, int] = {}
    by_project: dict[str, int] = {}
    for record in records:
        metadata = record.metadata or {}
        scope = metadata.get("scope") or {}
        project = str(scope.get("project") or "")
        status = str(metadata.get("status") or "active")
        kind = str(record.kind or metadata.get("kind") or "unknown")
        created = metadata.get("created_at")
        snapshot.append(
            LegacyRecord(
                legacy_id=record.id,
                legacy_kind=kind,
                legacy_status=status,
                project=project,
                source=str(metadata.get("source") or "unknown"),
                text=record.text,
                subject=metadata.get("canonical_subject") or metadata.get("subject"),
                created_at=str(created) if created else None,
            )
        )
        by_kind[kind] = by_kind.get(kind, 0) + 1
        by_status[status] = by_status.get(status, 0) + 1
        by_project[project or "<empty>"] = by_project.get(project or "<empty>", 0) + 1

    return ExportReport(
        source=str(getattr(backend, "backend", "unknown")),
        total=len(snapshot),
        by_kind=by_kind,
        by_status=by_status,
        by_project=by_project,
        records=tuple(snapshot),
        warnings=tuple(warnings),
    )


# --- 计划 -----------------------------------------------------------------
def migration_id(source: str, legacy_id: str) -> str:
    digest = hashlib.sha256(f"migrate|{source}|{legacy_id}".encode()).hexdigest()
    return f"mem_{digest[:32]}"


def plan_migration(
    report: ExportReport,
    *,
    project_map: dict[str, str] | None = None,
    keep_ambiguous: bool = False,
) -> list[MigrationPlan]:
    """把每条旧记录映射成 import / tombstone / skip，并解释原因。"""
    mapping = dict(project_map or {})
    plans: list[MigrationPlan] = []
    for record in report.records:
        decision = plan_legacy_migration(
            legacy_kind=record.legacy_kind, legacy_status=record.legacy_status
        )
        project = mapping.get(record.project, record.project)
        memory_id = migration_id(report.source, record.legacy_id)
        if decision.action == "skip":
            plans.append(
                MigrationPlan(
                    record.legacy_id,
                    memory_id,
                    "skip",
                    decision.fact_type,
                    None,
                    True,
                    decision.reason,
                    project,
                )
            )
            continue
        if project.strip().lower() in AMBIGUOUS_PROJECTS and not keep_ambiguous:
            plans.append(
                MigrationPlan(
                    record.legacy_id,
                    memory_id,
                    "skip",
                    decision.fact_type,
                    None,
                    True,
                    "ambiguous_legacy_project_not_mapped_to_current",
                    project,
                )
            )
            continue
        plans.append(
            MigrationPlan(
                record.legacy_id,
                memory_id,
                decision.action,
                decision.fact_type,
                decision.fact_status,
                decision.requires_review,
                decision.reason,
                project,
            )
        )
    return plans


# --- 执行 -----------------------------------------------------------------
def apply_migration(
    store: OpenVikingMemoryBackend,
    report: ExportReport,
    plans: Sequence[MigrationPlan],
    *,
    dry_run: bool = False,
) -> MigrationOutcome:
    """按计划写入 OpenViking；`dry_run` 只做计划与对账，不写任何东西。"""
    records = {record.legacy_id: record for record in report.records}
    outcome = MigrationOutcome()
    imported_ids: list[str] = []
    # 迁移自己负责"同 ID + 正文摘要"的幂等；后端操作 ID 每次运行唯一，
    # 否则幂等操作表会把"外部改过正文"的重跑短路成 done。
    run_token = uuid.uuid4().hex[:12]

    for plan in plans:
        if plan.action == "skip":
            outcome.skipped += 1
            continue
        if plan.action == "tombstone":
            scope = FactScope.project(plan.project)
            if not dry_run:
                # 先登记 scope 映射再写墓碑：只有墓碑而没有映射时，恢复后的正文无法
                # 重建 URI，`replay_tombstones()` 就只能报 unresolved。
                store.state.remember_scope(
                    scope_id=scope.scope_id, identity=scope.identity
                )
                store.state.add_tombstone(
                    memory_id=plan.memory_id,
                    scope_id=scope.scope_id,
                    operation_id=f"migrate-tombstone:{plan.memory_id}",
                    version=None,
                )
            outcome.tombstones += 1
            continue

        record = records[plan.legacy_id]
        if dry_run:
            outcome.imported += 1
            imported_ids.append(plan.memory_id)
            continue

        scope = FactScope.project(plan.project)
        # 幂等靠"同 ID + 正文摘要"判定：已存在且一致就是重放，不重复写。
        existing = store.get_fact(plan.memory_id, scope=scope)
        if existing is not None and _digest(existing.content) == record.text_digest:
            outcome.replayed += 1
            imported_ids.append(plan.memory_id)
            continue
        result = store.remember_fact(
            FactProposal(
                description=_describe(record.text),
                content=record.text.strip(),
                fact_type=plan.fact_type or "project",
                source_kind=_source_kind(record.source),
                source_ref=f"migrate:{report.source}:{record.legacy_id}",
            ),
            scope=scope,
            operation_id=f"migrate:{plan.memory_id}:{run_token}",
            status=plan.fact_status or "needs_review",
            memory_id=plan.memory_id,
        )
        if result.status == "done":
            if result.replayed:
                outcome.replayed += 1
            else:
                outcome.imported += 1
            imported_ids.append(plan.memory_id)
            if plan.requires_review:
                store.state.remember_scope(
                    scope_id=scope.scope_id, identity=scope.identity
                )
        elif result.status == "conflict":
            outcome.conflicts.append(plan.memory_id)
        else:
            outcome.failed.append(
                {
                    "legacy_id": plan.legacy_id,
                    "memory_id": plan.memory_id,
                    "status": result.status,
                    "error_code": result.error_code or "",
                }
            )

    if dry_run:
        return outcome
    return outcome


def reconcile(
    store: OpenVikingMemoryBackend,
    report: ExportReport,
    plans: Sequence[MigrationPlan],
    *,
    sample_limit: int = 2_000,
) -> dict[str, Any]:
    """逐条回读对账：数量、正文摘要、scope 与状态。"""
    planned = [plan for plan in plans if plan.action == "import"]
    records = {record.legacy_id: record for record in report.records}
    mismatches: list[dict[str, str]] = []
    present = 0
    by_scope: dict[str, int] = {}
    for plan in planned[:sample_limit]:
        scope = FactScope.project(plan.project)
        fact = store.get_fact(plan.memory_id, scope=scope)
        if fact is None:
            mismatches.append(
                {"legacy_id": plan.legacy_id, "memory_id": plan.memory_id,
                 "issue": "missing_in_openviking"}
            )
            continue
        present += 1
        by_scope[scope.scope_id] = by_scope.get(scope.scope_id, 0) + 1
        if _digest(fact.content) != records[plan.legacy_id].text_digest:
            mismatches.append(
                {"legacy_id": plan.legacy_id, "memory_id": plan.memory_id,
                 "issue": "content_digest_mismatch"}
            )
        if fact.metadata.status != (plan.fact_status or "needs_review"):
            mismatches.append(
                {"legacy_id": plan.legacy_id, "memory_id": plan.memory_id,
                 "issue": f"status_mismatch:{fact.metadata.status}"}
            )
    return {
        "planned_imports": len(planned),
        "checked": min(len(planned), sample_limit),
        "present": present,
        "missing": sum(1 for item in mismatches if item["issue"] == "missing_in_openviking"),
        "mismatches": mismatches[:50],
        "mismatch_count": len(mismatches),
        "by_scope": by_scope,
    }


def build_report(
    *,
    export: ExportReport,
    plans: Sequence[MigrationPlan],
    outcome: MigrationOutcome,
    reconciliation: dict[str, Any],
    dry_run: bool,
) -> MigrationReport:
    return MigrationReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        dry_run=dry_run,
        export=export,
        plans=tuple(plans),
        outcome=outcome,
        reconciliation=reconciliation,
    )


def write_report(report: MigrationReport, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return target


def load_plans_from_dump(path: str | Path, *, source: str = "dump") -> ExportReport:
    """从离线 JSON 快照构造导出报告（用于无旧库环境的演练）。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = []
    for item in payload.get("records", []):
        text = str(item.get("text") or "")
        if not text.strip():
            continue
        records.append(
            LegacyRecord(
                legacy_id=str(item["legacy_id"]),
                legacy_kind=str(item.get("kind") or "fact"),
                legacy_status=str(item.get("status") or "active"),
                project=str((item.get("scope") or {}).get("project") or ""),
                source=str(item.get("source") or "unknown"),
                text=text,
                subject=item.get("subject"),
            )
        )
    return ExportReport(
        source=source,
        total=len(records),
        by_kind=_counts(record.legacy_kind for record in records),
        by_status=_counts(record.legacy_status for record in records),
        by_project=_counts(record.project or "<empty>" for record in records),
        records=tuple(records),
        warnings=("loaded from offline dump",),
    )


def dump_records(report: ExportReport, path: str | Path) -> Path:
    """只读快照（含正文），用于隔离环境演练；不要提交到仓库。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": report.source,
        "records": [
            {
                "legacy_id": record.legacy_id,
                "kind": record.legacy_kind,
                "status": record.legacy_status,
                "scope": {"project": record.project},
                "source": record.source,
                "text": record.text,
                "subject": record.subject,
            }
            for record in report.records
        ],
    }
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return target


# --- 辅助 -----------------------------------------------------------------
def _digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _describe(text: str) -> str:
    cleaned = " ".join(text.split())
    for separator in ("。", ". ", "\n"):
        head, sep, _ = cleaned.partition(separator)
        if sep and 4 <= len(head) <= 200:
            return head.strip()
    return cleaned[:200]


def _source_kind(source: str) -> str:
    return {
        "user": "user_message",
        "tool": "tool_observation",
        "verified-task": "tool_observation",
    }.get(source, "inference")


def _counts(values: Sequence[str] | Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return counts


__all__ = [
    "AMBIGUOUS_PROJECTS",
    "ExportReport",
    "LegacyRecord",
    "MigrationOutcome",
    "MigrationPlan",
    "MigrationReport",
    "apply_migration",
    "build_report",
    "dump_records",
    "export_legacy",
    "load_plans_from_dump",
    "migration_id",
    "plan_migration",
    "reconcile",
    "write_report",
]
_ = MemoryFact
