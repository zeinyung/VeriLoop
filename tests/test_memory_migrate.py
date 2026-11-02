"""批次 C：旧库只读导出、6 kind→4 type 映射、幂等迁移与对账。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from ov_fakes import FakeOpenViking, make_settings, make_store

from agent.memory.facts import parse_fact
from agent.memory.migrate import (
    apply_migration,
    build_report,
    dump_records,
    export_legacy,
    load_plans_from_dump,
    migration_id,
    plan_migration,
    reconcile,
    write_report,
)
from agent.memory.openviking_backend import FactScope, OpenVikingMemoryBackend
from agent.types import MemoryRecord

PROJECT = "legacy-project"


class FakeLegacyBackend:
    """只读旧后端替身：记录被调用的方法，证明导出不写旧库。"""

    backend = "mem0"

    def __init__(self, records: list[MemoryRecord]) -> None:
        self._records = records
        self.calls: list[str] = []

    def list(
        self,
        *,
        scope: dict[str, Any] | None = None,
        statuses: Any = None,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        self.calls.append("list")
        return self._records[:limit]

    def search(self, *_args: Any, **_kwargs: Any) -> list[MemoryRecord]:  # pragma: no cover
        raise AssertionError("export must not search")

    def add(self, *_args: Any, **_kwargs: Any) -> str:  # pragma: no cover
        raise AssertionError("export must not write the legacy store")

    def update(self, *_args: Any, **_kwargs: Any) -> bool:  # pragma: no cover
        raise AssertionError("export must not write the legacy store")

    def forget(self, *_args: Any, **_kwargs: Any) -> bool:  # pragma: no cover
        raise AssertionError("export must not write the legacy store")

    def activate_pending(self, *_args: Any, **_kwargs: Any) -> bool:  # pragma: no cover
        raise AssertionError("export must not write the legacy store")

    def stats(self) -> dict[str, Any]:
        return {"backend": self.backend, "count": len(self._records)}


def _record(
    legacy_id: str,
    *,
    kind: str = "project_config",
    status: str = "active",
    project: str = PROJECT,
    text: str | None = None,
    source: str = "user",
) -> MemoryRecord:
    return MemoryRecord(
        id=legacy_id,
        kind=kind,
        text=text or f"旧事实 {legacy_id}：本项目使用 pytest。",
        metadata={
            "status": status,
            "scope": {"project": project},
            "source": source,
            "canonical_subject": "project.testing.framework",
        },
    )


@pytest.fixture
def fake() -> FakeOpenViking:
    return FakeOpenViking()


@pytest.fixture
def store(tmp_path: Path, fake: FakeOpenViking) -> OpenVikingMemoryBackend:
    return make_store(make_settings(tmp_path), fake)


def _export(records: list[MemoryRecord]):
    return export_legacy(FakeLegacyBackend(records))


# --- 只读导出 -------------------------------------------------------------
def test_export_is_read_only_and_reports_distribution() -> None:
    backend = FakeLegacyBackend(
        [
            _record("m1", kind="project_config"),
            _record("m2", kind="preference", status="pending"),
            _record("m3", kind="fact", project="default"),
        ]
    )
    report = export_legacy(backend)

    assert backend.calls == ["list"]
    assert report.total == 3
    assert report.by_kind == {"project_config": 1, "preference": 1, "fact": 1}
    assert report.by_status == {"active": 2, "pending": 1}
    assert report.by_project == {PROJECT: 2, "default": 1}
    # 报告里只有摘要，不落正文。
    summary = json.dumps(report.summary(), ensure_ascii=False)
    assert "旧事实 m1" not in summary


def test_export_warns_when_scan_is_truncated() -> None:
    report = export_legacy(FakeLegacyBackend([_record("m1")]), limit=1)

    assert report.warnings and "truncated" in report.warnings[0]


# --- 计划 -----------------------------------------------------------------
def test_plan_maps_kinds_and_statuses_explicitly() -> None:
    report = _export(
        [
            _record("cfg", kind="project_config", status="active"),
            _record("pref", kind="preference", status="active"),
            _record("les", kind="lesson", status="pending"),
            _record("gone", kind="fact", status="deleted"),
            _record("weird", kind="mystery", status="active"),
        ]
    )
    plans = {plan.legacy_id: plan for plan in plan_migration(report)}

    assert plans["cfg"].fact_type == "project"
    assert plans["cfg"].fact_status == "active"
    assert plans["cfg"].requires_review is False

    assert plans["pref"].fact_type == "user"
    assert plans["pref"].fact_status == "needs_review"  # 需语义复核
    assert plans["pref"].requires_review is True

    assert plans["les"].fact_status == "needs_review"  # 非 active 不自动激活
    assert plans["gone"].action == "tombstone"
    assert plans["weird"].action == "skip"


def test_default_project_is_not_mapped_to_current_project() -> None:
    report = _export([_record("m1", project="default")])
    plans = plan_migration(report)

    assert plans[0].action == "skip"
    assert plans[0].reason == "ambiguous_legacy_project_not_mapped_to_current"


def test_explicit_project_map_activates_ambiguous_project() -> None:
    report = _export([_record("m1", kind="project_config", project="default")])
    plans = plan_migration(report, project_map={"default": PROJECT})

    assert plans[0].action == "import"
    assert plans[0].project == PROJECT


def test_migration_id_is_stable_and_valid() -> None:
    first = migration_id("pg", "legacy-1")
    second = migration_id("pg", "legacy-1")

    assert first == second
    assert first.startswith("mem_")
    assert len(first) == 36


# --- 导入与幂等 -----------------------------------------------------------
def test_apply_is_idempotent_on_rerun(tmp_path: Path, store) -> None:
    report = _export(
        [
            _record("m1", kind="project_config"),
            _record("m2", kind="decision"),
        ]
    )
    plans = plan_migration(report)

    first = apply_migration(store, report, plans)
    second = apply_migration(store, report, plans)

    assert first.imported == 2
    assert second.imported == 0
    assert second.replayed == 2
    scope = FactScope.project(PROJECT)
    facts = store.list_facts(scope=scope, statuses=["active"], limit=10)
    assert len(facts) == 2
    assert {fact.id for fact in facts} == {plan.memory_id for plan in plans}


def test_dry_run_writes_nothing(tmp_path: Path, store, fake) -> None:
    report = _export([_record("m1")])
    plans = plan_migration(report)

    outcome = apply_migration(store, report, plans, dry_run=True)

    assert outcome.imported == 1
    assert not [uri for uri in fake.files if "/facts/" in uri]


def test_reconcile_reports_every_imported_fact(store) -> None:
    report = _export([_record("m1"), _record("m2", kind="decision")])
    plans = plan_migration(report)
    apply_migration(store, report, plans)

    result = reconcile(store, report, plans)

    assert result["planned_imports"] == 2
    assert result["present"] == 2
    assert result["mismatch_count"] == 0
    assert result["missing"] == 0


def test_conflicting_body_is_reported_not_overwritten(store, fake) -> None:
    report = _export([_record("m1")])
    plans = plan_migration(report)
    apply_migration(store, report, plans)

    # 有人把迁移 ID 对应的正文改成别的内容（模拟另一份写入）。
    scope = FactScope.project(PROJECT)
    uri = scope.fact_uri(plans[0].memory_id)
    fake.files[uri] = fake.files[uri].replace("pytest", "unittest")

    second = apply_migration(store, report, plans)

    assert second.imported == 0
    assert second.conflicts == [plans[0].memory_id]
    assert "unittest" in parse_fact(fake.files[uri], expected_uri=uri).content


def test_needs_review_imports_are_not_recallable(store) -> None:
    report = _export([_record("pref", kind="preference", status="active")])
    plans = plan_migration(report)
    apply_migration(store, report, plans)

    scope = FactScope.project(PROJECT)
    stored = store.get_fact(plans[0].memory_id, scope=scope)
    assert stored is not None
    assert stored.metadata.status == "needs_review"
    outcome = store.recall_facts("pytest", scope=scope, k=4)
    assert outcome.facts == []


def test_tombstoned_legacy_record_is_not_recreated(store, fake) -> None:
    report = _export([_record("gone", kind="fact", status="deleted")])
    plans = plan_migration(report)
    apply_migration(store, report, plans)
    apply_migration(store, report, plans)

    scope = FactScope.project(PROJECT)
    assert scope.fact_uri(plans[0].memory_id) not in fake.files
    assert store.state.is_tombstoned(plans[0].memory_id)


def test_report_contains_no_fact_bodies(tmp_path: Path, store) -> None:
    report = _export([_record("m1")])
    plans = plan_migration(report)
    outcome = apply_migration(store, report, plans)
    migration_report = build_report(
        export=report,
        plans=plans,
        outcome=outcome,
        reconciliation=reconcile(store, report, plans),
        dry_run=False,
    )

    path = write_report(migration_report, tmp_path / "migration.json")
    text = path.read_text(encoding="utf-8")

    assert "本项目使用 pytest" not in text
    assert '"imported": 1' in text


# --- 离线快照 -------------------------------------------------------------
def test_dump_roundtrip_can_drive_a_dry_run(tmp_path: Path, store) -> None:
    report = _export([_record("m1", kind="decision", project=PROJECT)])
    snapshot = dump_records(report, tmp_path / "legacy.json")

    reloaded = load_plans_from_dump(snapshot)
    plans = plan_migration(reloaded)
    outcome = apply_migration(store, reloaded, plans, dry_run=True)

    assert reloaded.total == 1
    assert plans[0].action == "import"
    assert outcome.imported == 1


# --- R1-3：deleted-only scope 的墓碑恢复 ----------------------------------
def test_deleted_only_scope_registers_scope_mapping(store) -> None:
    """只含 deleted 记录的旧项目也必须登记 scope 映射，否则恢复后无法重放墓碑。"""
    report = _export(
        [_record("gone", kind="fact", status="deleted", project="deleted-only")]
    )
    plans = plan_migration(report)
    outcome = apply_migration(store, report, plans)

    scope = FactScope.project("deleted-only")
    assert outcome.tombstones == 1
    assert store.state.scope_identity(scope.scope_id) == "deleted-only"
    assert store.state.is_tombstoned(plans[0].memory_id)


def test_deleted_only_scope_can_replay_restored_body(store, fake) -> None:
    """deleted-only scope 迁移后，模拟备份恢复再重放，正文必须被真正删除。"""
    report = _export(
        [_record("gone", kind="fact", status="deleted", project="deleted-only")]
    )
    plans = plan_migration(report)
    apply_migration(store, report, plans)
    scope = FactScope.project("deleted-only")
    uri = scope.fact_uri(plans[0].memory_id)

    fake.files[uri] = "---\nschema_version: 1\nid: x\n---\n恢复回来的正文\n"

    result = store.replay_tombstones()

    assert result["removed"] == [plans[0].memory_id]
    assert result["unresolved"] == []
    assert uri not in fake.files