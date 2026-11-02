"""批次 C：删除与恢复边界、故障注入与回滚演练（mock 服务端行为）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from ov_fakes import FakeOpenViking, make_settings, make_store

from agent.memory.facts import parse_fact
from agent.memory.openviking_backend import FactProposal, FactScope
from agent.memory.openviking_client import OpenVikingError
from agent.memory.openviking_state import MemoryStateStore

PROJECT = "restore-project"


def _proposal(text: str) -> FactProposal:
    return FactProposal(
        description="恢复演练事实",
        content=text,
        fact_type="project",
        source_kind="user_message",
        source_ref="drill/step",
    )


@pytest.fixture
def fake() -> FakeOpenViking:
    return FakeOpenViking()


@pytest.fixture
def store(tmp_path: Path, fake: FakeOpenViking):
    return make_store(make_settings(tmp_path), fake)


def _scope() -> FactScope:
    return FactScope.project(PROJECT)


# --- 备份恢复：已删除的记忆不能复活 --------------------------------------
def test_restored_backup_is_filtered_by_tombstone(store, fake) -> None:
    scope = _scope()
    created = store.remember_fact(_proposal("恢复演练：这本该被删除。"), scope=scope)
    memory_id = created.memory_id or ""
    uri = scope.fact_uri(memory_id)
    original = fake.files[uri]

    removed = store.forget_fact(memory_id, scope=scope)
    assert removed.status == "done"
    assert uri not in fake.files

    # 模拟"旧备份被恢复"：正文回到同一 URI，墓碑仍在本地。
    fake.files[uri] = original

    assert store.get_fact(memory_id, scope=scope) is None
    assert [fact.id for fact in store.list_facts(scope=scope, limit=10)] == []
    assert store.recall_facts("恢复演练", scope=scope, k=4).facts == []


def test_replay_tombstones_removes_resurrected_body(store, fake) -> None:
    scope = _scope()
    created = store.remember_fact(_proposal("恢复演练：重放墓碑样本。"), scope=scope)
    memory_id = created.memory_id or ""
    uri = scope.fact_uri(memory_id)
    original = fake.files[uri]
    store.forget_fact(memory_id, scope=scope)
    fake.files[uri] = original  # 备份恢复

    report = store.replay_tombstones(scope=scope)

    assert report["checked"] == 1
    assert report["removed"] == [memory_id]
    assert uri not in fake.files
    assert store.get_fact(memory_id, scope=scope) is None


def test_replay_tombstones_is_noop_when_body_absent(store) -> None:
    scope = _scope()
    created = store.remember_fact(_proposal("恢复演练：干净删除。"), scope=scope)
    store.forget_fact(created.memory_id or "", scope=scope)

    report = store.replay_tombstones(scope=scope)

    assert report["removed"] == []


def test_replay_uses_registered_scope_mapping_for_other_projects(
    tmp_path: Path, fake: FakeOpenViking
) -> None:
    """墓碑只存 scope_id；重建 URI 必须靠 memory_scopes 映射，而不是当前配置。"""
    store = make_store(make_settings(tmp_path, project="other-project"), fake)
    migrated = FactScope.project("legacy-project")
    created = store.remember_fact(_proposal("恢复演练：其他项目的事实。"), scope=migrated)
    uri = migrated.fact_uri(created.memory_id or "")
    original = fake.files[uri]
    store.forget_fact(created.memory_id or "", scope=migrated)
    fake.files[uri] = original

    report = store.replay_tombstones()

    assert report["removed"] == [created.memory_id]
    assert uri not in fake.files


# --- 故障注入 -------------------------------------------------------------
def test_write_outage_is_retryable_and_never_reports_done(tmp_path: Path) -> None:
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    settings = make_settings(tmp_path)
    from agent.memory.openviking_backend import OpenVikingMemoryBackend
    from agent.memory.openviking_client import OpenVikingClient

    store = OpenVikingMemoryBackend(
        settings,
        client=OpenVikingClient(
            settings.openviking_url, transport=httpx.MockTransport(unreachable)
        ),
    )

    result = store.remember_fact(_proposal("故障注入：服务不可用。"), scope=_scope())

    assert result.status == "retryable"
    assert result.error_code
    assert not result.done


def test_recall_reports_unavailable_instead_of_empty(tmp_path: Path) -> None:
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    settings = make_settings(tmp_path)
    from agent.memory.openviking_backend import OpenVikingMemoryBackend
    from agent.memory.openviking_client import OpenVikingClient

    store = OpenVikingMemoryBackend(
        settings,
        client=OpenVikingClient(
            settings.openviking_url, transport=httpx.MockTransport(unreachable)
        ),
    )

    outcome = store.recall_facts("任意查询", scope=_scope(), k=4)

    assert outcome.status == "unavailable"
    assert outcome.facts == []


def test_index_failure_is_repaired_without_rewriting_body(store, fake) -> None:
    scope = _scope()
    fake.commit_then_timeout = True

    result = store.remember_fact(_proposal("故障注入：写入超时但已提交。"), scope=scope)

    assert result.status == "done"
    assert len(fake.write_calls) == 1  # 回读判定已提交，不重写
    assert fake.reindex_calls  # 针对 URI 触发索引修复


def test_partial_migration_state_can_be_resumed(store, fake) -> None:
    """中途失败后重跑：已完成的不重写，未完成的补齐。"""
    from agent.memory.migrate import (
        apply_migration,
        export_legacy,
        plan_migration,
    )
    from agent.types import MemoryRecord

    records = [
        MemoryRecord(
            id=f"legacy-{index}",
            kind="project_config",
            text=f"旧事实 {index}：本项目使用 pytest。",
            metadata={"status": "active", "scope": {"project": PROJECT}, "source": "user"},
        )
        for index in range(3)
    ]

    class Legacy:
        backend = "pg"

        def list(self, **_kwargs: Any) -> list[MemoryRecord]:
            return records

    report = export_legacy(Legacy())
    plans = plan_migration(report)
    first = apply_migration(store, report, plans)
    assert first.imported == 3

    # 模拟部分损坏：删掉其中一条正文（不写墓碑，等于"未完成的迁移"）。
    scope = _scope()
    dropped = plans[1].memory_id
    fake.files.pop(scope.fact_uri(dropped), None)

    second = apply_migration(store, report, plans)

    assert second.replayed == 2
    assert second.imported == 1
    assert scope.fact_uri(dropped) in fake.files


def test_tombstone_store_keeps_no_body(tmp_path: Path) -> None:
    state = MemoryStateStore(tmp_path / "state.sqlite3")
    state.add_tombstone(
        memory_id="mem_" + "a" * 32,
        scope_id="proj_" + "b" * 26,
        operation_id="op_1",
        version=4,
    )
    state.remember_scope(scope_id="proj_" + "b" * 26, identity="legacy-project")

    assert state.scope_identity("proj_" + "b" * 26) == "legacy-project"
    entries = state.tombstones()
    assert len(entries) == 1
    assert entries[0].version == 4
    # dump 只有路径与 ID，没有任何事实正文。
    assert set(state.dump()) == {"path", "tombstones"}


def test_backend_error_surfaces_client_error(tmp_path: Path) -> None:
    """服务端 4xx 不是"重试就好"：明确抛出带错误码的异常。"""
    from agent.memory.openviking_client import OpenVikingClient

    def bad_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400, json={"status": "error", "error": {"code": "INVALID_URI", "message": "bad"}}
        )

    client = OpenVikingClient(
        "http://ov.test", transport=httpx.MockTransport(bad_request)
    )
    with pytest.raises(OpenVikingError) as caught:
        client.read("viking://~/memories/aca/nope.md")

    assert caught.value.code == "INVALID_URI"
    assert caught.value.retryable is False


def test_fact_roundtrip_survives_delete_and_recreate_with_new_id(store, fake) -> None:
    """显式删除后同内容重新写入必须拿到新 ID，而不是覆盖旧墓碑。"""
    scope = _scope()
    first = store.remember_fact(_proposal("恢复演练：可重建的事实。"), scope=scope)
    store.forget_fact(first.memory_id or "", scope=scope)

    second = store.remember_fact(_proposal("恢复演练：可重建的事实。"), scope=scope)

    assert second.status == "done"
    assert second.memory_id != first.memory_id
    body = fake.files[scope.fact_uri(second.memory_id or "")]
    assert parse_fact(body, expected_uri=scope.fact_uri(second.memory_id or "")).content


# --- R1-3：replay 必须区分 removed / already_absent / unresolved ----------
def test_replay_reports_already_absent_for_clean_delete(store) -> None:
    """正文确实已删除时报告 already_absent，而不是假装"重放删除了一条"。"""
    scope = _scope()
    created = store.remember_fact(_proposal("恢复演练：干净删除。"), scope=scope)
    store.forget_fact(created.memory_id or "", scope=scope)

    result = store.replay_tombstones(scope=scope)

    assert result["removed"] == []
    assert result["already_absent"] == [created.memory_id]
    assert result["unresolved"] == []
    assert result["status"] == "done"


def test_replay_reports_unresolved_when_scope_mapping_missing(store) -> None:
    """墓碑没有 scope 映射时不能静默成功：必须报 unresolved 并让状态失败。"""
    memory_id = "mem_" + "9" * 32
    scope_id = "proj_" + "z" * 26
    store.state.add_tombstone(
        memory_id=memory_id,
        scope_id=scope_id,
        operation_id="op-unresolved",
        version=None,
    )

    result = store.replay_tombstones()

    assert result["removed"] == []
    assert result["unresolved"] == [
        {
            "memory_id": memory_id,
            "scope_id": scope_id,
            "reason": "scope_mapping_missing",
        }
    ]
    assert result["status"] == "failed"


def test_replay_is_idempotent_and_does_not_touch_other_scopes(store, fake) -> None:
    """重复 replay 幂等，且只处理本 scope 的墓碑。"""
    scope = _scope()
    mine = store.remember_fact(_proposal("恢复演练：本 scope。"), scope=scope)
    other = FactScope.project("other-project")
    theirs = store.remember_fact(_proposal("恢复演练：别的 scope。"), scope=other)
    mine_uri = scope.fact_uri(mine.memory_id or "")
    theirs_uri = other.fact_uri(theirs.memory_id or "")
    mine_body = fake.files[mine_uri]
    theirs_body = fake.files[theirs_uri]
    store.forget_fact(mine.memory_id or "", scope=scope)
    fake.files[mine_uri] = mine_body

    first = store.replay_tombstones(scope=scope)
    second = store.replay_tombstones(scope=scope)

    assert first["removed"] == [mine.memory_id]
    assert second["removed"] == []
    assert second["already_absent"] == [mine.memory_id]
    assert fake.files[theirs_uri] == theirs_body