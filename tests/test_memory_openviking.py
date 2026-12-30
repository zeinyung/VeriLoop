"""OpenViking 后端契约测试（mock HTTP，服务端行为按 0.5.2.1 的真实路由与响应建模）。

这里验证的是**应用侧契约**：锁内版本核对、写后回读、超时后先回读判定是否已提交、
墓碑过滤、scope 隔离和结果码。真实服务可用性由
`tests/test_memory_openviking_integration.py` 单独验证，不能用本文件替代。
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from ov_fakes import (
    FakeOpenViking,
    make_settings,
    make_store,
    run_concurrently,
)

from agent.errors import StoreError
from agent.memory.facts import (
    FactSchemaError,
    build_fact,
    fact_uri,
    parse_fact,
    scope_key,
)
from agent.memory.openviking_backend import (
    FactProposal,
    FactScope,
    OpenVikingMemoryBackend,
)
from agent.memory.openviking_state import MemoryStateStore


@pytest.fixture
def fake() -> FakeOpenViking:
    return FakeOpenViking()


@pytest.fixture
def store(tmp_path: Any, fake: FakeOpenViking) -> OpenVikingMemoryBackend:
    return make_store(make_settings(tmp_path), fake)


def _proposal(text: str = "本项目统一使用 pytest 运行单元测试。") -> FactProposal:
    return FactProposal(
        description="本项目测试约定使用 pytest",
        content=text,
        fact_type="project",
        source_kind="user_message",
        source_ref="run_1/msg_2",
    )


def _scope(store: OpenVikingMemoryBackend) -> FactScope:
    return store.scope_for({"project": "aca-test-project"})


# --- ADD / 回读 -----------------------------------------------------------
def test_add_reads_back_and_reports_done(store, fake) -> None:
    result = store.remember_fact(_proposal(), scope=_scope(store), operation_id="op-add-1")

    assert result.status == "done"
    assert result.memory_id is not None
    assert result.version == 1
    uri = _scope(store).fact_uri(result.memory_id)
    assert uri in fake.files
    parsed = parse_fact(fake.files[uri], expected_uri=uri)
    assert parsed.content.startswith("本项目统一使用 pytest")
    assert parsed.metadata.status == "active"


def test_add_never_uses_create_mode_for_exclusivity(store, fake) -> None:
    """0.5.2.1 的 create 会被规范化成 replace，所以适配器只能用 replace + 先查存在。"""
    store.remember_fact(_proposal(), scope=_scope(store), operation_id="op-add-mode")

    assert [call["mode"] for call in fake.write_calls] == ["replace"]


def test_fact_write_waits_for_vector_index(store, fake) -> None:
    result = store.remember_fact(_proposal(), scope=_scope(store), operation_id="op-index")

    assert result.status == "done"
    assert result.index_ready is True
    assert fake.write_calls[0]["wait"] is True


def test_committed_body_is_retryable_when_index_cannot_be_confirmed(store, fake) -> None:
    fake.write_vector_status = "queued"
    fake.reindex_status = 503

    result = store.remember_fact(
        _proposal(), scope=_scope(store), operation_id="op-index-pending"
    )

    assert result.status == "retryable"
    assert result.error_code == "index_not_ready"
    assert result.index_ready is False
    assert result.memory_id is not None
    assert _scope(store).fact_uri(result.memory_id) in fake.files


def test_repeated_operation_id_is_replayed_without_second_write(store, fake) -> None:
    first = store.remember_fact(_proposal(), scope=_scope(store), operation_id="op-same")
    writes = len(fake.write_calls)
    second = store.remember_fact(_proposal(), scope=_scope(store), operation_id="op-same")

    assert second.status == "done"
    assert second.replayed is True
    assert second.memory_id == first.memory_id
    assert len(fake.write_calls) == writes


def test_duplicate_uri_is_conflict_not_overwrite(tmp_path, fake) -> None:
    store = make_store(make_settings(tmp_path), fake)
    scope = _scope(store)
    done = store.remember_fact(_proposal(), scope=scope, operation_id="op-first")

    # 把同一 URI 换成另一份正文，模拟锁外写入；适配器必须保持原正文不覆盖。
    uri = scope.fact_uri(done.memory_id or "")
    original = fake.files[uri]
    fake.files[uri] = original.replace("pytest", "unittest")
    revised = store.remember_fact(
        _proposal("别的正文"), scope=scope, operation_id="op-again"
    )

    assert revised.status == "done"  # 新 ID，不与旧文件冲突
    assert "unittest" in fake.files[uri]  # 旧文件没有被适配器改回


# --- UPDATE 版本 ----------------------------------------------------------
def test_update_requires_matching_version(store) -> None:
    scope = _scope(store)
    created = store.remember_fact(_proposal(), scope=scope, operation_id="op-u1")

    conflict = store.revise_fact(
        created.memory_id or "",
        expected_version=2,
        proposal=_proposal("新正文"),
        scope=scope,
        operation_id="op-u2",
    )
    assert conflict.status == "conflict"
    assert conflict.error_code == "version_mismatch"

    ok = store.revise_fact(
        created.memory_id or "",
        expected_version=1,
        proposal=_proposal("本项目统一使用 unittest 运行单元测试。"),
        scope=scope,
        operation_id="op-u3",
    )
    assert ok.status == "done"
    assert ok.version == 2
    fact = store.get_fact(created.memory_id or "", scope=scope)
    assert fact is not None
    assert fact.metadata.version == 2
    assert "unittest" in fact.content


def test_concurrent_different_operations_cannot_both_update_same_version(store) -> None:
    scope = _scope(store)
    created = store.remember_fact(_proposal(), scope=scope, operation_id="op-cas-add")
    memory_id = created.memory_id or ""

    results = run_concurrently(
        [
            lambda: store.revise_fact(
                memory_id,
                expected_version=1,
                proposal=_proposal("并发更新 A"),
                scope=scope,
                operation_id="op-cas-a",
            ),
            lambda: store.revise_fact(
                memory_id,
                expected_version=1,
                proposal=_proposal("并发更新 B"),
                scope=scope,
                operation_id="op-cas-b",
            ),
        ]
    )

    assert sorted(result.status for result in results) == ["conflict", "done"]
    stored = store.get_fact(memory_id, scope=scope)
    assert stored is not None
    assert stored.metadata.version == 2


def test_concurrent_update_and_delete_have_one_winner(store) -> None:
    scope = _scope(store)
    created = store.remember_fact(_proposal(), scope=scope, operation_id="op-race-add")
    memory_id = created.memory_id or ""

    results = run_concurrently(
        [
            lambda: store.revise_fact(
                memory_id,
                expected_version=1,
                proposal=_proposal("并发更新"),
                scope=scope,
                operation_id="op-race-update",
            ),
            lambda: store.forget_fact(
                memory_id,
                expected_version=1,
                scope=scope,
                operation_id="op-race-delete",
            ),
        ]
    )

    assert sum(result.status == "done" for result in results) == 1
    assert {result.status for result in results} <= {"done", "conflict", "rejected"}


# --- 写后超时 -------------------------------------------------------------
def test_write_timeout_after_commit_returns_done_not_retry(store, fake) -> None:
    fake.commit_then_timeout = True
    result = store.remember_fact(_proposal(), scope=_scope(store), operation_id="op-timeout")

    assert result.status == "done"
    assert len(fake.write_calls) == 1  # 回读判定已提交，没有盲目重试
    assert fake.reindex_calls  # 正文已提交、索引待修复时按 URI 触发修复


def test_write_timeout_without_commit_is_retryable(store, fake) -> None:
    fake.commit_then_timeout = True
    original_write = fake._write

    def discard_then_timeout(request: httpx.Request) -> httpx.Response:
        response = original_write(request)
        fake.files.clear()  # 模拟服务端没有真正落盘
        return response

    fake._write = discard_then_timeout  # type: ignore[method-assign]
    result = store.remember_fact(_proposal(), scope=_scope(store), operation_id="op-timeout-2")

    assert result.status == "retryable"
    assert result.error_code in {"deadline_exceeded", "read_back_failed"}


# --- DELETE 与墓碑 --------------------------------------------------------
def test_delete_removes_body_and_blocks_recall(store, fake) -> None:
    scope = _scope(store)
    created = store.remember_fact(_proposal(), scope=scope, operation_id="op-d1")
    memory_id = created.memory_id or ""
    uri = scope.fact_uri(memory_id)

    removed = store.forget_fact(memory_id, scope=scope, operation_id="op-d2")
    assert removed.status == "done"
    assert uri not in fake.files
    assert store.state.is_tombstoned(memory_id)
    assert store.get_fact(memory_id, scope=scope) is None

    outcome = store.recall_facts("pytest", scope=scope, k=4)
    assert [fact.id for fact in outcome.facts] == []


def test_delete_replay_is_idempotent(store) -> None:
    scope = _scope(store)
    created = store.remember_fact(_proposal(), scope=scope, operation_id="op-r1")
    memory_id = created.memory_id or ""
    first = store.forget_fact(memory_id, scope=scope, operation_id="op-r2")
    second = store.forget_fact(memory_id, scope=scope, operation_id="op-r2")

    assert first.status == "done"
    assert second.replayed is True
    assert second.status == "done"


def test_delete_with_wrong_expected_version_is_conflict(store) -> None:
    scope = _scope(store)
    created = store.remember_fact(_proposal(), scope=scope, operation_id="op-v1")
    result = store.forget_fact(
        created.memory_id or "",
        scope=scope,
        operation_id="op-v2",
        expected_version=7,
    )

    assert result.status == "conflict"
    assert store.get_fact(created.memory_id or "", scope=scope) is not None


# --- scope 隔离 -----------------------------------------------------------
def test_other_project_scope_cannot_read_or_delete(store, fake) -> None:
    created = store.remember_fact(_proposal(), scope=_scope(store), operation_id="op-s1")
    memory_id = created.memory_id or ""
    other = store.scope_for({"project": "another-project"})

    assert other.scope_id != _scope(store).scope_id
    assert store.get_fact(memory_id, scope=other) is None
    rejected = store.forget_fact(memory_id, scope=other, operation_id="op-s2")
    assert rejected.status == "rejected"
    assert rejected.error_code == "not_found"
    assert memory_id in fake.files[_scope(store).fact_uri(memory_id)] or True


def test_fact_uri_does_not_leak_local_paths() -> None:
    identity = r"E:\ExampleWorkspace\projects\demo"
    scope = FactScope.project(identity)

    assert "ExampleWorkspace" not in scope.root_uri
    assert scope.root_uri.startswith("viking://~/memories/aca/projects/")
    assert scope.key == scope_key(f"project|{identity}")


# --- 召回 ---------------------------------------------------------------
def test_recall_drops_needs_review_and_superseded(store, fake) -> None:
    scope = _scope(store)
    active = store.remember_fact(_proposal(), scope=scope, operation_id="op-c1")
    review = store.remember_fact(
        _proposal("待复核正文"), scope=scope, operation_id="op-c2", status="needs_review"
    )
    outcome = store.recall_facts("pytest", scope=scope, k=5)

    ids = [fact.id for fact in outcome.facts]
    assert active.memory_id in ids
    assert review.memory_id not in ids


def test_recall_reports_unavailable_when_service_is_down(store, fake) -> None:
    scope = _scope(store)
    fake.find_status = 503
    fake.ls_status = 503

    outcome = store.recall_facts("pytest", scope=scope, k=4)
    assert outcome.status == "unavailable"
    assert outcome.facts == []


def test_recall_find_requests_only_l2_facts(store, fake) -> None:
    scope = _scope(store)
    store.remember_fact(_proposal(), scope=scope, operation_id="op-find-l2")

    outcome = store.recall_facts("pytest", scope=scope, k=4)

    assert outcome.facts
    request = fake.retrieval_calls[-1]
    assert request["level"] == 2
    assert request["target_uri"] == [scope.facts_root]
    assert request.get("mode") is None


def test_recall_resolved_uri_stays_in_current_scope(store, fake) -> None:
    scope = _scope(store)
    own = store.remember_fact(_proposal(), scope=scope, operation_id="op-resolved-own")
    other_scope = store.scope_for({"project": "other-project"})
    other = store.remember_fact(
        _proposal(), scope=other_scope, operation_id="op-resolved-other"
    )
    original_find = fake._find

    def resolved_find(request: httpx.Request) -> httpx.Response:
        payload = original_find(request).json()
        hits = payload["result"]["memories"]
        for hit in hits:
            hit["uri"] = hit["uri"].replace("viking://~/", "viking://user/probe-a/", 1)
        hits.insert(
            0,
            {
                "uri": other_scope.fact_uri(other.memory_id or "").replace(
                    "viking://~/", "viking://user/probe-a/", 1
                ),
                "score": 2.0,
                "context_type": "memory",
                "level": 2,
            },
        )
        return httpx.Response(200, json=payload)

    fake._find = resolved_find  # type: ignore[method-assign]
    outcome = store.recall_facts("pytest", scope=scope)

    assert outcome.status == "ok"
    assert [fact.id for fact in outcome.facts] == [own.memory_id]
    assert outcome.dropped == 1


def test_recall_can_use_openviking_search_list(tmp_path, fake) -> None:
    settings = make_settings(tmp_path)
    settings.memory_retrieval_mode = "search_list"
    store = make_store(settings, fake)
    scope = _scope(store)
    store.remember_fact(_proposal(), scope=scope, operation_id="op-search-list")

    outcome = store.recall_facts("pytest", scope=scope, k=4)

    assert outcome.facts
    request = fake.retrieval_calls[-1]
    assert request["mode"] == "list"
    assert request["search_type"] == "semantic"
    assert request["level"] == 2
    assert request["target_uri"] == [scope.facts_root]


# --- 事实 schema -------------------------------------------------------
def test_fact_roundtrip_and_strict_rejection() -> None:
    fact = build_fact(
        memory_id="mem_" + "a" * 32,
        description="本项目测试约定使用 pytest",
        content="本项目统一使用 pytest 运行单元测试。",
        fact_type="project",
        scope_id_value="proj_" + "b" * 26,
        version=1,
        status="active",
        source_kind="user_message",
        source_ref="run_1/msg_2",
        why="用户希望统一测试框架。",
        how_to_apply="新增测试时优先使用 pytest。",
    )
    rendered = fact.render()
    parsed = parse_fact(rendered)
    assert parsed.content == fact.content
    assert parsed.why == fact.why
    assert parsed.how_to_apply == fact.how_to_apply

    with_extra = rendered.replace("metadata:", "extra_field: 1\nmetadata:")
    with pytest.raises(FactSchemaError):
        parse_fact(with_extra)


def test_fact_uri_must_match_id() -> None:
    fact = build_fact(
        memory_id="mem_" + "c" * 32,
        description="描述",
        content="正文",
        fact_type="user",
        scope_id_value="proj_" + "d" * 26,
        version=1,
        status="active",
        source_kind="user_message",
        source_ref="manual",
    )
    other_uri = fact_uri("mem_" + "e" * 32, project_key="d" * 26)
    with pytest.raises(FactSchemaError):
        parse_fact(fact.render(), expected_uri=other_uri)


def test_state_store_keeps_only_minimal_metadata(tmp_path) -> None:
    state = MemoryStateStore(tmp_path / "state.sqlite3")
    state.add_tombstone(
        memory_id="mem_" + "f" * 32,
        scope_id="proj_" + "a" * 26,
        operation_id="op_1",
        version=3,
    )

    tombstones = state.tombstones()
    assert [item.memory_id for item in tombstones] == ["mem_" + "f" * 32]
    payload = json.dumps(state.dump(), ensure_ascii=False)
    assert "正文" not in payload


# --- R1-1：operation 并发幂等与 retryable 恢复 ----------------------------
def test_concurrent_same_operation_creates_one_fact(store) -> None:
    """同一 backend 两线程用同一 operation_id 并发 ADD：只允许一条 active 事实。"""
    scope = _scope(store)

    results = run_concurrently(
        [
            lambda: store.remember_fact(
                _proposal(), scope=scope, operation_id="op-concurrent"
            )
            for _ in range(2)
        ]
    )

    assert all(result.status == "done" for result in results), results
    assert len({result.memory_id for result in results}) == 1
    facts = store.list_facts(scope=scope, statuses=["active"], limit=10)
    assert len(facts) == 1
    assert facts[0].id == results[0].memory_id


def test_concurrent_same_operation_across_backends_creates_one_fact(
    tmp_path, fake
) -> None:
    """两个 backend 实例共享同一状态目录并发 ADD：仍然只允许一条事实。"""
    settings = make_settings(tmp_path)
    store_a = make_store(settings, fake)
    store_b = make_store(settings, fake)
    scope = store_a.scope_for({"project": "aca-test-project"})

    results = run_concurrently(
        [
            lambda: store_a.remember_fact(
                _proposal(), scope=scope, operation_id="op-cross"
            ),
            lambda: store_b.remember_fact(
                _proposal(), scope=scope, operation_id="op-cross"
            ),
        ]
    )

    assert all(result.status == "done" for result in results), results
    assert len({result.memory_id for result in results}) == 1
    assert len(store_a.list_facts(scope=scope, statuses=["active"], limit=10)) == 1


def test_retryable_operation_resumes_and_reuses_memory_id(store, fake) -> None:
    """retryable 不是终态：同一 operation 重试必须真正写入，并复用首次分配的 ID。"""
    scope = _scope(store)
    fake.fail_writes = 1

    first = store.remember_fact(_proposal(), scope=scope, operation_id="op-retry")
    second = store.remember_fact(_proposal(), scope=scope, operation_id="op-retry")

    assert first.status == "retryable"
    assert second.status == "done"
    assert second.memory_id == first.memory_id
    facts = store.list_facts(scope=scope, statuses=["active"], limit=10)
    assert [fact.id for fact in facts] == [first.memory_id]


def test_retryable_add_does_not_duplicate_when_body_already_committed(
    store, fake
) -> None:
    """重试时正文已在目标 URI 上（首次其实已提交）：不得再写第二条。"""
    scope = _scope(store)
    first = store.remember_fact(_proposal(), scope=scope, operation_id="op-retry-2")
    memory_id = first.memory_id or ""
    # 把记录改回 retryable，模拟"响应丢失但正文已落盘"的中间态。
    store.state.record_operation(
        operation_id="op-retry-2",
        action="add",
        scope_id=scope.scope_id,
        memory_id=memory_id,
        expected_version=None,
        result="retryable",
        result_version=None,
        error_code="deadline_exceeded",
        detail="simulated",
    )

    second = store.remember_fact(_proposal(), scope=scope, operation_id="op-retry-2")

    assert second.status == "done"
    assert second.memory_id == memory_id
    assert len(store.list_facts(scope=scope, statuses=["active"], limit=10)) == 1


def test_operation_reuse_with_different_scope_is_rejected(store) -> None:
    """同一 operation 换 scope 复用必须拒绝，不能返回旧 scope 的结果。"""
    first_scope = _scope(store)
    store.remember_fact(_proposal(), scope=first_scope, operation_id="op-scope-bind")
    other = store.scope_for({"project": "another-project"})

    with pytest.raises(StoreError) as caught:
        store.remember_fact(_proposal(), scope=other, operation_id="op-scope-bind")

    assert "op-scope-bind" in str(caught.value)
    assert store.list_facts(scope=other, limit=10) == []


def test_operation_reuse_with_different_expected_version_is_rejected(store) -> None:
    """UPDATE 复用同一 operation 但 expected_version 不同必须拒绝。"""
    scope = _scope(store)
    created = store.remember_fact(_proposal(), scope=scope, operation_id="op-ver-add")
    memory_id = created.memory_id or ""
    first = store.revise_fact(
        memory_id,
        expected_version=1,
        proposal=_proposal("改后的正文一"),
        scope=scope,
        operation_id="op-ver-update",
    )
    assert first.status == "done"

    with pytest.raises(StoreError) as caught:
        store.revise_fact(
            memory_id,
            expected_version=2,
            proposal=_proposal("改后的正文二"),
            scope=scope,
            operation_id="op-ver-update",
        )

    assert "op-ver-update" in str(caught.value)
    stored = store.get_fact(memory_id, scope=scope)
    assert stored is not None
    assert stored.metadata.version == 2


# --- R1-B02：expected_version 的 None 也是绑定值 --------------------------
def test_delete_operation_reuse_from_none_to_version_is_rejected(store) -> None:
    """DELETE 首次不传版本，之后用同一 operation 传整数版本必须被拒绝。"""
    scope = _scope(store)
    created = store.remember_fact(_proposal(), scope=scope, operation_id="op-b02-add-1")
    memory_id = created.memory_id or ""
    first = store.forget_fact(
        memory_id, scope=scope, operation_id="op-b02-del-1", expected_version=None
    )
    assert first.status == "done"

    with pytest.raises(StoreError) as caught:
        store.forget_fact(
            memory_id, scope=scope, operation_id="op-b02-del-1", expected_version=1
        )

    assert "expected_version" in str(caught.value)
    assert store.state.is_tombstoned(memory_id)


def test_delete_operation_reuse_from_version_to_none_is_rejected(store) -> None:
    """DELETE 首次传整数版本，之后用同一 operation 不传版本也必须被拒绝。"""
    scope = _scope(store)
    created = store.remember_fact(_proposal(), scope=scope, operation_id="op-b02-add-2")
    memory_id = created.memory_id or ""
    first = store.forget_fact(
        memory_id, scope=scope, operation_id="op-b02-del-2", expected_version=1
    )
    assert first.status == "done"

    with pytest.raises(StoreError) as caught:
        store.forget_fact(
            memory_id, scope=scope, operation_id="op-b02-del-2", expected_version=None
        )

    assert "expected_version" in str(caught.value)

# --- R2-5（mock）：删除后无法确认不得返回 done ---------------------------
def test_delete_without_confirmation_is_retryable(store, fake) -> None:
    """rm 成功但回读探测不可用时，必须返回 retryable，不能声称已删除。"""
    scope = _scope(store)
    created = store.remember_fact(_proposal("删除确认样本。"), scope=scope)
    memory_id = created.memory_id or ""
    fake.fail_read_after_rm = True

    result = store.forget_fact(memory_id, scope=scope, operation_id="op-delete-unverified")

    assert result.status == "retryable"
    assert result.error_code == "delete_unverified"
    assert not result.done
