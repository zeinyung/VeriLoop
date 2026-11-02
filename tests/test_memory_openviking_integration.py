"""OpenViking 真实服务集成测试（R2 契约验证）。

与 `tests/test_memory_openviking.py` 严格区分：那个文件用 mock HTTP 验证应用侧契约，
本文件打真实 OpenViking 服务，`pytestmark = integration`。只有本文件通过时，才能说
"真实 OpenViking 路径可用"。

所需环境变量（不要写进任何文件）：

    ACA_OPENVIKING_URL        服务地址（如 http://127.0.0.1:1933）
    ACA_OPENVIKING_API_KEY    用户级 key A
    ACA_OPENVIKING_API_KEY_B  用户级 key B（跨用户隔离用；缺失时只跳过该用例）

服务端固定版本：`ghcr.io/volcengine/openviking:v0.5.2.1`，
`memory.extraction_enabled=false`，使用用户级 key，不使用 root key。

每次运行生成唯一前缀 `r2-<timestamp>-<random>`，所有测试数据只在该前缀下创建，
并在用例结束时清理。
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agent.config import Settings
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.memory.capture import CandidateService, CapturePipeline
from agent.memory.facts import parse_fact
from agent.memory.inbox import MemoryInbox
from agent.memory.openviking_backend import (
    FactProposal,
    FactScope,
    OpenVikingMemoryBackend,
)
from agent.memory.openviking_client import OpenVikingClient
from agent.memory.trace import MemoryTrace
from agent.observability.events import EventBus, EventType
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace

pytestmark = pytest.mark.integration

_URL = os.environ.get("ACA_OPENVIKING_URL", "")
_KEY_A = os.environ.get("ACA_OPENVIKING_API_KEY", "")
_KEY_B = os.environ.get("ACA_OPENVIKING_API_KEY_B", "")

#: 本次运行的唯一前缀，避免与历史运行或真实数据互相污染。
RUN_PREFIX = f"r2-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"

requires_service = pytest.mark.skipif(
    not (_URL and _KEY_A),
    reason="set ACA_OPENVIKING_URL and ACA_OPENVIKING_API_KEY to run against a real server",
)
requires_two_users = pytest.mark.skipif(
    not (_URL and _KEY_A and _KEY_B),
    reason="set ACA_OPENVIKING_API_KEY_B to test cross-user isolation",
)


def _settings(
    tmp_path: Path, project: str, *, url: str | None = None, key: str | None = None
) -> Settings:
    return Settings(
        DEEPSEEK_API_KEY="",
        workspace_root=tmp_path / "ws",
        trace_dir=tmp_path / "traces",
        embedding_provider="hashing",
        embedding_dim=256,
        memory_backend="openviking",
        memory_project=project,
        openviking_url=url or _URL,
        openviking_api_key=key if key is not None else _KEY_A,
        memory_request_timeout_s=60.0,
        memory_state_path=tmp_path / f"state-{project}.sqlite3",
    )


def _store(
    tmp_path: Path, project: str, *, key: str | None = None, url: str | None = None
) -> OpenVikingMemoryBackend:
    settings = _settings(tmp_path, project, url=url, key=key)
    client = OpenVikingClient(
        settings.openviking_url,
        api_key=settings.openviking_api_key,
        timeout=60.0,
    )
    return OpenVikingMemoryBackend(settings, client=client)


def _raw_client(*, key: str | None = None) -> OpenVikingClient:
    return OpenVikingClient(_URL, api_key=key or _KEY_A, timeout=60.0)


def _proposal(text: str, *, description: str = "集成测试事实") -> FactProposal:
    return FactProposal(
        description=description,
        content=text,
        fact_type="project",
        source_kind="user_message",
        source_ref=f"{RUN_PREFIX}/step",
    )


def _cleanup(store: OpenVikingMemoryBackend, scope: FactScope) -> None:
    """删除本 scope 下所有事实与边车，避免把测试数据留在探针账户里。"""
    for status in ("active", "needs_review", "superseded"):
        for fact in store.list_facts(scope=scope, statuses=[status], limit=200):
            store.forget_fact(fact.id, scope=scope, operation_id=f"cleanup:{fact.id}")
    for entry in _safe_ls(store, scope.meta_root):
        try:
            store.client.rm(entry)
        except Exception:  # noqa: BLE001 - 清理失败不影响断言结论
            continue


def _safe_ls(store: OpenVikingMemoryBackend, uri: str) -> list[str]:
    try:
        return [entry.uri for entry in store.client.ls(uri, node_limit=500)]
    except Exception:  # noqa: BLE001 - 目录不存在等价于空
        return []


def _facts_root_uris(store: OpenVikingMemoryBackend, scope: FactScope) -> list[str]:
    return _safe_ls(store, scope.facts_root)


def _run_concurrently(workers: list[Any]) -> list[Any]:
    barrier = threading.Barrier(len(workers))
    results: list[Any] = [None] * len(workers)

    def wrap(index: int, work: Any) -> None:
        barrier.wait()
        results[index] = work()

    threads = [
        threading.Thread(target=wrap, args=(index, work), daemon=True)
        for index, work in enumerate(workers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    return results


@pytest.fixture
def project() -> str:
    """每个用例独立项目身份，全部落在本次运行的 `r2-` 前缀下。"""
    return f"{RUN_PREFIX}-{uuid.uuid4().hex[:6]}"


# --- 5.1 ADD 与定址回读 ---------------------------------------------------
@requires_service
def test_r2_add_and_read_back_at_original_uri(tmp_path: Path, project: str) -> None:
    store = _store(tmp_path, project)
    scope = store.scope_for({"project": project})
    try:
        created = store.remember_fact(
            _proposal(f"集成测试：ADD 定址回读 {RUN_PREFIX}。"),
            scope=scope,
            operation_id="op-r2-add",
        )
        assert created.status == "done", created.detail
        memory_id = created.memory_id or ""
        assert memory_id.startswith("mem_")

        uri = scope.fact_uri(memory_id)
        # 直接对真实服务按原 URI 回读，不用 search 命中代替。
        raw = _raw_client().read(uri)
        fact = parse_fact(raw, expected_uri=uri)
        assert fact.id == memory_id
        assert fact.metadata.scope_id == scope.scope_id
        assert fact.metadata.version == 1
        assert fact.metadata.status == "active"
        assert fact.schema_version == 1
        assert RUN_PREFIX in fact.content
    finally:
        _cleanup(store, scope)


# --- 5.2 UPDATE -----------------------------------------------------------
@requires_service
def test_r2_update_bumps_version_and_replaces_body(
    tmp_path: Path, project: str
) -> None:
    store = _store(tmp_path, project)
    scope = store.scope_for({"project": project})
    marker = f"{RUN_PREFIX}-update"
    try:
        created = store.remember_fact(
            _proposal(f"集成测试：更新前正文 {marker}。"), scope=scope
        )
        memory_id = created.memory_id or ""
        uri = scope.fact_uri(memory_id)

        revised = store.revise_fact(
            memory_id,
            expected_version=1,
            proposal=_proposal(f"集成测试：更新后正文 {marker}。"),
            scope=scope,
            operation_id="op-r2-update",
        )
        assert revised.status == "done", revised.detail
        assert revised.version == 2

        fact = parse_fact(_raw_client().read(uri), expected_uri=uri)
        assert fact.metadata.version == 2
        assert "更新后正文" in fact.content
        assert "更新前正文" not in fact.content

        active = store.list_facts(scope=scope, statuses=["active"], limit=10)
        assert [item.id for item in active] == [memory_id]
        assert "更新前正文" not in active[0].content
    finally:
        _cleanup(store, scope)


# --- 5.3 版本冲突 ---------------------------------------------------------
@requires_service
def test_r2_stale_version_conflict_keeps_body(tmp_path: Path, project: str) -> None:
    store = _store(tmp_path, project)
    scope = store.scope_for({"project": project})
    marker = f"{RUN_PREFIX}-conflict"
    try:
        created = store.remember_fact(
            _proposal(f"集成测试：冲突前正文 {marker}。"), scope=scope
        )
        memory_id = created.memory_id or ""
        uri = scope.fact_uri(memory_id)
        store.revise_fact(
            memory_id,
            expected_version=1,
            proposal=_proposal(f"集成测试：版本二正文 {marker}。"),
            scope=scope,
            operation_id="op-r2-conflict-v2",
        )

        stale = store.revise_fact(
            memory_id,
            expected_version=1,
            proposal=_proposal(f"集成测试：过期写入不该生效 {marker}。"),
            scope=scope,
            operation_id="op-r2-conflict-stale",
        )
        assert stale.status == "conflict"
        assert stale.error_code == "version_mismatch"

        fact = parse_fact(_raw_client().read(uri), expected_uri=uri)
        assert fact.metadata.version == 2
        assert "过期写入不该生效" not in fact.content
    finally:
        _cleanup(store, scope)


# --- 5.4 相同 operation 并发 ---------------------------------------------
@requires_service
def test_r2_concurrent_same_operation_single_fact(
    tmp_path: Path, project: str
) -> None:
    settings = _settings(tmp_path, project)
    store_a = OpenVikingMemoryBackend(
        settings, client=OpenVikingClient(_URL, api_key=_KEY_A, timeout=60.0)
    )
    store_b = OpenVikingMemoryBackend(
        settings, client=OpenVikingClient(_URL, api_key=_KEY_A, timeout=60.0)
    )
    scope = store_a.scope_for({"project": project})
    try:
        results = _run_concurrently(
            [
                lambda: store_a.remember_fact(
                    _proposal(f"集成测试：并发 operation {RUN_PREFIX}。"),
                    scope=scope,
                    operation_id="op-r2-concurrent",
                ),
                lambda: store_b.remember_fact(
                    _proposal(f"集成测试：并发 operation {RUN_PREFIX}。"),
                    scope=scope,
                    operation_id="op-r2-concurrent",
                ),
            ]
        )
        assert [result.status for result in results] == ["done", "done"]
        assert len({result.memory_id for result in results}) == 1
        assert any(result.replayed for result in results), "至少一次应体现 replay 语义"

        uris = _facts_root_uris(store_a, scope)
        assert len(uris) == 1
        fact = parse_fact(_raw_client().read(uris[0]), expected_uri=uris[0])
        assert fact.id == results[0].memory_id
        assert len(store_a.list_facts(scope=scope, statuses=["active"], limit=10)) == 1
    finally:
        _cleanup(store_a, scope)


# --- 5.5 retryable 恢复（第一次不可达） -----------------------------------
@requires_service
def test_r2_retryable_then_recover_with_same_id(
    tmp_path: Path, project: str
) -> None:
    marker = f"{RUN_PREFIX}-retry"
    unreachable = "http://127.0.0.1:1"
    bad_store = _store(tmp_path, project, url=unreachable)
    scope_bad = bad_store.scope_for({"project": project})
    try:
        first = bad_store.remember_fact(
            _proposal(f"集成测试：retryable 恢复 {marker}。"),
            scope=scope_bad,
            operation_id="op-r2-retryable",
        )
        assert first.status == "retryable", first.detail
        assert first.memory_id is not None

        # 同一 state 文件 + 同一 operation_id，换成真实 URL 恢复。
        good_store = _store(tmp_path, project)
        scope = good_store.scope_for({"project": project})
        second = good_store.remember_fact(
            _proposal(f"集成测试：retryable 恢复 {marker}。"),
            scope=scope,
            operation_id="op-r2-retryable",
        )
        assert second.status == "done", second.detail
        assert second.memory_id == first.memory_id

        uris = _facts_root_uris(good_store, scope)
        assert len(uris) == 1
        fact = parse_fact(_raw_client().read(uris[0]), expected_uri=uris[0])
        assert fact.id == first.memory_id
        assert marker in fact.content
    finally:
        _cleanup(_store(tmp_path, project), _store(tmp_path, project).scope_for(
            {"project": project}
        ))


# --- 5.6 candidate 审批边界 ----------------------------------------------
@requires_service
def test_r2_candidate_approval_boundary(tmp_path: Path, project: str) -> None:
    marker = f"{RUN_PREFIX}-candidate"
    store = _store(tmp_path, project)
    scope = store.scope_for({"project": project})
    bus = EventBus(f"{RUN_PREFIX}-run")
    ctx = ToolContext(
        workspace=Workspace(tmp_path / "ws"),
        settings=store.settings,
        run_id=f"{RUN_PREFIX}-run",
        memory=store,
        memory_project=project,
        events=bus,
    )
    bus.emit(
        EventType.TOOL_RESULT,
        call_id="call-r2",
        tool="run_command",
        ok=True,
        exit_code=0,
        preview="pytest passed",
    )
    inbox = MemoryInbox(store.settings.effective_memory_state_path)
    trace = MemoryTrace(store.settings.trace_dir, trace_id=f"{RUN_PREFIX}-run")
    response = LLMResponse(
        text=(
            '{"candidates":[{"type":"project","description":"集成测试候选",'
            f'"content":"集成测试：候选正文 {marker}。","why":null,"how_to_apply":null,'
            '"evidence_refs":["tool:call-r2"]}]}'
        )
    )
    pipeline = CapturePipeline(
        ScriptedClient(queue=[response]), ctx, bus, inbox, trace=trace
    )
    try:
        captured = pipeline.capture([])
        assert captured.status == "ok", captured.detail
        candidate_id = inbox.list_candidates()[0].candidate_id

        # 审批前：真实 OpenViking 里没有任何事实，recall 也召回不到。
        assert store.list_facts(scope=scope, statuses=["active"], limit=10) == []
        assert store.recall_facts(marker, scope=scope, k=4).facts == []
        assert _facts_root_uris(store, scope) == []

        approved = CandidateService(store, inbox, trace=trace).approve(
            candidate_id, scope=scope
        )
        assert approved.status == "done", approved.reason_code
        memory_id = approved.memory_id or ""

        record = inbox.get_candidate(candidate_id)
        assert record is not None
        assert record.status == "approved"
        assert record.memory_id == memory_id

        uri = scope.fact_uri(memory_id)
        fact = parse_fact(_raw_client().read(uri), expected_uri=uri)
        assert fact.metadata.status == "active"
        assert marker in fact.content
        recalled = store.recall_facts(marker, scope=scope, k=4)
        assert memory_id in [item.id for item in recalled.facts]
    finally:
        _cleanup(store, scope)


# --- 5.7 candidate 并发确认 ----------------------------------------------
@requires_service
def test_r2_concurrent_candidate_approval_single_fact(
    tmp_path: Path, project: str
) -> None:
    marker = f"{RUN_PREFIX}-concurrent-approve"
    settings = _settings(tmp_path, project)
    store_a = OpenVikingMemoryBackend(
        settings, client=OpenVikingClient(_URL, api_key=_KEY_A, timeout=60.0)
    )
    store_b = OpenVikingMemoryBackend(
        settings, client=OpenVikingClient(_URL, api_key=_KEY_A, timeout=60.0)
    )
    scope = store_a.scope_for({"project": project})
    bus = EventBus(f"{RUN_PREFIX}-approve-run")
    ctx = ToolContext(
        workspace=Workspace(tmp_path / "ws"),
        settings=settings,
        run_id=f"{RUN_PREFIX}-approve-run",
        memory=store_a,
        memory_project=project,
        events=bus,
    )
    bus.emit(
        EventType.TOOL_RESULT,
        call_id="call-r2b",
        tool="run_command",
        ok=True,
        exit_code=0,
        preview="pytest passed",
    )
    inbox_a = MemoryInbox(settings.effective_memory_state_path)
    inbox_b = MemoryInbox(settings.effective_memory_state_path)
    response = LLMResponse(
        text=(
            '{"candidates":[{"type":"project","description":"并发确认候选",'
            f'"content":"集成测试：并发确认正文 {marker}。","why":null,'
            '"how_to_apply":null,"evidence_refs":["tool:call-r2b"]}]}'
        )
    )
    pipeline = CapturePipeline(
        ScriptedClient(queue=[response]),
        ctx,
        bus,
        inbox_a,
        trace=MemoryTrace(settings.trace_dir, trace_id="r2-approve"),
    )
    try:
        pipeline.capture([])
        candidate_id = inbox_a.list_candidates()[0].candidate_id
        service_a = CandidateService(store_a, inbox_a)
        service_b = CandidateService(store_b, inbox_b)

        results = _run_concurrently(
            [
                lambda: service_a.approve(candidate_id, scope=scope),
                lambda: service_b.approve(candidate_id, scope=scope),
            ]
        )

        statuses = sorted(result.status for result in results)
        assert statuses == ["done", "noop"], statuses
        record = inbox_a.get_candidate(candidate_id)
        assert record is not None
        assert record.status == "approved"

        active = store_a.list_facts(scope=scope, statuses=["active"], limit=10)
        assert len(active) == 1
        assert record.memory_id == active[0].id
        assert len(_facts_root_uris(store_a, scope)) == 1
    finally:
        _cleanup(store_a, scope)


# --- 5.8 DELETE -----------------------------------------------------------
@requires_service
def test_r2_delete_filters_and_replay(tmp_path: Path, project: str) -> None:
    marker = f"{RUN_PREFIX}-delete"
    store = _store(tmp_path, project)
    scope = store.scope_for({"project": project})
    other_scope = store.scope_for({"project": f"{project}-other"})
    try:
        target = store.remember_fact(
            _proposal(f"集成测试：待删除正文 {marker}。"), scope=scope
        )
        bystander = store.remember_fact(
            _proposal(f"集成测试：别的 scope 正文 {marker}。"), scope=other_scope
        )
        memory_id = target.memory_id or ""
        uri = scope.fact_uri(memory_id)

        removed = store.forget_fact(memory_id, scope=scope, operation_id="op-r2-delete")
        assert removed.status == "done", removed.detail
        assert store.get_fact(memory_id, scope=scope) is None
        assert _raw_client().exists(uri) is False
        assert uri not in _facts_root_uris(store, scope)
        assert memory_id not in [
            item.id for item in store.list_facts(scope=scope, statuses=None, limit=50)
        ]
        assert memory_id not in [
            item.id for item in store.recall_facts(marker, scope=scope, k=5).facts
        ]
        assert store.state.is_tombstoned(memory_id)

        replay = store.forget_fact(memory_id, scope=scope, operation_id="op-r2-delete")
        assert replay.status == "done"
        assert replay.replayed is True

        # 不得牵连其它 scope。
        assert store.get_fact(bystander.memory_id or "", scope=other_scope) is not None
    finally:
        _cleanup(store, scope)
        _cleanup(store, other_scope)


# --- 5.9 双项目隔离（相似正文） ------------------------------------------
@requires_service
def test_r2_project_isolation_with_similar_text(
    tmp_path: Path, project: str
) -> None:
    store = _store(tmp_path, project)
    project_a = f"{project}-a"
    project_b = f"{project}-b"
    scope_a = store.scope_for({"project": project_a})
    scope_b = store.scope_for({"project": project_b})
    try:
        # 正文只差一个共用标记，避免"因为关键词不同而通过"。
        store.remember_fact(
            _proposal(f"集成测试：相同正文 {RUN_PREFIX}。"), scope=scope_a
        )
        store.remember_fact(
            _proposal(f"集成测试：相同正文 {RUN_PREFIX}。"), scope=scope_b
        )

        ids_a = {item.id for item in store.list_facts(scope=scope_a, limit=10)}
        ids_b = {item.id for item in store.list_facts(scope=scope_b, limit=10)}
        assert len(ids_a) == 1 and len(ids_b) == 1
        assert ids_a.isdisjoint(ids_b)

        # A 读不到 B 的 ID。
        for guess in ids_b:
            assert store.get_fact(guess, scope=scope_a) is None
        recalled_a = {item.id for item in store.recall_facts(
            f"相同正文 {RUN_PREFIX}", scope=scope_a, k=5
        ).facts}
        assert recalled_a == ids_a
        assert recalled_a.isdisjoint(ids_b)
    finally:
        _cleanup(store, scope_a)
        _cleanup(store, scope_b)


# --- 5.10 双用户隔离（相同 project 名 + 相似正文） -----------------------
@requires_two_users
def test_r2_user_isolation_with_similar_text(tmp_path: Path, project: str) -> None:
    store_a = _store(tmp_path, project, key=_KEY_A)
    store_b = _store(tmp_path, project, key=_KEY_B)
    scope = store_a.scope_for({"project": project})
    try:
        created_a = store_a.remember_fact(
            _proposal(f"集成测试：用户隔离正文 {RUN_PREFIX}。"), scope=scope
        )
        created_b = store_b.remember_fact(
            _proposal(f"集成测试：用户隔离正文 {RUN_PREFIX}。"), scope=scope
        )
        id_a = created_a.memory_id or ""
        id_b = created_b.memory_id or ""
        assert id_a != id_b

        # B 的用户根不同：同一 scope_id 也读不到 A 的正文。
        assert store_b.get_fact(id_a, scope=scope) is None
        assert store_a.get_fact(id_b, scope=scope) is None
        assert id_a not in {item.id for item in store_b.list_facts(scope=scope, limit=50)}
        assert id_b not in {item.id for item in store_a.list_facts(scope=scope, limit=50)}
        recalled_b = {item.id for item in store_b.recall_facts(
            f"用户隔离正文 {RUN_PREFIX}", scope=scope, k=5
        ).facts}
        assert id_a not in recalled_b
    finally:
        _cleanup(store_a, scope)
        _cleanup(store_b, scope)


# --- 并发 operation 的时间下界（避免误判为"没跑"） ----------------------
def test_r2_run_prefix_is_unique() -> None:
    """前缀必须唯一且可识别，便于审计与清理。"""
    assert RUN_PREFIX.startswith("r2-")
    assert len(RUN_PREFIX) > 20
    assert time.time() > 0


# --- R2-5（real）：recall 服务不可达不得伪装成空记忆 ----------------------
@requires_service
def test_r2_recall_unavailable_when_service_unreachable(
    tmp_path: Path, project: str
) -> None:
    unreachable = "http://127.0.0.1:1"
    store = _store(tmp_path, project, url=unreachable)
    scope = store.scope_for({"project": project})

    outcome = store.recall_facts("任意查询", scope=scope, k=4)

    assert outcome.status == "unavailable"
    assert outcome.facts == []
    assert outcome.detail


# --- R2-5（real）：写入不可达只返回 retryable ---------------------------
@requires_service
def test_r2_write_unreachable_is_retryable_not_done(
    tmp_path: Path, project: str
) -> None:
    unreachable = "http://127.0.0.1:1"
    store = _store(tmp_path, project, url=unreachable)
    scope = store.scope_for({"project": project})

    result = store.remember_fact(
        _proposal(f"集成测试：不可达写入 {RUN_PREFIX}。"),
        scope=scope,
        operation_id="op-r2-unreachable",
    )

    assert result.status == "retryable"
    assert not result.done
    assert result.error_code