"""P3-1 记忆治理基础验收：MemoryBackend 协议 + PgMemoryBackend + 治理列。

真实 PG 不可达时整文件跳过；`ACA_REQUIRE_POSTGRES=1` 时不可达直接报错，
不允许把跳过当成通过。治理规则 M1–M6 的逻辑测试在其后的治理单元追加。
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

import pytest

from agent.config import Settings
from agent.memory import db
from agent.memory.backend import MemoryBackend
from agent.memory.embeddings import HashingEmbedder, build_embedder
from agent.memory.governance import MemoryGovernance
from agent.memory.manual import add_user_memory, browse_user_memory
from agent.memory.mem0_backend import Mem0Backend
from agent.memory.pg_backend import PgMemoryBackend
from agent.memory.store import build_memory_store, source_digest

DIM = 256
URL = os.environ.get(
    "ACA_TEST_DATABASE_URL", "postgresql://aca:aca@localhost:5433/aca_test"
)
# 这些测试会清空表；必须显式使用测试库，避免清空业务记忆。
if not urlsplit(URL).path.rstrip("/").endswith("_test"):
    raise pytest.UsageError("ACA_TEST_DATABASE_URL 必须指向以 _test 结尾的独立测试数据库")

AVAILABLE = db.is_available(URL)
if os.environ.get("ACA_REQUIRE_POSTGRES") == "1" and not AVAILABLE:
    raise pytest.UsageError("记忆治理测试数据库不可访问；本次要求真实执行，不允许跳过")

requires_pg = pytest.mark.skipif(
    not AVAILABLE, reason="pgvector 测试库不可访问；请创建 aca_test 并启动 PostgreSQL"
)


@pytest.fixture(scope="module")
def migrated() -> str:
    db.migrate(URL, DIM)
    return URL


@pytest.fixture
def clean(migrated: str) -> str:
    with db.connect(migrated) as conn:
        conn.execute("TRUNCATE memories CASCADE")
    return migrated


def backend(clean: str) -> PgMemoryBackend:
    return PgMemoryBackend(clean, HashingEmbedder(DIM))


@requires_pg
def test_pg_backend_satisfies_memory_backend_protocol(clean: str) -> None:
    assert isinstance(backend(clean), MemoryBackend)


@requires_pg
def test_pg_backend_scope_isolates_projects(clean: str) -> None:
    store = backend(clean)
    first = store.add(
        "project A runs pytest",
        kind="fact",
        scope={"project": "a"},
        source="user",
        metadata={"schema_version": "1"},
    )
    second = store.add(
        "project B runs unittest",
        kind="fact",
        scope={"project": "b"},
        source="user",
        metadata={"schema_version": "1"},
    )
    assert [record.id for record in store.list(scope={"project": "a"})] == [first]
    assert [record.id for record in store.search("pytest", scope={"project": "b"})] == [
        second
    ]
    assert store.stats()["count"] == 2


@requires_pg
def test_pg_backend_status_filter_hides_superseded(clean: str) -> None:
    store = backend(clean)
    memory_id = store.add(
        "temporary fact", kind="fact", scope={"project": "a"}, source="tool"
    )
    assert store.update(memory_id, status="superseded") is True
    assert store.list(statuses=["active"]) == []
    assert [record.id for record in store.list(statuses=["superseded"])] == [memory_id]
    assert [record.id for record in store.list()] == [memory_id]


@requires_pg
def test_pg_backend_forget_removes_record(clean: str) -> None:
    store = backend(clean)
    memory_id = store.add(
        "forget me", kind="lesson", scope={"project": "a"}, source="tool"
    )
    assert store.forget(memory_id) is True
    assert store.list() == []
    assert store.forget(memory_id) is False


@requires_pg
def test_pg_migration_adds_governance_columns(clean: str) -> None:
    with db.connect(clean) as conn:
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'memories'"
        ).fetchall()
    columns = {row[0] for row in rows}
    assert {
        "scope",
        "status",
        "source",
        "content_hash",
        "subject",
        "supersedes_id",
        "expires_at",
        "schema_version",
        "identity_mode",
        "canonical_subject",
        "candidate_id",
        "idempotency_key",
        "evidence_event_ids",
        "gate_decision",
        "gate_reasons",
        "problem_signature",
        "action",
        "outcome",
        "environment",
    } <= columns


# ---------------------------------------------------------------- mem0 后端 --
# 这些用例需要真实 TEI（本地 embedding 容器）与独立测试库；不可达时跳过，
# ACA_REQUIRE_MEM0=1 时不可达直接失败，不把跳过当成通过。

MEM0_URL = os.environ.get(
    "ACA_MEM0_TEST_DATABASE_URL", "postgresql://aca:aca@localhost:5434/aca_mem0_test"
)
MEM0_ADMIN_URL = MEM0_URL.rsplit("/", 1)[0] + "/postgres"
TEI_URL = os.environ.get("ACA_TEST_TEI_URL", "http://localhost:8081/v1")
TEI_MODEL = os.environ.get("ACA_TEST_TEI_MODEL", "bge-large-zh-v1.5")
TEI_DIM = 1024
if not urlsplit(MEM0_URL).path.rstrip("/").endswith("_test"):
    raise pytest.UsageError("ACA_MEM0_TEST_DATABASE_URL 必须指向以 _test 结尾的独立测试库")

# Mem0 内部的 OpenAI 兼容客户端会读环境代理；localhost 必须绕过系统代理。
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
os.environ.setdefault("no_proxy", "localhost,127.0.0.1")


def _tei_available() -> bool:
    import httpx

    try:
        response = httpx.post(
            f"{TEI_URL}/embeddings",
            json={"input": "ping", "model": TEI_MODEL},
            timeout=10.0,
            trust_env=False,
        )
    except httpx.HTTPError:
        return False
    return response.status_code == 200


MEM0_AVAILABLE = db.is_available(MEM0_ADMIN_URL) and _tei_available()
if os.environ.get("ACA_REQUIRE_MEM0") == "1" and not MEM0_AVAILABLE:
    raise pytest.UsageError(
        "mem0 后端测试需要可达的测试库与 TEI；本次要求真实执行，不允许跳过"
    )


def _mem0_settings() -> Settings:
    return Settings(
        DEEPSEEK_API_KEY="",
        database_url="postgresql://nobody@127.0.0.1:1/none",
        memory_backend="mem0",
        mem0_database_url=MEM0_URL,
        mem0_collection="memories",
        embedding_provider="tei",
        embedding_base_url=TEI_URL,
        embedding_model=TEI_MODEL,
        embedding_dim=TEI_DIM,
    )


@pytest.fixture(scope="module")
def mem0_backend() -> Mem0Backend:
    if not MEM0_AVAILABLE:
        pytest.skip("mem0 测试库或 TEI 不可达；请先启动验证容器与 embedding 容器")
    settings = _mem0_settings()
    return Mem0Backend(settings, build_embedder(settings))


@pytest.fixture
def empty_mem0(mem0_backend: Mem0Backend) -> Mem0Backend:
    with db.connect(MEM0_URL) as conn:
        conn.execute("TRUNCATE memories")
    return mem0_backend


@pytest.mark.skipif(not MEM0_AVAILABLE, reason="mem0 测试库或 TEI 不可达")
def test_mem0_backend_satisfies_memory_backend_protocol(
    empty_mem0: Mem0Backend,
) -> None:
    assert empty_mem0.backend == "mem0"
    assert isinstance(empty_mem0, MemoryBackend)


@pytest.mark.skipif(not MEM0_AVAILABLE, reason="mem0 测试库或 TEI 不可达")
def test_mem0_backend_scope_isolates_projects(empty_mem0: Mem0Backend) -> None:
    first = empty_mem0.add(
        "project A runs pytest",
        kind="fact",
        scope={"project": "a"},
        source="user",
        metadata={"schema_version": "1"},
    )
    second = empty_mem0.add(
        "project B runs unittest",
        kind="fact",
        scope={"project": "b"},
        source="user",
        metadata={"schema_version": "1"},
    )
    assert [record.id for record in empty_mem0.list(scope={"project": "a"})] == [first]
    found = empty_mem0.search("pytest", scope={"project": "b"})
    assert [record.id for record in found] == [second]
    assert empty_mem0.stats()["count"] == 2


@pytest.mark.skipif(not MEM0_AVAILABLE, reason="mem0 测试库或 TEI 不可达")
def test_mem0_backend_status_update_and_forget(empty_mem0: Mem0Backend) -> None:
    memory_id = empty_mem0.add(
        "temporary fact", kind="fact", scope={"project": "a"}, source="tool"
    )
    assert empty_mem0.update(memory_id, status="superseded") is True
    assert empty_mem0.list(statuses=["active"]) == []
    assert [record.id for record in empty_mem0.list(statuses=["superseded"])] == [
        memory_id
    ]
    assert empty_mem0.forget(memory_id) is True
    assert empty_mem0.list() == []


@pytest.mark.skipif(not MEM0_AVAILABLE, reason="mem0 测试库或 TEI 不可达")
def test_mem0_database_keeps_mem0_tables_separate(empty_mem0: Mem0Backend) -> None:
    with db.connect(MEM0_URL) as conn:
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'memories'"
        ).fetchall()
    columns = {row[0] for row in rows}
    assert {"id", "vector", "payload"} <= columns
    assert "embedding" not in columns


# ------------------------------------------- MEM-WRITE-006 后端写入契约 --


class _FakeMem0:
    """只模拟本项目使用的 Mem0 SDK 表面，不复制后端治理逻辑。"""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    def add(self, messages: list[dict[str, str]], **options: Any) -> dict[str, Any]:
        memory_id = f"fake-{len(self.rows) + 1}"
        self.rows[memory_id] = {
            "id": memory_id,
            "memory": messages[0]["content"],
            "metadata": dict(options["metadata"]),
            "user_id": options["user_id"],
            "agent_id": options["agent_id"],
            "created_at": "2026-01-01T00:00:00+00:00",
        }
        return {"results": [{"id": memory_id}]}

    def get_all(
        self, *, filters: dict[str, object] | None, top_k: int
    ) -> dict[str, Any]:
        rows = [row for row in self.rows.values() if self._matches(row, filters or {})]
        return {"results": rows[:top_k]}

    def search(
        self, query: str, *, filters: dict[str, object] | None, top_k: int
    ) -> dict[str, Any]:
        del query
        result = self.get_all(filters=filters, top_k=top_k)
        for row in result["results"]:
            row["score"] = 1.0
        return result

    def update(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        row = self.rows[memory_id]
        if text is not None:
            row["memory"] = text
        if metadata:
            row["metadata"] = {**dict(row["metadata"]), **metadata}

    def delete(self, memory_id: str) -> None:
        del self.rows[memory_id]

    @staticmethod
    def _matches(row: dict[str, Any], filters: dict[str, object]) -> bool:
        metadata = dict(row["metadata"])
        return all(row.get(key, metadata.get(key)) == value for key, value in filters.items())


def _fake_mem0_backend() -> Mem0Backend:
    store = object.__new__(Mem0Backend)
    store.collection = "fake"
    store.agent_id = "aca"
    store._memory = _FakeMem0()
    return store


@pytest.fixture(params=["fake-mem0", "pg", "mem0"])
def write_contract_backend(request: pytest.FixtureRequest) -> Mem0Backend | PgMemoryBackend:
    if request.param == "fake-mem0":
        return _fake_mem0_backend()
    if request.param == "pg":
        if not AVAILABLE:
            pytest.skip("pgvector 测试库不可访问；请创建 aca_test 并启动 PostgreSQL")
        return backend(request.getfixturevalue("clean"))
    if not MEM0_AVAILABLE:
        pytest.skip("mem0 测试库或 TEI 不可达；请先启动验证容器与 embedding 容器")
    return request.getfixturevalue("empty_mem0")


def _governed_metadata(candidate_id: str = "candidate-1") -> dict[str, object]:
    return {
        "schema_version": "1",
        "identity_mode": "episodic",
        "canonical_subject": None,
        "candidate_id": candidate_id,
        "idempotency_key": f"idem-{candidate_id}",
        "evidence_event_ids": ["event-1"],
        "gate_decision": "admit",
        "gate_reasons": ["new_episodic_record"],
        "problem_signature": "pytest-import-error",
        "action": "set PYTHONPATH",
        "outcome": "tests pass",
        "environment": {"platform": "windows"},
    }


def test_write_backend_contract_rejects_unknown_kind(
    write_contract_backend: Mem0Backend | PgMemoryBackend,
) -> None:
    with pytest.raises(ValueError, match="unknown memory kind"):
        write_contract_backend.add(
            "unknown kinds must not be downcast",
            kind="invented",
            scope={"project": "contract"},
        )
    assert write_contract_backend.stats()["count"] == 0


def test_write_backend_contract_supports_all_declared_kinds(
    write_contract_backend: Mem0Backend | PgMemoryBackend,
) -> None:
    kinds = ["preference", "project_config", "decision", "fact", "lesson", "failure"]
    for kind in kinds:
        write_contract_backend.add(
            f"contract record for {kind}",
            kind=kind,
            scope={"project": "contract"},
            source="user",
        )
    assert {record.kind for record in write_contract_backend.list(limit=20)} == set(kinds)


def test_write_backend_contract_persists_fields_and_is_idempotent(
    write_contract_backend: Mem0Backend | PgMemoryBackend,
) -> None:
    metadata = _governed_metadata()
    first = write_contract_backend.add(
        "setting PYTHONPATH resolved the pytest import error",
        kind="lesson",
        scope={"project": "contract"},
        source="tool",
        status="pending",
        metadata=metadata,
    )
    replay = write_contract_backend.add(
        "setting PYTHONPATH resolved the pytest import error",
        kind="lesson",
        scope={"project": "contract"},
        source="tool",
        status="pending",
        metadata=metadata,
    )

    assert replay == first
    assert write_contract_backend.stats()["count"] == 1
    record = write_contract_backend.list(scope={"project": "contract"})[0]
    for key, value in metadata.items():
        assert record.metadata[key] == value


def test_write_backend_contract_scopes_idempotency_to_project(
    write_contract_backend: Mem0Backend | PgMemoryBackend,
) -> None:
    metadata = _governed_metadata()
    first = write_contract_backend.add(
        "same candidate in project one",
        scope={"project": "one"},
        source="tool",
        status="pending",
        metadata=metadata,
    )
    second = write_contract_backend.add(
        "same candidate in project two",
        scope={"project": "two"},
        source="tool",
        status="pending",
        metadata=metadata,
    )
    assert first != second
    assert write_contract_backend.stats()["count"] == 2


@pytest.mark.parametrize("terminal_status", ["rejected", "expired", "archived"])
def test_write_backend_contract_terminal_record_does_not_block_rewrite(
    write_contract_backend: Mem0Backend | PgMemoryBackend,
    terminal_status: str,
) -> None:
    metadata = _governed_metadata()
    old = write_contract_backend.add(
        "a terminal record can be learned again later",
        scope={"project": "contract"},
        source="tool",
        status="pending",
        metadata=metadata,
    )
    assert write_contract_backend.update(old, status=terminal_status)
    new = write_contract_backend.add(
        "a terminal record can be learned again later",
        scope={"project": "contract"},
        source="tool",
        status="pending",
        metadata=metadata,
    )
    assert new != old
    assert write_contract_backend.stats()["count"] == 2


def test_write_backend_contract_keeps_legacy_rows_out_of_default_recall(
    write_contract_backend: Mem0Backend | PgMemoryBackend,
) -> None:
    memory_id = write_contract_backend.add(
        "legacy row without a Write Gate identity",
        scope={"project": "contract"},
        source="user",
    )
    assert [
        record.id
        for record in write_contract_backend.list(scope={"project": "contract"})
    ] == [memory_id]
    assert write_contract_backend.search(
        "Write Gate identity", scope={"project": "contract"}
    ) == []


@requires_pg
def test_pg_backend_persists_structured_columns(clean: str) -> None:
    store = backend(clean)
    metadata = _governed_metadata()
    memory_id = store.add(
        "setting PYTHONPATH resolved the pytest import error",
        kind="lesson",
        scope={"project": "contract"},
        source="tool",
        status="pending",
        metadata=metadata,
    )
    with db.connect(clean) as conn:
        row = conn.execute(
            """
            SELECT schema_version, identity_mode, canonical_subject, candidate_id,
                   idempotency_key, evidence_event_ids, gate_decision, gate_reasons,
                   problem_signature, action, outcome, environment
            FROM memories WHERE id = %s
            """,
            (memory_id,),
        ).fetchone()
    assert row == (
        "1",
        "episodic",
        None,
        "candidate-1",
        "idem-candidate-1",
        ["event-1"],
        "admit",
        ["new_episodic_record"],
        "pytest-import-error",
        "set PYTHONPATH",
        "tests pass",
        {"platform": "windows"},
    )


@requires_pg
def test_pg_backend_idempotency_is_atomic(clean: str) -> None:
    store = backend(clean)
    metadata = _governed_metadata()

    def write() -> str:
        return store.add(
            "setting PYTHONPATH resolved the pytest import error",
            kind="lesson",
            scope={"project": "contract"},
            source="tool",
            status="pending",
            metadata=metadata,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = set(pool.map(lambda _: write(), range(12)))
    assert len(ids) == 1
    assert store.stats()["count"] == 1


# ------------------------------------------------------------ 治理 M1–M6 --
# 同一套治理用例在 pg 与 mem0 两个后端上各跑一遍；后端不可用时只跳过该参数。


@pytest.fixture(params=["pg", "mem0"])
def governed(request: pytest.FixtureRequest) -> MemoryGovernance:
    if request.param == "pg":
        if not AVAILABLE:
            pytest.skip("pgvector 测试库不可访问；请创建 aca_test 并启动 PostgreSQL")
        db.migrate(URL, DIM)
        with db.connect(URL) as conn:
            conn.execute("TRUNCATE memories CASCADE")
        return MemoryGovernance(PgMemoryBackend(URL, HashingEmbedder(DIM)))
    if not MEM0_AVAILABLE:
        pytest.skip("mem0 测试库或 TEI 不可达；请先启动验证容器与 embedding 容器")
    backend = request.getfixturevalue("mem0_backend")
    with db.connect(MEM0_URL) as conn:
        conn.execute("TRUNCATE memories")
    return MemoryGovernance(backend)


def test_governance_m1_rejects_missing_scope_or_source(
    governed: MemoryGovernance,
) -> None:
    with pytest.raises(ValueError, match="M1"):
        governed.add("no scope", scope={}, source="user")
    with pytest.raises(ValueError, match="M1"):
        governed.add("bad source", scope={"project": "a"}, source="bogus")


def test_manual_entry_and_browse_use_governed_backend_without_legacy_bridge(
    governed: MemoryGovernance, tmp_path,
) -> None:
    settings = Settings(workspace_root=tmp_path)
    backend = governed.backend
    assert not hasattr(backend, "write")
    assert not hasattr(backend, "recent")
    active = add_user_memory(
        backend, settings, "The repository uses pytest",
        kind="fact", project="aca", stability="stable",
    )
    written = backend.list(scope={"project": "aca"}, statuses=["active"])[0]
    assert written.metadata["source"] == "user"
    assert written.metadata["stability"] == "stable"
    pending = backend.add(
        "Pending task memory", scope={"project": "aca"}, status="pending",
    )
    legacy = backend.add(
        "Historical default memory", scope={"project": "default"}, status="active",
    )
    assert browse_user_memory(backend, settings) == []
    assert [r.id for r in browse_user_memory(backend, settings, project="aca")] == [active]
    assert [r.id for r in browse_user_memory(
        backend, settings, project="aca", status="pending",
    )] == [pending]
    assert [r.id for r in browse_user_memory(
        backend, settings, project="default",
    )] == [legacy]


def test_governance_m2_dedupes_same_content(governed: MemoryGovernance) -> None:
    ids = {
        governed.add(
            "the repo runs pytest",
            kind="lesson",
            scope={"project": "a"},
            source="tool",
            status="active",
        )
        for _ in range(5)
    }
    assert len(ids) == 1
    assert governed.backend.stats()["count"] == 1


def test_governance_m3_preference_is_active_and_task_fact_is_pending(
    governed: MemoryGovernance,
) -> None:
    preference = governed.add(
        "prefers pytest over unittest",
        kind="preference",
        scope={"project": "a"},
        source="user",
        subject="test-framework",
    )
    pending = governed.add(
        "the entrypoint is src/main.py",
        kind="fact",
        scope={"project": "a", "source_path": "src/main.py", "source_digest": "d1"},
        source="tool",
        run_id="run-1",
        evidence_ids=["evidence-1"],
    )
    assert [record.id for record in governed.pending_for_run(
        run_id="run-1", scope={"project": "a"},
    )] == [pending]
    found = governed.recall(
        "pytest", scope={"project": "a", "source_path": "src/main.py", "source_digest": "d1"}
    )
    assert [record.id for record in found] == [preference]
    assert governed.activate(pending) is True
    assert governed.pending_for_run(run_id="run-1", scope={"project": "a"}) == []
    found = governed.recall(
        "entrypoint", scope={"project": "a", "source_path": "src/main.py", "source_digest": "d1"}
    )
    assert pending in {record.id for record in found}


def test_reject_pending_for_run_is_project_scoped_and_idempotent(
    governed: MemoryGovernance,
) -> None:
    target = governed.add(
        "candidate from the abandoned run", scope={"project": "a"},
        source="tool", run_id="run-abandoned",
    )
    other_run = governed.add(
        "candidate from an active run", scope={"project": "a"},
        source="tool", run_id="run-active",
    )
    other_project = governed.add(
        "candidate in another project", scope={"project": "b"},
        source="tool", run_id="run-abandoned",
    )
    active = governed.add(
        "already verified guidance", scope={"project": "a"},
        source="user", status="active",
    )

    assert governed.reject_pending_for_run(
        run_id="run-abandoned", scope={"project": "a"},
    ) == [target]
    assert governed.reject_pending_for_run(
        run_id="run-abandoned", scope={"project": "a"},
    ) == []
    assert [record.id for record in governed.backend.list(
        scope={"project": "a"}, statuses=["rejected"],
    )] == [target]
    assert {record.id for record in governed.backend.list(statuses=["pending"])} == {
        other_run, other_project,
    }
    assert [record.id for record in governed.backend.list(
        scope={"project": "a"}, statuses=["active"],
    )] == [active]


def test_governance_m4_derived_replacement_waits_for_activation(
    governed: MemoryGovernance,
) -> None:
    scope = {
        "project": "a",
        "source_path": "config/deploy.toml",
        "source_digest": "d1",
    }
    old = governed.add(
        "deploy listens on port 8080",
        kind="fact",
        scope=scope,
        source="tool",
        subject="deploy-port",
        status="active",
    )
    new = governed.add(
        "deploy listens on port 9090",
        kind="fact",
        scope=scope,
        source="tool",
        subject="deploy-port",
        run_id="run-1",
    )
    assert new != old
    assert [record.id for record in governed.backend.list(
        scope={"project": "a"}, statuses=["active"]
    )] == [old]
    pending = governed.pending_for_run(run_id="run-1", scope={"project": "a"})
    assert [record.id for record in pending] == [new]
    assert pending[0].metadata["gate_decision"] == "supersede_pending"
    assert governed.activate(new)
    assert [record.id for record in governed.backend.list(
        scope={"project": "a"}, statuses=["active"]
    )] == [new]
    assert [record.id for record in governed.backend.list(
        scope={"project": "a"}, statuses=["superseded"]
    )] == [old]


def test_user_preference_does_not_overwrite_episodic_record(
    governed: MemoryGovernance,
) -> None:
    old = governed.add(
        "Always show concise test output", kind="lesson", scope={"project": "a"},
        source="tool", status="active",
    )
    new = governed.add(
        "Always show concise test output", kind="preference", scope={"project": "a"},
        source="user", subject="test-output",
    )
    assert new != old
    active = governed.backend.list(scope={"project": "a"}, statuses=["active"])
    assert {record.id for record in active} == {old, new}
    preference = next(record for record in active if record.id == new)
    assert preference.metadata["source"] == "user"
    assert preference.metadata["subject"] == "test-output"
    assert governed.backend.list(
        scope={"project": "a"}, statuses=["superseded"],
    ) == []


def test_governance_m5_preference_ignores_branch_and_lesson_respects_it(
    governed: MemoryGovernance,
) -> None:
    preference = governed.add(
        "prefers tabs for indentation",
        kind="preference",
        scope={"project": "a", "branch": "main"},
        source="user",
        subject="indentation",
    )
    main_lesson = governed.add(
        "run make check before pushing",
        kind="lesson",
        scope={"project": "a", "branch": "main"},
        source="tool",
        status="active",
    )
    feature_lesson = governed.add(
        "run make test in the feature branch",
        kind="lesson",
        scope={"project": "a", "branch": "feat"},
        source="tool",
        status="active",
    )
    found = governed.recall("make", scope={"project": "a", "branch": "feat"})
    ids = {record.id for record in found}
    assert preference in ids
    assert feature_lesson in ids
    assert main_lesson not in ids


def test_governance_m6_failure_is_excluded_by_default(
    governed: MemoryGovernance,
) -> None:
    failure = governed.add(
        "pytest crashed while importing the plugin",
        kind="failure",
        scope={"project": "a"},
        source="tool",
        status="active",
    )
    assert governed.recall("pytest", scope={"project": "a"}) == []
    found = governed.recall("pytest", scope={"project": "a"}, include_failures=True)
    assert [record.id for record in found] == [failure]


# ------------------------------------------------- 作用域三组实验（P3-4） --
# 项目隔离、分支隔离、文件变更（含未提交）三组；同一套在 pg 与 mem0 上各跑一遍。


def test_scope_experiment_project_isolation(governed: MemoryGovernance) -> None:
    project_a = governed.add(
        "project A runs pytest",
        kind="fact",
        scope={"project": "a"},
        source="user",
        stability="stable",
    )
    project_b = governed.add(
        "project B runs unittest",
        kind="fact",
        scope={"project": "b"},
        source="user",
        stability="stable",
    )
    assert [record.id for record in governed.recall(
        "pytest", scope={"project": "a"}
    )] == [project_a]
    assert [record.id for record in governed.recall(
        "pytest", scope={"project": "b"}
    )] == [project_b]


def test_scope_experiment_branch_isolation(governed: MemoryGovernance) -> None:
    preference = governed.add(
        "prefers tabs for indentation",
        kind="preference",
        scope={"project": "a", "branch": "main"},
        source="user",
        subject="indentation",
    )
    main_lesson = governed.add(
        "run make check before pushing",
        kind="lesson",
        scope={"project": "a", "branch": "main"},
        source="tool",
        status="active",
    )
    feature_lesson = governed.add(
        "run make test in the feature branch",
        kind="lesson",
        scope={"project": "a", "branch": "feat"},
        source="tool",
        status="active",
    )
    found = {
        record.id
        for record in governed.recall("make", scope={"project": "a", "branch": "feat"})
    }
    assert preference in found
    assert feature_lesson in found
    assert main_lesson not in found


def test_scope_experiment_uncommitted_file_change_invalidates_volatile_fact(
    governed: MemoryGovernance, tmp_path
) -> None:
    source = tmp_path / "module.py"
    source.write_text("def answer():\n    return 42\n", encoding="utf-8")
    before = source_digest(source)
    volatile = governed.add(
        "answer lives in module.py",
        kind="fact",
        scope={"project": "a", "source_path": "module.py", "source_digest": before},
        source="tool",
        status="active",
    )
    stable = governed.add(
        "the repo runs pytest",
        kind="fact",
        scope={"project": "a"},
        source="tool",
        status="active",
        stability="stable",
    )
    # 未提交修改：内容变化，摘要随之变化；volatile 事实必须失效，stable 不受影响。
    source.write_text("def answer():\n    return 7\n", encoding="utf-8")
    after = source_digest(source)
    assert after != before
    found = {
        record.id
        for record in governed.recall(
            "the repo runs pytest",
            scope={"project": "a", "source_path": "module.py", "source_digest": after},
        )
    }
    assert stable in found
    assert volatile not in found


def test_scope_experiment_reverted_source_stays_invalidated(
    governed: MemoryGovernance, tmp_path,
) -> None:
    source = tmp_path / "module.py"
    original = "def answer():\n    return 42\n"
    source.write_text(original, encoding="utf-8")
    scope = {
        "project": "a",
        "source_path": "module.py",
        "source_digest": source_digest(source),
    }
    active = governed.add(
        "the answer function returns 42",
        kind="fact", scope=scope, source="tool", status="active",
    )
    pending = governed.add(
        "the answer function is in module.py",
        kind="fact", scope=scope, source="tool", run_id="run-1",
    )
    stable = governed.add(
        "the repo runs pytest",
        kind="fact", scope={"project": "a"}, source="tool",
        status="active", stability="stable",
    )
    source.write_text("def answer():\n    return 7\n", encoding="utf-8")
    assert set(governed.invalidate_sources(
        scope={"project": "a"}, changed_paths=["module.py"],
    )) == {pending, active}
    assert governed.pending_for_run(run_id="run-1", scope={"project": "a"}) == []
    source.write_text(original, encoding="utf-8")
    assert source_digest(source) == scope["source_digest"]
    resumed = MemoryGovernance(governed.backend)
    assert {record.id for record in resumed.recall("answer", scope=scope)} == {stable}
    assert stable in {record.id for record in resumed.recall(
        "pytest", scope={"project": "a"},
    )}
    assert [record.id for record in governed.backend.list(
        scope={"project": "a"}, statuses=["superseded"],
    )] == [active]
    assert [record.id for record in governed.backend.list(
        scope={"project": "a"}, statuses=["rejected"],
    )] == [pending]


def test_legacy_volatile_fact_without_source_path_is_retired_on_digest_mismatch(
    governed: MemoryGovernance,
) -> None:
    original = {"project": "a", "source_digest": "original"}
    memory_id = governed.backend.add(
        "the old fact describes source.py", kind="fact", scope=original,
        source="tool", status="active",
        metadata={"schema_version": "1", "stability": "volatile"},
    )
    changed = {**original, "source_path": "source.py", "source_digest": "changed"}
    assert memory_id not in {record.id for record in governed.recall(
        "old fact", scope=changed,
    )}
    assert memory_id not in {record.id for record in governed.recall(
        "old fact", scope={**original, "source_path": "source.py"},
    )}
    assert [record.id for record in governed.backend.list(
        scope={"project": "a"}, statuses=["superseded"],
    )] == [memory_id]


def test_scope_experiment_volatile_fact_requires_source_digest(
    governed: MemoryGovernance,
) -> None:
    with pytest.raises(ValueError, match="source_digest"):
        governed.add(
            "volatile fact",
            kind="fact",
            scope={"project": "a", "source_path": "module.py"},
            source="tool",
            run_id="run-1",
            stability="volatile",
        )


# ----------------------------------------------------- 回滚开关双跑（P3-6） --
# `ACA_MEMORY_BACKEND` 的两个取值都必须返回治理后端，而不是旧接口。


@requires_pg
def test_memory_backend_switch_returns_pg_governance_backend(clean: str) -> None:
    settings = Settings(
        DEEPSEEK_API_KEY="",
        database_url=clean,
        memory_backend="pg",
        embedding_provider="hashing",
        embedding_dim=DIM,
    )
    store = build_memory_store(settings, HashingEmbedder(DIM))
    assert isinstance(store, PgMemoryBackend)
    assert store.backend == "pg"


@pytest.mark.skipif(not MEM0_AVAILABLE, reason="mem0 测试库或 TEI 不可达")
def test_memory_backend_switch_returns_mem0_backend() -> None:
    settings = _mem0_settings()
    store = build_memory_store(settings, build_embedder(settings))
    assert isinstance(store, Mem0Backend)
    assert store.backend == "mem0"
