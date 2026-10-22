"""P3-1 记忆治理基础验收：MemoryBackend 协议 + PgMemoryBackend + 治理列。

真实 PG 不可达时整文件跳过；`ACA_REQUIRE_POSTGRES=1` 时不可达直接报错，
不允许把跳过当成通过。治理规则 M1–M6 的逻辑测试在其后的治理单元追加。
"""

from __future__ import annotations

import os
from urllib.parse import urlsplit

import pytest

from agent.memory import db
from agent.memory.backend import MemoryBackend
from agent.memory.embeddings import HashingEmbedder
from agent.memory.pg_backend import PgMemoryBackend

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

pytestmark = pytest.mark.skipif(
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


def test_pg_backend_satisfies_memory_backend_protocol(clean: str) -> None:
    assert isinstance(backend(clean), MemoryBackend)


def test_pg_backend_scope_isolates_projects(clean: str) -> None:
    store = backend(clean)
    first = store.add(
        "project A runs pytest", kind="fact", scope={"project": "a"}, source="user"
    )
    second = store.add(
        "project B runs unittest", kind="fact", scope={"project": "b"}, source="user"
    )
    assert [record.id for record in store.list(scope={"project": "a"})] == [first]
    assert [record.id for record in store.search("pytest", scope={"project": "b"})] == [
        second
    ]
    assert store.stats()["count"] == 2


def test_pg_backend_status_filter_hides_superseded(clean: str) -> None:
    store = backend(clean)
    memory_id = store.add(
        "temporary fact", kind="fact", scope={"project": "a"}, source="tool"
    )
    assert store.update(memory_id, status="superseded") is True
    assert store.list(statuses=["active"]) == []
    assert [record.id for record in store.list(statuses=["superseded"])] == [memory_id]
    assert [record.id for record in store.list()] == [memory_id]


def test_pg_backend_forget_removes_record(clean: str) -> None:
    store = backend(clean)
    memory_id = store.add(
        "forget me", kind="lesson", scope={"project": "a"}, source="tool"
    )
    assert store.forget(memory_id) is True
    assert store.list() == []
    assert store.forget(memory_id) is False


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
    } <= columns
