"""P3-5 生命周期验收：M7 过期、M8 容量淘汰、M9 显式遗忘。

真实 PG 与 TEI 都不可用时跳过对应参数；`ACA_REQUIRE_POSTGRES=1` /
`ACA_REQUIRE_MEM0=1` 时不可达直接报错，不把跳过当成通过。
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

import pytest

from agent.config import Settings
from agent.memory import db
from agent.memory.backend import content_hash
from agent.memory.embeddings import HashingEmbedder, build_embedder
from agent.memory.governance import MemoryGovernance
from agent.memory.mem0_backend import Mem0Backend
from agent.memory.pg_backend import PgMemoryBackend

DIM = 256
URL = os.environ.get(
    "ACA_TEST_DATABASE_URL", "postgresql://aca:aca@localhost:5433/aca_test"
)
MEM0_URL = os.environ.get(
    "ACA_MEM0_TEST_DATABASE_URL", "postgresql://aca:aca@localhost:5434/aca_mem0_test"
)
MEM0_ADMIN_URL = MEM0_URL.rsplit("/", 1)[0] + "/postgres"
TEI_URL = os.environ.get("ACA_TEST_TEI_URL", "http://localhost:8081/v1")
TEI_MODEL = os.environ.get("ACA_TEST_TEI_MODEL", "bge-large-zh-v1.5")
TEI_DIM = 1024

for name, value in (("ACA_TEST_DATABASE_URL", URL), ("ACA_MEM0_TEST_DATABASE_URL", MEM0_URL)):
    if not urlsplit(value).path.rstrip("/").endswith("_test"):
        raise pytest.UsageError(f"{name} 必须指向以 _test 结尾的独立测试数据库")

AVAILABLE = db.is_available(URL)
if os.environ.get("ACA_REQUIRE_POSTGRES") == "1" and not AVAILABLE:
    raise pytest.UsageError("pgvector 测试数据库不可访问；本次要求真实执行，不允许跳过")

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


def test_m7_expired_record_is_not_recalled_but_kept(
    governed: MemoryGovernance,
) -> None:
    past = datetime.now(UTC) - timedelta(seconds=5)
    memory_id = governed.add(
        "release checklist runs on friday",
        kind="lesson",
        scope={"project": "a"},
        source="tool",
        status="active",
        expires_at=past,
    )
    assert governed.recall("release checklist", scope={"project": "a"}) == []
    expired = [
        record.id
        for record in governed.backend.list(
            scope={"project": "a"}, statuses=["expired"]
        )
    ]
    assert expired == [memory_id]


def test_m7_expired_fact_can_be_written_again(governed: MemoryGovernance) -> None:
    past = datetime.now(UTC) - timedelta(seconds=5)
    old = governed.add(
        "deploy runs on port 8080",
        kind="lesson",
        scope={"project": "a"},
        source="tool",
        status="active",
        expires_at=past,
    )
    governed.recall("deploy port", scope={"project": "a"})
    new = governed.add(
        "deploy runs on port 8080",
        kind="lesson",
        scope={"project": "a"},
        source="tool",
        status="active",
    )
    assert new != old
    active = [
        record.id
        for record in governed.backend.list(
            scope={"project": "a"}, statuses=["active"]
        )
    ]
    assert active == [new]


def test_m8_archive_overflow_archives_the_least_used(
    governed: MemoryGovernance,
) -> None:
    oldest = governed.add(
        "lesson one",
        kind="lesson",
        scope={"project": "a"},
        source="tool",
        status="active",
        metadata={"use_count": 0},
    )
    middle = governed.add(
        "lesson two",
        kind="lesson",
        scope={"project": "a"},
        source="tool",
        status="active",
        metadata={"use_count": 5},
    )
    newest = governed.add(
        "lesson three",
        kind="lesson",
        scope={"project": "a"},
        source="tool",
        status="active",
        metadata={"use_count": 9},
    )
    archived = governed.archive_overflow(scope={"project": "a"}, limit=2)
    assert archived == [oldest]
    active = {
        record.id
        for record in governed.backend.list(
            scope={"project": "a"}, statuses=["active"]
        )
    }
    assert active == {middle, newest}
    archived_rows = {
        record.id
        for record in governed.backend.list(
            scope={"project": "a"}, statuses=["archived"]
        )
    }
    assert archived_rows == {oldest}


def test_m9_forget_leaves_no_orphans(governed: MemoryGovernance) -> None:
    digest = content_hash("forget this lesson")
    memory_id = governed.add(
        "forget this lesson",
        kind="lesson",
        scope={"project": "a"},
        source="tool",
        status="active",
    )
    assert governed.orphans(scope={"project": "a"}, digest=digest) == 1
    assert governed.forget(memory_id) is True
    assert governed.orphans(scope={"project": "a"}, digest=digest) == 0
    assert governed.recall("forget this lesson", scope={"project": "a"}) == []


def test_m9_forget_by_subject_removes_the_group(governed: MemoryGovernance) -> None:
    first = governed.add(
        "deploy port is 8080",
        kind="lesson",
        scope={"project": "a"},
        source="tool",
        status="active",
        subject="deploy-port",
    )
    second = governed.add(
        "deploy port is 9090",
        kind="lesson",
        scope={"project": "a"},
        source="tool",
        status="active",
        subject="deploy-port",
    )
    forgotten = governed.forget_by_subject(
        scope={"project": "a"}, subject="deploy-port"
    )
    assert set(forgotten) == {first, second}
    assert governed.backend.list(scope={"project": "a"}) == []
