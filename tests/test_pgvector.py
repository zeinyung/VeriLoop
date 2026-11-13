"""pgvector 往返测试。

只有数据库确实可访问时才会运行，因此在没有启动任何服务的笔记本上执行普通 `pytest`
仍能通过。CI 会启动 pgvector 镜像并真实运行这些测试；内存回退虽然方便，但不是最终
交付的实现。

    docker compose up -d postgres && pytest tests/test_pgvector.py
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit

import pytest

from agent.errors import StoreError
from agent.memory import db
from agent.memory.embeddings import HashingEmbedder
from agent.rag.chunker import chunk_text
from agent.rag.identity import document_key
from agent.rag.indexer import Indexer
from agent.rag.retriever import Retriever
from agent.rag.store import PgChunkStore, checksum

DIM = 256
URL = os.environ.get(
    "ACA_TEST_DATABASE_URL", "postgresql://aca:aca@localhost:5433/aca_test"
)
# 这些测试会清空表；必须显式使用测试库，避免清空业务记忆或建立错误的向量维度。
if not urlsplit(URL).path.rstrip("/").endswith("_test"):
    raise pytest.UsageError("ACA_TEST_DATABASE_URL 必须指向以 _test 结尾的独立测试数据库")

AVAILABLE = db.is_available(URL)
if os.environ.get("ACA_REQUIRE_POSTGRES") == "1" and not AVAILABLE:
    raise pytest.UsageError("pgvector 测试数据库不可访问；本次要求真实执行，不允许跳过")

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
        conn.execute("TRUNCATE chunks, documents CASCADE")
    return migrated


def test_migration_is_idempotent(migrated: str):
    first = db.migrate(migrated, DIM)
    second = db.migrate(migrated, DIM)
    assert first and len(first) == len(second)


def test_hybrid_retrieval_finds_an_exact_identifier(clean: str):
    embedder = HashingEmbedder(DIM)
    store = PgChunkStore(clean)
    indexer = Indexer(store, embedder, chunk_tokens=80, chunk_overlap=10)
    indexer.index_text(
        "http/client.py",
        "class RetryPolicy:\n"
        "    def next_delay(self, attempt: int) -> float:\n"
        "        return min(2 ** attempt, 30.0)\n",
    )
    indexer.index_text("docs/intro.md", "This project sends requests over HTTP.\n")

    hits = Retriever(store, embedder, top_k=3, min_score=0.0).search("RetryPolicy next_delay")
    assert hits
    assert hits[0].source == "http/client.py"
    assert hits[0].metadata.get("lines")


def test_reindexing_replaces_chunks_rather_than_duplicating(clean: str):
    embedder = HashingEmbedder(DIM)
    store = PgChunkStore(clean)
    indexer = Indexer(store, embedder, chunk_tokens=80, chunk_overlap=10)

    indexer.index_text("app.py", "def one():\n    return 1\n")
    indexer.index_text("app.py", "def two():\n    return 2\n")

    stats = store.stats()
    assert stats["documents"] == 1
    assert stats["chunks"] == len(chunk_text("def two():\n    return 2\n", target_tokens=80))


def test_checksums_are_stable():
    assert checksum("abc") == checksum("abc")
    assert checksum("abc") != checksum("abd")


def test_same_named_workspace_files_have_distinct_pg_identities(clean: str, tmp_path: Path):
    store = PgChunkStore(clean)
    embedder = HashingEmbedder(DIM)
    indexer = Indexer(store, embedder)
    roots = [tmp_path / "first", tmp_path / "second"]
    for root, symbol in zip(roots, ("alpha_unique", "beta_unique"), strict=True):
        root.mkdir()
        (root / "app.py").write_text(f"def {symbol}(): pass\n", encoding="utf-8")
        assert indexer.index_file(root / "app.py", root=root).indexed == 1
    docs = store.documents()
    assert len(docs) == 2
    assert len({document_key(doc["source"], doc["kind"], doc["metadata"]) for doc in docs}) == 2
    with pytest.raises(ValueError, match="ambiguous"):
        store.delete("app.py")
    with pytest.raises(ValueError, match="ambiguous"):
        store.mark_stale("app.py")
    for root, symbol in zip(roots, ("alpha_unique", "beta_unique"), strict=True):
        hits = Retriever(store, embedder, min_score=0, workspace=root).search(symbol)
        assert hits and all(symbol in hit.text for hit in hits)
    (roots[0] / "app.py").write_text("def alpha_revised(): pass\n", encoding="utf-8")
    assert indexer.index_file(roots[0] / "app.py", root=roots[0]).indexed == 1
    assert len(store.documents()) == 2
    assert Retriever(store, embedder, min_score=0, workspace=roots[1]).search("beta_unique")
    first = next(doc for doc in docs if doc["metadata"]["source_root"] == str(roots[0]))
    first_key = document_key(first["source"], first["kind"], first["metadata"])
    assert store.mark_stale("app.py", document_key=first_key)
    marked = next(doc for doc in store.documents() if doc["metadata"] == first["metadata"])
    assert marked["stale_at"]
    assert store.delete("app.py", document_key=first_key)
    assert [doc["metadata"]["source_root"] for doc in store.documents()] == [str(roots[1])]


def test_legacy_schema_migration_preserves_rows_and_is_repeatable(migrated: str):
    from psycopg import sql

    schema = f"c3_{uuid.uuid4().hex[:12]}"
    with db.connect(migrated) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    parts = urlsplit(migrated)
    options = urlencode({"options": f"-csearch_path={schema},public"})
    scoped = urlunsplit(parts._replace(query=options))
    try:
        with db.connect(scoped) as conn:
            conn.execute(
                "CREATE TABLE documents (id text PRIMARY KEY, source text NOT NULL UNIQUE, "
                "title text NOT NULL DEFAULT '', kind text NOT NULL DEFAULT 'file', "
                "checksum text NOT NULL, metadata jsonb NOT NULL DEFAULT '{}'::jsonb, "
                "indexed_at timestamptz NOT NULL DEFAULT now())"
            )
            conn.execute(
                "CREATE TABLE chunks (id text PRIMARY KEY, document_id text NOT NULL "
                "REFERENCES documents(id) ON DELETE CASCADE, ordinal integer NOT NULL, "
                "text text NOT NULL, embedding vector(256) NOT NULL, "
                "metadata jsonb NOT NULL DEFAULT '{}'::jsonb, "
                "tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED)"
            )
            conn.execute(
                "INSERT INTO documents (id,source,title,checksum,metadata) VALUES "
                "('old-file','app.py','app','digest',%s::jsonb), "
                "('unknown-root','legacy.py','legacy','digest','{}'::jsonb), "
                "('conflict','APP.py','app','digest',%s::jsonb)",
                ('{"source_root":"C:\\\\Projects\\\\One"}', '{"source_root":"c:/projects/one"}'),
            )
            conn.execute(
                "INSERT INTO chunks (id,document_id,ordinal,text,embedding) "
                "VALUES ('old-chunk','old-file',0,'legacy content',%s::vector)",
                (db.vector_literal([0.0] * DIM),),
            )
        with pytest.raises(StoreError, match="conflicting document identities"):
            db.migrate(scoped, DIM)
        with db.connect(scoped) as conn:
            assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 3
            assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1
            assert (
                conn.execute(
                    "SELECT 1 FROM information_schema.columns WHERE table_schema=%s "
                    "AND table_name='documents' AND column_name='document_key'",
                    (schema,),
                ).fetchone()
                is None
            )
            conn.execute("DELETE FROM documents WHERE id='conflict'")
        assert db.migrate(scoped, DIM)
        assert db.migrate(scoped, DIM)
        with db.connect(scoped) as conn:
            rows = conn.execute(
                "SELECT id, source, document_key, stale_at FROM documents ORDER BY id"
            ).fetchall()
            chunk = conn.execute("SELECT id,document_id,text FROM chunks").fetchone()
            source_unique = conn.execute(
                "SELECT 1 FROM pg_constraint WHERE conrelid='documents'::regclass "
                "AND conname='documents_source_key'"
            ).fetchone()
        assert len(rows) == 2 and all(row[2] for row in rows)
        assert next(row for row in rows if row[0] == "unknown-root")[3] is not None
        assert chunk == ("old-chunk", "old-file", "legacy content")
        assert source_unique is None
    finally:
        with db.connect(migrated) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
