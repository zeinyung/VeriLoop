"""Real TEI + isolated PG calibration for the default retrieval floor."""

from __future__ import annotations

import os

import pytest

from agent.config import Settings
from agent.memory import db
from agent.memory.embeddings import build_embedder
from agent.rag.indexer import Indexer
from agent.rag.retriever import Retriever
from agent.rag.store import PgChunkStore

URL = "postgresql://aca:aca@localhost:5434/aca_rag_calib_test"

DOCUMENTS = {
    "rag/retriever.py": (
        "Retriever.search combines dense vector similarity and sparse text search. "
        "It rejects low relevance candidates and verifies source digests before "
        "returning cited chunks."
    ),
    "rag/store.py": (
        "PgChunkStore persists document chunks in PostgreSQL using pgvector and "
        "a full text index. It retrieves by vector similarity or text rank."
    ),
    "rag/indexer.py": (
        "Indexer.index_text atomically upserts a document and replaces its chunks "
        "after embedding the current text."
    ),
    "rag/chunker.py": (
        "chunk_text splits long files on line boundaries within a token budget "
        "and overlaps adjacent chunks to retain context."
    ),
    "memory/embeddings.py": (
        "TeiEmbedder sends HTTP requests to the local text embeddings inference "
        "server and validates returned vector dimensions."
    ),
    "graph/verification.py": (
        "CompletionGate evaluates required checks and decides whether execution "
        "evidence supports accepting a candidate submission."
    ),
    "workspace/watcher.py": (
        "WorkspaceWatcher hashes protected files and detects changed paths. "
        "A changed digest invalidates verification evidence and indexed sources."
    ),
    "tools/shell.py": (
        "run_tests executes pytest in the sandbox and parses exit codes, "
        "failed test names, and command output."
    ),
}

QUERIES = [
    ("exact", "Retriever.search", "rag/retriever.py"),
    ("exact", "PgChunkStore", "rag/store.py"),
    ("exact", "Indexer.index_text", "rag/indexer.py"),
    ("exact", "chunk_text", "rag/chunker.py"),
    ("exact", "TeiEmbedder", "memory/embeddings.py"),
    ("exact", "WorkspaceWatcher", "workspace/watcher.py"),
    ("paraphrase", "how does the agent combine vector and keyword search", "rag/retriever.py"),
    ("paraphrase", "where are document chunks persisted in postgres", "rag/store.py"),
    ("paraphrase", "what replaces indexed chunks atomically", "rag/indexer.py"),
    ("paraphrase", "how are long files split without cutting lines", "rag/chunker.py"),
    ("paraphrase", "what calls the local embedding inference server", "memory/embeddings.py"),
    ("paraphrase", "what invalidates evidence when files change", "workspace/watcher.py"),
    ("unrelated", "how to configure kubernetes ingress tls", None),
    ("unrelated", "recipe for sourdough bread starter", None),
    ("unrelated", "what is the weather in tokyo tomorrow", None),
    ("unrelated", "how to train a convolutional neural network", None),
    ("unrelated", "best hotel near airport", None),
    ("unrelated", "history of roman empire", None),
    ("unrelated", "how to fix a leaking faucet", None),
    ("unrelated", "jazz piano chord progression", None),
]


def test_real_tei_pg_calibration_keeps_hits_and_rejects_unrelated() -> None:
    if not db.is_available(URL):
        if os.environ.get("ACA_REQUIRE_POSTGRES") == "1":
            pytest.fail("isolated aca_rag_calib_test database is required")
        pytest.skip("isolated aca_rag_calib_test database is unavailable")

    settings = Settings(
        embedding_provider="tei",
        embedding_base_url="http://localhost:8081/v1",
        embedding_model="bge-large-zh-v1.5",
        embedding_dim=1024,
    )
    assert settings.retrieval_min_dense == 0.50
    embedder = build_embedder(settings)
    try:
        embedder.embed(["calibration service check"])
    except Exception as exc:  # noqa: BLE001 - availability check only
        if os.environ.get("ACA_REQUIRE_MEM0") == "1":
            pytest.fail(f"TEI is required for calibration: {exc}")
        pytest.skip(f"TEI is unavailable: {exc}")

    db.migrate(URL, embedder.dim)
    with db.connect(URL) as conn:
        conn.execute("TRUNCATE documents CASCADE")
    store = PgChunkStore(URL)
    indexer = Indexer(store, embedder)
    for source, body in DOCUMENTS.items():
        indexer.index_text(source, body)

    retriever = Retriever(store, embedder, min_dense=settings.retrieval_min_dense)
    for category, query, expected in QUERIES:
        found = retriever.search(query)
        if category == "unrelated":
            assert found == [], query
        else:
            assert found and found[0].source == expected, query
