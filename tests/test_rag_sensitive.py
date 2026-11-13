"""Sensitive workspace paths must not enter or leave the RAG index."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.errors import StaleIndexError, ToolError
from agent.rag.chunker import chunk_text
from agent.rag.indexer import Indexer
from agent.rag.retriever import Retriever
from agent.rag.store import InMemoryChunkStore, checksum


@pytest.mark.parametrize(
    "relative", [".env", "id_rsa", "keys/client.pem", "keys/client.key", ".ssh/config.py"]
)
def test_direct_sensitive_file_is_not_read_or_indexed(
    tmp_path: Path, embedder, monkeypatch: pytest.MonkeyPatch, relative: str
) -> None:
    root = tmp_path / "workspace"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("private sentinel", encoding="utf-8")
    store = InMemoryChunkStore()
    indexer = Indexer(store, embedder)
    original_read = Path.read_bytes

    def read_bytes(candidate: Path) -> bytes:
        if candidate == path:
            pytest.fail("sensitive file was read before the index boundary")
        return original_read(candidate)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    report = indexer.index_file(path, root=root)
    assert report.indexed == 0
    assert store.documents() == []


def test_directory_skips_nested_sensitive_paths_but_indexes_normal_files(
    tmp_path: Path, embedder, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "workspace"
    hidden = root / "src" / ".ssh"
    hidden.mkdir(parents=True)
    (hidden / "config.py").write_text("private sentinel", encoding="utf-8")
    (root / "src" / "main.py").write_text("def public_helper(): return 1", encoding="utf-8")
    store = InMemoryChunkStore()

    report = Indexer(store, embedder).index_directory(root)

    assert report.indexed == 1
    assert [doc["source"] for doc in store.documents()] == ["src/main.py"]
    assert "private sentinel" not in caplog.text


def test_sensitive_directory_as_index_root_is_skipped(tmp_path: Path, embedder) -> None:
    root = tmp_path / ".ssh"
    root.mkdir()
    (root / "config.py").write_text("private sentinel", encoding="utf-8")
    store = InMemoryChunkStore()

    assert Indexer(store, embedder).index_directory(root).indexed == 0
    assert store.documents() == []


def test_index_text_cannot_bypass_file_source_boundary(tmp_path: Path, embedder) -> None:
    store = InMemoryChunkStore()
    with pytest.raises(ToolError, match="sensitive"):
        Indexer(store, embedder).index_text(
            ".ssh/config.py",
            "private sentinel",
            kind="file",
            metadata={"source_root": str(tmp_path)},
        )
    assert store.documents() == []


def test_symlink_cannot_bypass_sensitive_file_boundary(tmp_path: Path, embedder) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    secret = tmp_path / "outside.py"
    secret.write_text("private sentinel", encoding="utf-8")
    link = root / "ordinary.py"
    try:
        link.symlink_to(secret)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    store = InMemoryChunkStore()
    report = Indexer(store, embedder).index_file(link, root=root)
    assert report.indexed == 0
    assert store.documents() == []


def test_old_sensitive_index_entry_is_not_returned(
    tmp_path: Path, embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "workspace"
    hidden = root / ".ssh"
    hidden.mkdir(parents=True)
    path = hidden / "config.py"
    path.write_text("private sentinel", encoding="utf-8")
    store = InMemoryChunkStore()
    chunks = chunk_text("private sentinel")
    with store.transaction() as writer:
        doc_id, _ = writer.upsert_document(
            ".ssh/config.py",
            "config.py",
            "file",
            checksum("private sentinel"),
            {"source_root": str(root)},
            source_digest="legacy-digest",
        )
        writer.replace_chunks(
            doc_id, ".ssh/config.py", chunks, embedder.embed([chunk.text for chunk in chunks])
        )
    original_read = Path.read_bytes

    def read_bytes(candidate: Path) -> bytes:
        if candidate == path:
            pytest.fail("sensitive source was read during retrieval")
        return original_read(candidate)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    with pytest.raises(StaleIndexError):
        Retriever(store, embedder, workspace=root, min_score=0).search("private sentinel")
