"""同名文件在共享索引中的工作区隔离回归。"""

from pathlib import Path

import pytest

from agent.errors import ToolError
from agent.memory.embeddings import HashingEmbedder
from agent.rag.identity import document_key
from agent.rag.indexer import Indexer
from agent.rag.retriever import Retriever
from agent.rag.store import InMemoryChunkStore
from agent.workspace.watcher import WorkspaceWatcher


def test_same_named_files_keep_separate_documents_and_retrieval(tmp_path: Path) -> None:
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        root.mkdir()
    (roots[0] / "app.py").write_text("def alpha_only(): return 1\n", encoding="utf-8")
    (roots[1] / "app.py").write_text("def beta_only(): return 2\n", encoding="utf-8")

    store = InMemoryChunkStore()
    embedder = HashingEmbedder(64)
    indexer = Indexer(store, embedder)
    for root in roots:
        assert indexer.index_file(root / "app.py", root=root).indexed == 1

    assert len(store.documents()) == 2
    with pytest.raises(ValueError, match="ambiguous"):
        store.delete("app.py")
    with pytest.raises(ValueError, match="ambiguous"):
        store.mark_stale("app.py")
    for root, symbol in zip(roots, ("alpha_only", "beta_only"), strict=True):
        hits = Retriever(store, embedder, min_score=0, workspace=root).search(symbol)
        assert hits and all(symbol in hit.text for hit in hits)
    watcher = WorkspaceWatcher(roots[0], record_path=tmp_path / "watcher.jsonl")
    original = next(
        doc for doc in store.documents() if doc["metadata"]["source_root"] == str(roots[0])
    )
    (roots[0] / "app.py").write_text("def changed_alpha(): return 3\n", encoding="utf-8")
    Retriever(store, embedder, workspace=roots[0]).on_files_changed(watcher.scan(full=True))
    docs = store.documents()
    assert next(doc for doc in docs if doc["metadata"] == original["metadata"])["stale_at"]
    assert (
        next(doc for doc in docs if doc["metadata"]["source_root"] == str(roots[1]))["stale_at"]
        is None
    )
    (roots[0] / "app.py").write_text("def revised_alpha(): return 3\n", encoding="utf-8")
    assert indexer.index_file(roots[0] / "app.py", root=roots[0]).indexed == 1
    assert len(store.documents()) == 2
    hits = Retriever(store, embedder, min_score=0, workspace=roots[1]).search("beta_only")
    assert hits and all("beta_only" in hit.text for hit in hits)


def test_prune_one_workspace_preserves_same_named_file_in_another(tmp_path: Path) -> None:
    roots = [tmp_path / "first", tmp_path / "second"]
    store = InMemoryChunkStore()
    indexer = Indexer(store, HashingEmbedder(64))
    for root in roots:
        root.mkdir()
        (root / "app.py").write_text("def shared_name(): pass\n", encoding="utf-8")
        indexer.index_file(root / "app.py", root=root)

    (roots[0] / "app.py").unlink()
    assert indexer.index_directory(roots[0], prune=True).pruned == 1
    assert [doc["metadata"]["source_root"] for doc in store.documents()] == [str(roots[1])]


def test_document_key_normalizes_windows_paths_without_merging_posix_case() -> None:
    first = document_key("Src/App.py", "file", {"source_root": "C:\\Work\\One\\"})
    same = document_key("src\\app.py", "file", {"source_root": "c:/work/one"})
    other = document_key("Src/App.py", "file", {"source_root": "C:\\Work\\Two"})
    assert first == same
    assert first != other
    assert document_key("App.py", "file", {"source_root": "/work/one"}) != document_key(
        "app.py", "file", {"source_root": "/work/one"}
    )


def test_file_identity_requires_absolute_root() -> None:
    indexer = Indexer(InMemoryChunkStore(), HashingEmbedder(64))
    with pytest.raises(ToolError, match="absolute source_root"):
        indexer.index_text("app.py", "content", kind="file", metadata={"source_root": "."})
