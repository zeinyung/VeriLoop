"""来源新鲜度与实际工具路径验收；真实 PG 仅在显式提供测试管理库时执行。"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest
from langchain_core.messages import AIMessage

from agent.config import Settings
from agent.errors import StaleIndexError, ToolError
from agent.graph.nodes import Deps, Nodes
from agent.graph.state import initial_state
from agent.llm.scripted import ScriptedClient
from agent.memory import db
from agent.memory.embeddings import HashingEmbedder
from agent.observability.events import EventBus, EventType
from agent.rag.indexer import Indexer
from agent.rag.retriever import Retriever
from agent.rag.store import InMemoryChunkStore, PgChunkStore
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace
from agent.types import RunStatus, ToolCall
from agent.workspace.watcher import WorkspaceWatcher

ADMIN_URL = os.environ.get("ACA_FRESHNESS_ADMIN_URL", "")
BACKENDS = ["memory", "real_pg"] if ADMIN_URL else ["memory"]


@pytest.fixture(params=BACKENDS)
def store(request: pytest.FixtureRequest):
    if request.param == "memory":
        return InMemoryChunkStore()
    import psycopg
    from psycopg import sql

    admin = urlsplit(ADMIN_URL)
    if not admin.path.endswith("_test"):
        raise pytest.UsageError("freshness 管理连接必须为独立 _test 库")
    name = f"aca_p0a5_{uuid.uuid4().hex[:12]}_test"
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    url = urlunsplit(admin._replace(path=f"/{name}"))
    db.migrate(url, 64)
    # 每个参数用例新建数据库，不清空旧验证数据或业务数据。
    record = Path("eval_reports/p0a-5-2026-10-21/real-databases.jsonl")
    record.parent.mkdir(parents=True, exist_ok=True)
    with record.open("a", encoding="utf-8") as output:
        output.write(json.dumps({"case": request.node.nodeid, "url": url}) + "\n")
    return PgChunkStore(url)


@pytest.fixture
def setup_index(store, tmp_path: Path) -> tuple:
    root = tmp_path / "workspace"
    root.mkdir()
    source = root / "app.py"
    source.write_bytes(b"def obsolete_symbol():\n    return 1\n")
    embedder = HashingEmbedder(64)
    indexer = Indexer(store, embedder)
    assert indexer.index_file(source, root=root).indexed == 1
    watcher = WorkspaceWatcher(root, record_path=tmp_path / "traces/watcher.jsonl")
    retriever = Retriever(store, embedder, min_score=0).for_workspace(root, watcher)
    return root, store, indexer, retriever, watcher


def test_source_digest_uses_original_bytes_including_crlf_and_unicode(setup_index) -> None:
    root, store, indexer, retriever, _ = setup_index
    raw = "# 中文\r\ndef current_symbol(): return 2\r\n".encode()
    (root / "app.py").write_bytes(raw)
    indexer.index_file(root / "app.py", root=root)
    doc = store.documents()[0]
    assert doc["source_digest"] == hashlib.sha256(raw).hexdigest()
    assert doc["stale_at"] is None
    hits = retriever.search("current_symbol")
    assert hits and all("current_symbol" in hit.text for hit in hits)


def test_unbound_retriever_reads_current_source_without_watcher(setup_index) -> None:
    root, store, indexer, _, _ = setup_index
    retriever = Retriever(store, indexer.embedder, min_score=0)
    assert retriever.search("obsolete_symbol")
    (root / "app.py").write_bytes(b"changed = 2")
    with pytest.raises(ToolError, match="重新索引"):
        retriever.search("obsolete_symbol")
    assert store.documents()[0]["stale_at"] is not None


def test_all_stale_grounding_continues_without_old_content(setup_index, settings) -> None:
    root, _, _, retriever, _ = setup_index
    (root / "app.py").write_text("def current_symbol(): return 2\n", encoding="utf-8")
    with pytest.raises(StaleIndexError, match="重新索引"):
        retriever.search("obsolete_symbol")

    bus = EventBus("run-stale")
    ctx = ToolContext(workspace=Workspace(root), settings=settings,
                      retriever=retriever, run_id="run-stale")
    deps = Deps(settings=settings, llm=ScriptedClient.demo(), registry=registry,
                ctx=ctx, bus=bus, retriever=retriever, tool_names=registry.names())
    outcome = Nodes(deps).ground(initial_state("run-stale", "obsolete_symbol"))

    assert outcome["status"] is RunStatus.PLANNING
    assert outcome["citations"] == []
    assert "read_file" in outcome["context"]
    assert "return 1" not in outcome["context"]
    assert any(event.type is EventType.WARNING for event in bus.history())


def test_real_python_same_size_restored_mtime_full_retrieval_guarantee(setup_index) -> None:
    from agent.tools.shell import RunPythonArgs, run_python

    root, store, _, retriever, watcher = setup_index
    source = root / "app.py"
    initial = source.stat()
    ctx = ToolContext(
        workspace=Workspace(root), settings=Settings(_env_file=None), retriever=retriever
    )
    run_python(
        ctx,
        RunPythonArgs(
            code=(
                "from pathlib import Path; import os; p=Path('app.py'); s=p.stat(); "
                "p.write_bytes(p.read_bytes().replace(b'return 1', b'return 2')); "
                "os.utime(p,ns=(s.st_atime_ns,s.st_mtime_ns))"
            )
        ),
    )
    assert source.stat().st_size == initial.st_size
    assert source.stat().st_mtime_ns == initial.st_mtime_ns
    assert watcher.scan().changed_paths == ()  # 预筛层不承诺检出。
    result = registry.invoke(
        ToolCall(name="search_knowledge", arguments={"query": "obsolete_symbol"}), ctx
    )
    assert not result.ok and "重新索引" in result.error
    assert "return 1" not in result.content  # 真实检索工具不返回旧源码事实。
    with pytest.raises(ToolError, match="重新索引"):
        retriever.search("obsolete_symbol")  # 检索前全量层与来源内容校验兜底。
    assert watcher.workspace_version == 1
    assert store.documents()[0]["stale_at"] is not None


@pytest.mark.parametrize(
    "name,args",
    [
        ("write_file", {"path": "app.py", "content": "changed = 200"}),
        ("edit_file", {"path": "app.py", "find": "return 1", "replace": "return 200"}),
        ("append_file", {"path": "app.py", "content": "# changed"}),
        (
            "run_python",
            {"code": "from pathlib import Path; Path('app.py').write_text('changed = 200')"},
        ),
        (
            "run_python",
            {
                "code": (
                    "from pathlib import Path; Path('app.py').write_text('changed = 200'); "
                    "raise SystemExit(7)"
                )
            },
        ),
        (
            "run_command",
            {
                "command": (
                    "python -c \"from pathlib import Path; "
                    "Path('app.py').write_text('changed = 200')\""
                )
            },
        ),
    ],
)
def test_tool_node_shared_diff_marks_source_stale(setup_index, tmp_path: Path, name, args) -> None:
    root, store, _, retriever, watcher = setup_index
    ctx = ToolContext(
        workspace=Workspace(root),
        settings=Settings(_env_file=None),
        scratch={"workspace_watcher": watcher},
        on_files_changed=retriever.on_files_changed,
    )
    nodes = Nodes(
        Deps(
            settings=ctx.settings,
            llm=ScriptedClient.demo(),
            registry=registry,
            ctx=ctx,
            bus=EventBus(),
            tool_names=registry.names(),
        )
    )
    state = initial_state("freshness", "exercise shared diff")
    state["messages"] = [
        AIMessage(content="", tool_calls=[{"id": "call", "name": name, "args": args}])
    ]
    result = nodes.tools(state)
    if "raise SystemExit" in args.get("code", ""):
        assert not result["last_results"][0].ok
    else:
        assert result["last_results"][0].ok
    assert watcher.workspace_version == 1
    assert store.documents()[0]["stale_at"] is not None


def test_tool_callback_prunes_removed_file(setup_index) -> None:
    root, store, _, retriever, watcher = setup_index
    (root / "app.py").unlink()
    retriever.on_files_changed(watcher.scan())
    assert store.stats()["documents"] == store.stats()["chunks"] == 0
    assert retriever.search("obsolete_symbol") == []


def test_pytest_artifacts_do_not_mark_source_stale(setup_index) -> None:
    from agent.tools.shell import RunTestsArgs, run_tests

    root, store, _, retriever, watcher = setup_index
    (root / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    retriever.on_files_changed(watcher.scan())
    before = watcher.workspace_version
    ctx = ToolContext(workspace=Workspace(root), settings=Settings(_env_file=None))
    assert "1 passed" in run_tests(ctx, RunTestsArgs())
    retriever.on_files_changed(watcher.scan())
    assert watcher.workspace_version == before
    assert store.documents()[0]["stale_at"] is None
    assert retriever.search("obsolete_symbol")


def test_reindex_clears_stale_and_recovers_new_content(setup_index) -> None:
    root, store, indexer, retriever, watcher = setup_index
    (root / "app.py").write_bytes(b"def current_symbol(): return 200\n")
    retriever.on_files_changed(watcher.scan())
    with pytest.raises(ToolError, match="重新索引"):
        retriever.search("obsolete_symbol")
    assert indexer.index_file(root / "app.py", root=root).indexed == 1
    hits = retriever.search("current_symbol")
    assert hits and all("obsolete_symbol" not in hit.text for hit in hits)
    assert store.documents()[0]["stale_at"] is None
    assert indexer.index_file(root / "app.py", root=root).skipped == 1


def test_legacy_missing_digest_requires_reindex_even_same_checksum(setup_index) -> None:
    root, store, indexer, retriever, _ = setup_index
    if isinstance(store, InMemoryChunkStore):
        next(iter(store._docs.values()))["source_digest"] = None
    else:
        with db.connect(store.url) as conn:
            conn.execute("UPDATE documents SET source_digest=NULL")
    with pytest.raises(ToolError, match="重新索引"):
        retriever.search("obsolete_symbol")
    assert indexer.index_file(root / "app.py", root=root).indexed == 1
    assert retriever.search("obsolete_symbol")


def test_directory_prune_scopes_to_root_and_preserves_other_sources(
    setup_index, tmp_path: Path
) -> None:
    root, store, indexer, _, _ = setup_index
    indexer.index_text("manual", "immutable manual")
    other = tmp_path / "other"
    other.mkdir()
    (other / "other.py").write_text("other = 1", encoding="utf-8")
    indexer.index_file(other / "other.py", root=other)
    (root / "app.py").unlink()
    (root / "new.py").write_text("new = 1", encoding="utf-8")
    report = indexer.index_directory(root, prune=True)
    assert report.pruned == report.as_dict()["pruned"] == 1
    assert {doc["source"] for doc in store.documents()} == {"manual", "other.py", "new.py"}
    assert indexer.index_directory(root, prune=True).pruned == 0


def test_missing_file_is_never_returned_as_current_fact(setup_index) -> None:
    root, store, indexer, _, _ = setup_index
    (root / "app.py").unlink()
    with pytest.raises(ToolError, match="重新索引"):
        Retriever(store, indexer.embedder, min_score=0).search("obsolete_symbol")


def test_mixed_sources_return_only_fresh_content(setup_index) -> None:
    root, store, indexer, _, _ = setup_index
    indexer.index_text("manual", "current manual obsolete_symbol explanation")
    (root / "app.py").write_bytes(b"changed")
    hits = Retriever(store, indexer.embedder, min_score=0).search("obsolete_symbol")
    assert hits and {hit.source for hit in hits} == {"manual"}


def test_fake_llm_agent_loop_connects_callback_without_shared_retriever_state(
    setup_index, tmp_path: Path
) -> None:
    from agent.loop import Agent

    root, store, indexer, _, _ = setup_index
    (root / "solution.py").write_text("def fizzbuzz(n): return str(n)\n", encoding="utf-8")
    indexer.index_file(root / "solution.py", root=root)
    original = Retriever(store, indexer.embedder, min_score=0)
    settings = Settings(_env_file=None, trace_dir=tmp_path / "agent-traces", sandbox="local")
    result = Agent(settings=settings, llm=ScriptedClient.demo(), retriever=original).run(
        "write fizzbuzz", workspace=root
    )
    # 完成门由 test_plan_gate.py 覆盖，demo 无可信检查故为 unverified。
    assert result.completion_status == "unverified"
    assert original.workspace is original.watcher is None
    doc = next(doc for doc in store.documents() if doc["source"] == "solution.py")
    assert doc["stale_at"] is not None


def test_reindex_failure_keeps_old_digest_and_chunks(setup_index) -> None:
    root, store, _, retriever, _ = setup_index
    before = store.documents()
    (root / "app.py").write_bytes(b"new source content")

    class FakeFailingEmbedder:
        dim = 64

        def embed(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("fake embedding failure")

    with pytest.raises(RuntimeError, match="fake embedding failure"):
        Indexer(store, FakeFailingEmbedder()).index_file(root / "app.py", root=root)
    assert store.documents() == before
    with pytest.raises(ToolError, match="重新索引"):
        retriever.search("obsolete_symbol")
