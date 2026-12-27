import json
import sqlite3
import subprocess
import sys

import pytest
from filelock import Timeout
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.context.archive import OutputArchive, OutputRef
from agent.context.ownership import run_lock
from agent.errors import ToolError
from agent.graph.nodes import Deps, Nodes
from agent.graph.state import AgentState, initial_state
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tools import registry
from agent.tools.context import ReadContextSource, read_context_source
from agent.types import ToolResult


def large_result():
    return ToolResult(
        call_id="call_big",
        tool="run_python",
        ok=True,
        content="中文日志 payload line\n" * 3000,
        metadata={
            "workspace_version": 7,
            "workspace_digest": "f" * 64,
            "exit_code": 0,
            "mutating": False,
        },
    )


def test_archive_roundtrip_unicode_pages_and_run_boundary(settings, ctx):
    archive = OutputArchive(settings, ctx.run_id)
    saved = archive.store(large_result())
    ref = OutputRef.model_validate(saved.metadata["context_output"])
    assert len(saved.content) < 2000
    assert ref.source_id in saved.content
    restored = archive.hydrate(saved)
    assert restored.content == large_result().content
    assert restored.metadata["workspace_digest"] == "f" * 64
    ctx.scratch["context_sources"] = {ref.source_id: ref.model_dump()}
    full = archive.read(ref)
    pages = [
        json.loads(
            read_context_source(
                ctx, ReadContextSource(source_id=ref.source_id, offset=i, limit=137)
            )
        )["content"]
        for i in range(0, len(full), 137)
    ]
    assert "".join(pages) == full
    with pytest.raises(ToolError, match="identity"):
        OutputArchive(settings, "other_run").read(ref)
    with pytest.raises(ToolError, match="authorized"):
        read_context_source(ctx, ReadContextSource(source_id="out_unknown"))


def test_archive_corruption_and_quota_fail_explicitly(settings, ctx):
    archive = OutputArchive(settings, ctx.run_id)
    saved = archive.store(large_result())
    ref = OutputRef.model_validate(saved.metadata["context_output"])
    (archive.root / ref.key).write_text("corrupted", encoding="utf-8")
    with pytest.raises(ToolError, match="corrupted"):
        archive.hydrate(saved)
    settings.context_archive_file_bytes = 100
    with pytest.raises(ToolError, match="limit"):
        archive.store(large_result())


def test_archive_does_not_apply_trace_length_truncation(settings, ctx):
    value = large_result()
    value.content += "\napi_key=sk-sensitive\nFINAL_MARKER"
    archive = OutputArchive(settings, ctx.run_id)
    restored = archive.hydrate(archive.store(value))
    assert "sk-sensitive" not in restored.content
    assert restored.content.endswith("FINAL_MARKER")
    assert len(restored.content) > 2000


def test_large_secret_like_output_does_not_bypass_archive_after_redaction(settings, ctx):
    archive = OutputArchive(settings, ctx.run_id)
    raw = ToolResult(call_id="hex", tool="read_file", ok=True, content="a" * 20000)
    stored = archive.store(raw)
    assert stored.metadata["context_output"]
    assert "a" * 1000 not in stored.model_dump_json()
    assert archive.hydrate(stored).content == "[REDACTED]"


def test_disabling_archive_writer_keeps_existing_reader_working(settings, ctx):
    archive = OutputArchive(settings, ctx.run_id)
    saved = archive.store(large_result())
    settings.context_archive_enabled = False
    assert archive.hydrate(saved).content == large_result().content
    assert archive.store(saved) == saved
    assert not archive.store(large_result()).metadata.get("context_output")


def test_tool_result_checkpoint_and_durable_intent_only_contain_refs(ctx, settings, tmp_path):
    settings.context_output_threshold = 100
    body = "large output row !\n" * 3000
    ctx.workspace.write("big.txt", body)
    deps = Deps(
        settings=settings,
        llm=ScriptedClient.demo(),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
        tool_names=["read_file"],
    )
    nodes = Nodes(deps)
    state = initial_state(ctx.run_id, "read")
    state["messages"] = [
        AIMessage(
            content="", tool_calls=[{"id": "big", "name": "read_file", "args": {"path": "big.txt"}}]
        )
    ]
    result = nodes.tools(state)
    assert result["last_results"][0].metadata["context_output"]
    assert body[:5000] not in str(result)
    graph = StateGraph(AgentState)
    graph.add_node("save", lambda _: result)
    graph.set_entry_point("save")
    graph.add_edge("save", END)
    config = {"configurable": {"thread_id": ctx.run_id}}
    path = tmp_path / "cp.sqlite"
    with sqlite3.connect(path, check_same_thread=False) as conn:
        compiled = graph.compile(checkpointer=SqliteSaver(conn))
        compiled.invoke(state, config, durability="sync")
    with sqlite3.connect(path, check_same_thread=False) as conn:
        restored = graph.compile(checkpointer=SqliteSaver(conn)).get_state(config).values
    ref_result = restored["last_results"][0]
    complete = OutputArchive(settings, ctx.run_id).hydrate(ref_result).content
    assert complete.startswith("big.txt (lines 1-3000 of 3000)")
    assert complete.count("large output row !") == 3000
    assert complete.endswith("3000| large output row !")
    assert isinstance(restored["messages"][-1], ToolMessage)


def test_run_lock_refuses_another_owner_and_releases(settings):
    with (
        run_lock(settings.trace_dir, "same_run"),
        pytest.raises(Timeout),
        run_lock(settings.trace_dir, "same_run"),
    ):
        pass
    with run_lock(settings.trace_dir, "same_run"):
        pass


def test_run_lock_is_released_after_owner_process_is_terminated(settings):
    code = (
        "import os, signal, sys; from pathlib import Path; "
        "from agent.context.ownership import run_lock; "
        "lock=run_lock(Path(sys.argv[1]),'process_owner'); lock.acquire(); "
        "print('locked',flush=True); input(); "
        "os.kill(os.getpid(), signal.SIGTERM)"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(settings.trace_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "locked"
        with pytest.raises(Timeout), run_lock(settings.trace_dir, "process_owner"):
            pass
        # On Windows Popen may refer to the venv launcher rather than the lock owner.
        # Kill the interpreter without unwinding its lock context or running cleanup.
        process.communicate("kill\n", timeout=10)
        assert process.returncode not in (None, 0)
        with run_lock(settings.trace_dir, "process_owner"):
            pass
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        process.stdin.close()
        process.stdout.close()


def test_archived_side_effect_result_replays_without_executing_again(ctx, settings):
    settings.context_output_threshold = 200
    deps = Deps(
        settings=settings,
        llm=ScriptedClient.demo(),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
        tool_names=["run_python"],
    )
    nodes = Nodes(deps)
    code = (
        "from pathlib import Path; p=Path('counter.txt'); "
        "p.write_text(str(int(p.read_text())+1) if p.exists() else '1'); "
        "print('output row !' * 3000)"
    )
    state = initial_state(ctx.run_id, "execute once")
    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[{"id": "execute_once", "name": "run_python", "args": {"code": code}}],
        )
    ]
    first = nodes.tools(state)
    ref = OutputRef.model_validate(first["last_results"][0].metadata["context_output"])
    post = nodes.tools._intent_path().read_text("utf-8")
    assert ref.source_id in post
    assert "output row !" * 1000 not in post
    second = nodes.tools(state)
    assert second["last_results"][0].metadata["context_output"] == ref.model_dump()
    assert ctx.workspace.read("counter.txt") == "1"
    (OutputArchive(settings, ctx.run_id).root / ref.key).unlink()
    with pytest.raises(ToolError, match="unavailable"):
        nodes.tools(state)
    assert ctx.workspace.read("counter.txt") == "1"


def test_inline_result_durable_replay_does_not_use_trace_truncation(ctx, settings):
    deps = Deps(
        settings=settings,
        llm=ScriptedClient.demo(),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
        tool_names=["run_python"],
    )
    nodes = Nodes(deps)
    state = initial_state(ctx.run_id, "preserve result")
    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "inline",
                    "name": "run_python",
                    "args": {"code": "print('complete row !' * 400); print('LAST_ROW')"},
                }
            ],
        )
    ]
    first = nodes.tools(state)["last_results"][0]
    assert len(first.content) > 2000 and not first.metadata.get("context_output")
    replay = nodes.tools(state)["last_results"][0]
    assert replay.content == first.content
    assert replay.content.endswith("LAST_ROW")
