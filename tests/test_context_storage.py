import json
import sqlite3

import pytest
from filelock import Timeout
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.context.archive import OutputArchive
from agent.context.ownership import run_lock
from agent.context.storage import calibration_report, cleanup_run, storage_stats
from agent.graph.state import AgentState, initial_state
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.types import RunStatus, ToolResult


def save_run(settings, ctx, *, terminal=True):
    state = initial_state(ctx.run_id, "task", trusted_run={"workspace": str(ctx.workspace.root)})
    state.update(
        status=RunStatus.SUCCEEDED if terminal else RunStatus.ACTING,
        run_ended=terminal,
        finished=terminal,
    )
    archived = OutputArchive(settings, ctx.run_id).store(
        ToolResult(
            call_id="saved", tool="read_file", ok=True, content="historical result row\n" * 2000
        )
    )
    ref = archived.metadata["context_output"]
    state["context_sources"] = {ref["source_id"]: ref}
    graph = StateGraph(AgentState)
    graph.add_node("save", lambda _: {})
    graph.set_entry_point("save")
    graph.add_edge("save", END)
    settings.trace_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(
        settings.trace_dir / "checkpoints.sqlite", check_same_thread=False
    ) as conn:
        graph.compile(checkpointer=SqliteSaver(conn)).invoke(
            state, {"configurable": {"thread_id": ctx.run_id}}, durability="sync"
        )
    return ref


def test_cleanup_preview_then_execute_is_idempotent_and_preserves_other_run(settings, ctx):
    ref = save_run(settings, ctx)
    sibling = OutputArchive(settings, "other_run").store(
        ToolResult(
            call_id="other", tool="read_file", ok=True, content="other retained row\n" * 2000
        )
    )
    before = storage_stats(settings.trace_dir)
    assert before["checkpoint_rows"] > 0
    preview = cleanup_run(settings, ctx.run_id)
    assert preview["eligible"] and preview["preview"]
    assert OutputArchive(settings, ctx.run_id).root.joinpath(ref["key"]).exists()
    assert cleanup_run(settings, ctx.run_id, execute=True)["deleted"]
    assert cleanup_run(settings, ctx.run_id, execute=True)["deleted"]
    assert not OutputArchive(settings, ctx.run_id).root.exists()
    assert (
        OutputArchive(settings, "other_run").hydrate(sibling).content.count("other retained row")
        == 2000
    )
    after = storage_stats(settings.trace_dir)
    assert after["checkpoint_rows"] == 0
    assert after["archive_bytes"] < before["archive_bytes"]
    with pytest.raises(ValueError, match="cleanup"):
        Agent(settings=settings, llm=ScriptedClient.demo()).run(
            "restart", run_id=ctx.run_id, workspace=ctx.workspace.root
        )


def test_cleanup_refuses_active_run_and_current_owner(settings, ctx):
    save_run(settings, ctx, terminal=False)
    assert cleanup_run(settings, ctx.run_id, execute=True)["reason"] == "active_or_resumable"
    with run_lock(settings.trace_dir, ctx.run_id), pytest.raises(Timeout):
        cleanup_run(settings, ctx.run_id, execute=True)


def test_cleanup_retries_after_checkpoint_deleted_but_files_remain(settings, ctx, monkeypatch):
    save_run(settings, ctx)
    import agent.context.storage as storage

    original = storage.shutil.rmtree

    def fail(path):
        raise OSError("injected interrupted file deletion")

    monkeypatch.setattr(storage.shutil, "rmtree", fail)
    with pytest.raises(OSError, match="injected"):
        cleanup_run(settings, ctx.run_id, execute=True)
    monkeypatch.setattr(storage.shutil, "rmtree", original)
    assert cleanup_run(settings, ctx.run_id, execute=True)["deleted"]


def test_cleanup_rejects_traversal_before_creating_state(settings):
    with pytest.raises(ValueError, match="run_id"):
        cleanup_run(settings, "../other", execute=True)


def test_calibration_groups_by_model_protocol_and_never_reduces_safety(tmp_path):
    events = [
        {
            "type": "context.usage",
            "data": {
                "model": "flash",
                "protocol": protocol,
                "counter_version": "v1",
                "counting_mode": "official",
                "actual_input": actual,
                "counted_input": counted,
            },
        }
        for protocol, actual, counted in (
            ("chat", 120, 100),
            ("chat", 80, 100),
            ("responses", 600, 100),
        )
    ]
    (tmp_path / "run.jsonl").write_text("\n".join(json.dumps(e) for e in events), "utf-8")
    report = calibration_report(tmp_path, safety=256)
    chat = report["groups"]["flash:chat:v1"]
    assert chat["samples"] == 2 and chat["recommended_safety"] == 276
    assert report["groups"]["flash:responses:v1"]["recommended_safety"] == 756
