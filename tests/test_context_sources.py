"""Ground snapshots must be revalidated at the actual Plan/Act boundary."""

import hashlib
import os
import sqlite3

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.graph.nodes.actor import ActorNode
from agent.graph.nodes.common import Deps
from agent.graph.nodes.ground import GroundNode
from agent.graph.nodes.planning import PlanningNodes
from agent.graph.state import AgentState, initial_state
from agent.graph.verification_types import VerificationKind, VerificationResult
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.rag.retriever import Retriever
from agent.rag.store import InMemoryChunkStore
from agent.tools import registry
from agent.types import Plan, RetrievedChunk, Step
from agent.workspace.watcher import WorkspaceWatcher


def _deps(ctx, settings):
    return Deps(
        settings=settings,
        llm=ScriptedClient(queue=[]),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
    )


def test_legacy_memory_without_identity_is_not_injected(ctx, settings):
    deps = _deps(ctx, settings)
    state = initial_state(ctx.run_id, "keep original goal")
    state["plan"] = Plan(goal=state["task"], steps=[Step(description="inspect")])
    state["memories"] = "revoked legacy preference"
    del state["memory_fact_ids"]
    updates = ActorNode(deps)(state)
    assert "revoked legacy preference" not in updates["memories"]
    prompt = "\n".join(str(m.content) for m in deps.llm.calls[0]["messages"])
    assert "revoked legacy preference" not in prompt
    assert "keep original goal" in prompt
    assert any(
        e.data.get("reason_code") == "legacy_memory_without_sources" for e in deps.bus.history()
    )


def _chunk(ctx, name, text):
    (ctx.workspace.root / name).write_text(text, encoding="utf-8")
    return RetrievedChunk(
        id=name,
        source=name,
        text=text,
        score=1,
        metadata={
            "source_kind": "file",
            "source_root": str(ctx.workspace.root),
            "source_digest": hashlib.sha256(text.encode()).hexdigest(),
        },
    )


def _state(ctx, chunks):
    state = initial_state(ctx.run_id, "inspect current source")
    state["plan"] = Plan(goal=state["task"], steps=[Step(description="inspect")])
    state["retrieved_chunks"] = chunks
    state["context"] = "\n".join(c.text for c in chunks)
    return state


@pytest.mark.parametrize("change", ["same_stat", "deleted", "other_workspace"])
def test_act_revalidates_each_chunk_and_keeps_unaffected_sources(ctx, settings, change):
    deps = _deps(ctx, settings)
    stale = _chunk(ctx, "changed.py", "OLD_SOURCE")
    fresh = _chunk(ctx, "kept.py", "KEEP_SOURCE")
    state = _state(ctx, [stale, fresh])
    path = ctx.workspace.root / "changed.py"
    if change == "same_stat":
        stamp = path.stat()
        path.write_text("NEW_SOURCE", encoding="utf-8")
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    elif change == "deleted":
        path.unlink()
    else:
        stale.metadata["source_root"] = str(ctx.workspace.root.parent)

    updates = ActorNode(deps)(state)

    prompt = "\n".join(str(m.content) for m in deps.llm.calls[0]["messages"])
    assert "OLD_SOURCE" not in prompt
    assert "KEEP_SOURCE" in prompt
    assert [c.id for c in updates["retrieved_chunks"]] == [fresh.id]
    assert updates["citations"] == [fresh.citation()]
    invalidations = [e for e in deps.bus.history() if e.type.value == "context.source_invalidated"]
    assert len(invalidations) == 1
    assert invalidations[0].data["source_id"] == stale.id
    assert "OLD_SOURCE" not in str(invalidations[0].data)
    assert state["retrieved_chunks"] == [stale, fresh]  # input state is not mutated


def test_ground_stores_structured_sources_and_plan_rechecks_them(ctx, settings, embedder):
    deps = _deps(ctx, settings)
    chunk = _chunk(ctx, "example.py", "GROUND_SNAPSHOT")
    deps.retriever = Retriever(InMemoryChunkStore(), embedder, workspace=ctx.workspace.root)
    deps.retriever.search = lambda _task: [chunk]
    state = initial_state(ctx.run_id, "inspect")
    state.update(GroundNode(deps)(state))
    assert state["retrieved_chunks"] == [chunk]
    deps.llm.queue = [LLMResponse(text='{"steps":[{"description":"inspect"}]}')]
    (ctx.workspace.root / "example.py").write_text("UPDATED_SOURCE", encoding="utf-8")

    updates = PlanningNodes(deps).plan(state)

    assert "GROUND_SNAPSHOT" not in str(deps.llm.calls)
    assert updates["retrieved_chunks"] == []
    assert updates["context"] == ""


def test_source_metadata_survives_checkpoint_and_revalidates_on_restore(ctx, settings, tmp_path):
    state = _state(ctx, [_chunk(ctx, "restored.py", "CHECKPOINT_SOURCE")])
    graph = StateGraph(AgentState)
    graph.add_node("save", lambda _state: {})
    graph.set_entry_point("save")
    graph.add_edge("save", END)
    path = tmp_path / "context.sqlite"
    config = {"configurable": {"thread_id": ctx.run_id}}
    with sqlite3.connect(path, check_same_thread=False) as conn:
        graph.compile(checkpointer=SqliteSaver(conn)).invoke(state, config=config)
    (ctx.workspace.root / "restored.py").write_text("EXTERNAL_EDIT", encoding="utf-8")
    deps = _deps(ctx, settings)
    with sqlite3.connect(path, check_same_thread=False) as conn:
        restored = graph.compile(checkpointer=SqliteSaver(conn)).get_state(config).values
        updates = ActorNode(deps)(restored)
    assert updates["retrieved_chunks"] == []
    assert "CHECKPOINT_SOURCE" not in str(deps.llm.calls)


def test_legacy_context_without_provenance_is_not_reinjected(ctx, settings):
    deps = _deps(ctx, settings)
    state = _state(ctx, [])
    state.pop("retrieved_chunks", None)
    state["context"] = "UNVERIFIABLE_LEGACY_SOURCE"
    updates = ActorNode(deps)(state)
    assert "UNVERIFIABLE_LEGACY_SOURCE" not in str(deps.llm.calls)
    assert updates["context"] == ""
    assert any(
        e.data.get("reason_code") == "legacy_context_without_sources" for e in deps.bus.history()
    )


def test_act_refreshes_workspace_before_classifying_old_failure(ctx, settings):
    deps = _deps(ctx, settings)
    state = _state(ctx, [_chunk(ctx, "app.py", "BEFORE")])
    watcher = WorkspaceWatcher(ctx.workspace.root, record_path=settings.trace_dir / "watcher.jsonl")
    ctx.scratch["workspace_watcher"] = watcher
    state["workspace_version"] = watcher.workspace_version
    state["workspace_digest"] = watcher.workspace_digest
    state["evidence"] = [
        VerificationResult(
            id="original-failure",
            check_id="tests",
            kind=VerificationKind.TESTS,
            command=["pytest"],
            status="failed",
            exit_code=1,
            produced_at=1,
            workspace_version=watcher.workspace_version,
            files_digest=watcher.workspace_digest,
        )
    ]
    path = ctx.workspace.root / "app.py"
    stamp = path.stat()
    path.write_text("AFTER!", encoding="utf-8")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    updates = ActorNode(deps)(state)

    assert updates["workspace_version"] == state["workspace_version"] + 1
    assert updates["retrieved_chunks"] == []
    prompt = "\n".join(str(m.content) for m in deps.llm.calls[0]["messages"])
    assert "[historical] evidence_id=original-failure" in prompt
    assert "resolved_by=" not in prompt
