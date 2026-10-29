"""MEM-001: Actor memories stay pending until the program gate settles them."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from agent.graph.state import initial_state
from agent.graph.verification import CheckSpec, CompletionGate, collect_submission_candidate
from agent.memory.embeddings import HashingEmbedder
from agent.memory.governance import memory_project, run_governance, run_scope
from agent.memory.store import source_digest
from agent.rag.retriever import Retriever
from agent.rag.store import InMemoryChunkStore
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.types import Plan, Step, StepStatus, ToolCall
from agent.workspace.watcher import WorkspaceWatcher


def _call(name: str, **arguments: object) -> ToolCall:
    return ToolCall(name=name, arguments=arguments)


def _gate(ctx: ToolContext, *, value: int) -> tuple[CompletionGate, dict]:
    ctx.workspace.write("answer.py", f"VALUE = {value}\n")
    ctx.scratch["workspace_watcher"] = WorkspaceWatcher(
        ctx.workspace.root,
        record_path=ctx.settings.trace_dir / "memory-gate.workspace.jsonl",
    )
    check = CheckSpec(
        check_id="required_value", name="Value check", source="task_meta",
        tool="run_command",
        command_template=[sys.executable, "-c", "from answer import VALUE; assert VALUE == 42"],
    )
    state = initial_state(ctx.run_id, "deliver")
    state["plan"] = Plan(
        goal="deliver",
        steps=[Step(description="submit_result", expected_tool="submit_result",
                    status=StepStatus.DONE)],
    )
    return CompletionGate(ctx, [check]), state


def _submit(ctx: ToolContext, state: dict) -> None:
    result = registry.invoke(
        _call("submit_result", summary="checked answer", artifacts=["answer.py"]), ctx,
    )
    assert result.ok, result.error
    state.update(collect_submission_candidate(ctx, state))
    state["last_results"] = [result]


def test_actor_candidate_activates_only_after_trusted_gate(ctx: ToolContext) -> None:
    gate, state = _gate(ctx, value=42)
    written = registry.invoke(
        _call("remember", text="The answer helper returns the verified value 42"), ctx,
    )
    assert written.ok, written.error
    governed = run_governance(ctx)
    scope = run_scope(ctx)
    pending = governed.pending_for_run(run_id=ctx.run_id, scope=scope)
    assert len(pending) == 1
    assert pending[0].metadata["evidence_ids"] == []
    assert governed.recall("answer helper", scope=scope) == []

    _submit(ctx, state)
    outcome = gate.evaluate(state, execute=True)
    assert outcome["completion"].allowed
    assert outcome["completion"].evidence_ids
    assert governed.pending_for_run(run_id=ctx.run_id, scope=scope) == []
    recalled = governed.recall("answer helper", scope=scope)
    assert [item.id for item in recalled] == [pending[0].id]
    assert recalled[0].metadata["evidence_ids"] == outcome["completion"].evidence_ids


def test_failed_verification_rejects_actor_candidate(ctx: ToolContext) -> None:
    gate, state = _gate(ctx, value=0)
    written = registry.invoke(
        _call("remember", text="The answer helper returns the unverified value 0"), ctx,
    )
    assert written.ok, written.error
    governed = run_governance(ctx)
    scope = run_scope(ctx)
    pending = governed.pending_for_run(run_id=ctx.run_id, scope=scope)
    assert len(pending) == 1

    _submit(ctx, state)
    outcome = gate.evaluate(state, execute=True, final=True)
    assert not outcome["completion"].allowed
    assert governed.pending_for_run(run_id=ctx.run_id, scope=scope) == []
    assert governed.recall("answer helper", scope=scope) == []
    rejected = governed.backend.list(scope=scope, statuses=["rejected"])
    assert [item.id for item in rejected] == [pending[0].id]


def test_trusted_user_preference_remains_directly_active(ctx: ToolContext) -> None:
    governed = run_governance(ctx)
    scope = run_scope(ctx)
    memory_id = governed.add(
        "Always show concise test output for this project",
        kind="preference", scope=scope, source="user", subject="test-output",
    )
    assert [item.id for item in governed.recall("concise test output", scope=scope)] == [
        memory_id,
    ]


def test_actor_preference_requires_subject_and_waits_for_gate(ctx: ToolContext) -> None:
    governed = run_governance(ctx)
    scope = run_scope(ctx)
    old = governed.add(
        "Always show concise test output", kind="preference", scope=scope,
        source="user", subject="test-output",
    )
    missing = registry.invoke(_call(
        "remember", text="Always use detailed test output", kind="preference",
    ), ctx)
    assert not missing.ok
    assert governed.pending_for_run(run_id=ctx.run_id, scope=scope) == []

    written = registry.invoke(_call(
        "remember", text="Always use detailed test output", kind="preference",
        subject="test-output",
    ), ctx)
    assert written.ok, written.error
    pending = governed.pending_for_run(run_id=ctx.run_id, scope=scope)
    assert len(pending) == 1
    assert pending[0].metadata["subject"] == "test-output"
    assert [record.id for record in governed.backend.list(
        scope=scope, statuses=["active"],
    )] == [old]

    assert governed.activate(pending[0].id, evidence_ids=["trusted_check"])
    assert [record.id for record in governed.backend.list(
        scope=scope, statuses=["active"],
    )] == [pending[0].id]
    assert [record.id for record in governed.backend.list(
        scope=scope, statuses=["superseded"],
    )] == [old]


def test_volatile_fact_requires_matching_source_digest(ctx: ToolContext) -> None:
    ctx.workspace.write("source.py", "VALUE = 42\n")
    written = registry.invoke(
        _call("remember", text="source.py defines the answer as 42",
              kind="fact", source_path="source.py"), ctx,
    )
    assert written.ok, written.error
    governed = run_governance(ctx)
    pending = governed.pending_for_run(run_id=ctx.run_id, scope=run_scope(ctx))
    assert len(pending) == 1
    assert governed.activate(pending[0].id, evidence_ids=["trusted_check"])

    no_source = registry.invoke(_call("recall", query="answer 42"), ctx)
    assert "source.py defines" not in no_source.content
    matched = registry.invoke(
        _call("recall", query="answer 42", source_path="source.py"), ctx,
    )
    assert "source.py defines" in matched.content
    ctx.workspace.write("source.py", "VALUE = 43\n")
    stale = registry.invoke(
        _call("recall", query="answer 42", source_path="source.py"), ctx,
    )
    assert "source.py defines" not in stale.content
    ctx.workspace.write("source.py", "VALUE = 42\n")
    reverted = registry.invoke(
        _call("recall", query="answer 42", source_path="source.py"), ctx,
    )
    assert "source.py defines" not in reverted.content
    assert [record.id for record in governed.backend.list(
        scope=run_scope(ctx), statuses=["superseded"],
    )] == [pending[0].id]


def test_retrieval_scan_invalidates_memory_before_source_revert(ctx: ToolContext) -> None:
    ctx.workspace.write("source.py", "VALUE = 42\n")
    path = ctx.workspace.root / "source.py"
    scope = {**run_scope(ctx), "source_path": "source.py", "source_digest": source_digest(path)}
    governed = run_governance(ctx)
    memory_id = governed.add(
        "source.py defines the answer as 42", kind="fact", scope=scope,
        source="tool", status="active",
    )
    watcher = WorkspaceWatcher(
        ctx.workspace.root, record_path=ctx.settings.trace_dir / "retrieval-memory.workspace.jsonl",
    )
    retriever = Retriever(InMemoryChunkStore(), HashingEmbedder(32)).for_workspace(
        ctx.workspace.root, watcher,
    )

    def on_files_changed(change):
        governed.invalidate_sources(
            scope=run_scope(ctx), changed_paths=change.changed_paths,
        )
        retriever.on_files_changed(change)

    retriever.change_callback = on_files_changed
    ctx.workspace.write("source.py", "VALUE = 43\n")
    assert retriever.search("answer") == []
    ctx.workspace.write("source.py", "VALUE = 42\n")
    assert memory_id not in {record.id for record in governed.recall("answer", scope=scope)}
    assert [record.id for record in governed.backend.list(
        scope=run_scope(ctx), statuses=["superseded"],
    )] == [memory_id]


def test_project_identity_uses_explicit_id_or_canonical_root(tmp_path: Path) -> None:
    root = tmp_path / "project"
    assert memory_project(root, explicit=" aca ") == "aca"
    assert memory_project(root) == os.path.normcase(str(root.resolve()))
