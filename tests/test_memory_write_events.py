"""A successful memory.write event represents a completed persistent write."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage

from agent.graph.nodes import Deps, Nodes
from agent.graph.state import initial_state
from agent.llm.scripted import ScriptedClient
from agent.memory.audit import read_memory_audit
from agent.memory.manual import (
    approve_candidate,
    remember_project_fact,
    revise_project_fact,
    submit_agent_candidate,
)
from agent.observability.events import EventBus, EventType
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace
from tests.ov_fakes import FakeOpenViking, make_settings, make_store


def _writes(path: Path) -> list[str]:
    return [
        entry.data["memory_id"]
        for entry in read_memory_audit(path)
        if entry.type == EventType.MEMORY_WRITE.value
    ]


def test_manual_add_update_and_noop_audit_only_actual_writes(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)
    audit = tmp_path / "audit"
    first = remember_project_fact(
        store,
        settings,
        description="Test runner",
        content="This project uses pytest for tests.",
        audit_dir=audit,
    )
    duplicate = remember_project_fact(
        store,
        settings,
        description="Test runner",
        content="This project uses pytest for tests.",
        audit_dir=audit,
    )
    updated = remember_project_fact(
        store,
        settings,
        description="Test runner",
        content="This project now uses unittest for tests.",
        audit_dir=audit,
    )

    assert [first.status, duplicate.status, updated.status] == ["done"] * 3
    assert first.memory_id == duplicate.memory_id == updated.memory_id
    assert len(fake.write_calls) == 2
    assert _writes(audit) == [first.memory_id, first.memory_id]


def test_conflict_with_existing_id_does_not_emit_success_audit(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)
    audit = tmp_path / "audit"
    first = remember_project_fact(
        store,
        settings,
        description="CI test runner",
        content="CI uses pytest to run tests.",
        audit_dir=audit,
    )
    conflict = remember_project_fact(
        store,
        settings,
        description="CI test runner",
        content="CI uses unittest to run tests.",
        source_kind="tool_observation",
        audit_dir=audit,
    )

    assert conflict.status == "conflict"
    assert conflict.memory_id == first.memory_id
    assert _writes(audit) == [first.memory_id]


def test_retryable_then_success_emits_one_write(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    fake.fail_writes = 1
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)
    audit = tmp_path / "audit"
    kwargs = {
        "description": "Test command",
        "content": "Run pytest -q for this project.",
        "operation_id": "audit-retry",
        "audit_dir": audit,
    }

    first = remember_project_fact(store, settings, **kwargs)
    assert first.status == "retryable"
    assert first.memory_id is not None
    assert _writes(audit) == []
    second = remember_project_fact(store, settings, **kwargs)
    assert second.status == "done"
    assert _writes(audit) == [second.memory_id]


def test_revised_fact_replay_does_not_duplicate_write_event(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)
    audit = tmp_path / "audit"
    first = remember_project_fact(
        store,
        settings,
        description="Test command",
        content="Run pytest for this project.",
    )
    assert first.memory_id is not None
    kwargs = {
        "expected_version": 1,
        "content": "Run pytest -q for this project.",
        "operation_id": "audit-revision",
        "audit_dir": audit,
    }

    revised = revise_project_fact(store, settings, first.memory_id, **kwargs)
    replay = revise_project_fact(store, settings, first.memory_id, **kwargs)

    assert revised.status == "done"
    assert replay.status in {"done", "conflict"}
    assert _writes(audit) == [first.memory_id]


def test_agent_remember_candidate_does_not_emit_write_event(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)
    bus = EventBus("run-candidate")
    ctx = ToolContext(
        workspace=Workspace(settings.workspace_root),
        settings=settings,
        run_id="run-candidate",
        memory=store,
        memory_project=settings.memory_project,
        events=bus,
    )
    node = Nodes(
        Deps(
            settings=settings,
            llm=ScriptedClient.demo(),
            registry=registry,
            ctx=ctx,
            bus=bus,
            tool_names=["remember"],
        )
    ).tools
    state = initial_state("run-candidate", "record reusable test guidance")
    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "remember-1",
                    "name": "remember",
                    "args": {
                        "description": "Test command",
                        "content": "Run pytest -q for this project.",
                        "type": "project",
                    },
                }
            ],
        )
    ]

    result = node(state)

    assert result["last_results"][0].ok
    assert store.list_facts(scope=store.scope_for({"project": settings.memory_project})) == []
    assert EventType.MEMORY_WRITE not in [event.type for event in bus.history()]


def test_candidate_approval_audits_success_but_not_retry_or_repeat(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    fake.fail_writes = 1
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)
    candidate = submit_agent_candidate(
        store,
        settings,
        run_id="run-approval",
        description="Test command",
        content="Run pytest -q for this project.",
    )

    retry = approve_candidate(store, settings, candidate.candidate_id)
    assert retry.status == "retryable"
    assert _writes(settings.trace_dir) == []
    done = approve_candidate(store, settings, candidate.candidate_id)
    repeat = approve_candidate(store, settings, candidate.candidate_id)

    assert done.status == "done"
    assert repeat.status == "noop"
    assert _writes(settings.trace_dir) == [done.memory_id]
