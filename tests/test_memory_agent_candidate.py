"""The Agent can propose memory, but only candidate approval can activate it."""

from pathlib import Path

from ov_fakes import FakeOpenViking, make_settings, make_store

from agent.memory.manual import approve_candidate, list_candidates
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace
from agent.types import ToolCall


def _context(tmp_path: Path):
    settings = make_settings(tmp_path, project="agent-project")
    store = make_store(settings, FakeOpenViking())
    ctx = ToolContext(
        workspace=Workspace(settings.workspace_root),
        settings=settings,
        run_id="run-agent-memory",
        memory=store,
        memory_project="agent-project",
    )
    return settings, store, ctx


def test_remember_tool_only_creates_candidate_until_approval(tmp_path: Path) -> None:
    settings, store, ctx = _context(tmp_path)
    result = registry.invoke(
        ToolCall(
            name="remember",
            arguments={
                "description": "Project test command",
                "content": "Run the project test suite with pytest -q.",
                "type": "project",
            },
        ),
        ctx,
    )

    assert result.ok
    candidates = list_candidates(store, settings, project="agent-project")
    assert len(candidates) == 1
    assert candidates[0].source_kind == "inference"
    scope = store.scope_for({"project": "agent-project"})
    assert store.list_facts(scope=scope) == []

    approved = approve_candidate(
        store, settings, candidates[0].candidate_id, project="agent-project"
    )
    assert approved.status == "done"
    assert len(store.list_facts(scope=scope)) == 1


def test_inferred_user_fact_cannot_be_activated(tmp_path: Path) -> None:
    settings, store, ctx = _context(tmp_path)
    result = registry.invoke(
        ToolCall(
            name="remember",
            arguments={
                "description": "Inferred user preference",
                "content": "The user probably prefers terse test output.",
                "type": "user",
            },
        ),
        ctx,
    )
    assert result.ok
    [candidate] = list_candidates(store, settings, project="agent-project")

    approved = approve_candidate(
        store, settings, candidate.candidate_id, project="agent-project"
    )
    assert approved.status == "rejected"
    assert approved.reason_code == "explicit_user_statement_required"
    assert store.list_facts(scope=store.scope_for({"project": "agent-project"})) == []
