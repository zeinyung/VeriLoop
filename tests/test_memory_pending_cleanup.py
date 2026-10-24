"""MEM-PENDING-001: terminal runs settle candidates; paused runs keep them."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from agent.cli import app
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.memory.governance import MemoryGovernance
from agent.types import RunStatus


class FakeGraph:
    """Fake graph outcome; Agent.run lifecycle and real governance still execute."""

    def __init__(self, outcome):
        self.outcome = outcome

    def invoke(self, *_args, **_kwargs):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.mark.parametrize("outcome, expected", [
    pytest.param({"status": RunStatus.FAILED}, RunStatus.FAILED, id="failed"),
    pytest.param(RuntimeError("fake graph crashed"), RunStatus.ABORTED, id="crashed"),
])
def test_fake_terminal_run_rejects_only_its_pending_candidates(
    monkeypatch, settings, memory, tmp_path, outcome, expected,
):
    governed = MemoryGovernance(memory)
    target = governed.add(
        "candidate awaiting failed run", scope={"project": "aca"},
        source="tool", run_id="run-target",
    )
    other = governed.add(
        "candidate awaiting another run", scope={"project": "aca"},
        source="tool", run_id="run-other",
    )
    monkeypatch.setattr("agent.loop.build_graph", lambda *_args, **_kwargs: FakeGraph(outcome))

    result = Agent(
        settings=settings, llm=ScriptedClient.demo(), memory=memory, trace=False,
    ).run("fake terminal cleanup", run_id="run-target", workspace=tmp_path / "ws",
          project="aca")

    assert result.status is expected
    assert [record.id for record in memory.list(
        scope={"project": "aca"}, statuses=["rejected"],
    )] == [target]
    assert [record.id for record in governed.pending_for_run(
        run_id="run-other", scope={"project": "aca"},
    )] == [other]


def test_fake_approval_pause_keeps_pending_for_resume(
    monkeypatch, settings, memory, tmp_path,
):
    governed = MemoryGovernance(memory)
    target = governed.add(
        "candidate before approval pause", scope={"project": "aca"},
        source="tool", run_id="run-paused",
    )
    monkeypatch.setattr("agent.loop.build_graph", lambda *_args, **_kwargs: FakeGraph(
        {"__interrupt__": [{"call_id": "approval-1"}]},
    ))

    result = Agent(
        settings=settings, llm=ScriptedClient.demo(), memory=memory, trace=False,
    ).run("fake approval pause", run_id="run-paused", workspace=tmp_path / "ws",
          project="aca")

    assert result.status is RunStatus.ACTING
    assert [record.id for record in governed.pending_for_run(
        run_id="run-paused", scope={"project": "aca"},
    )] == [target]


def test_fake_terminal_cleanup_failure_is_reported(
    monkeypatch, settings, memory, tmp_path,
):
    # fake: force the persistence update to fail after the graph reaches FAILED.
    governed = MemoryGovernance(memory)
    target = governed.add(
        "candidate whose rejection fails", scope={"project": "aca"},
        source="tool", run_id="run-target",
    )
    original_update = memory.update
    monkeypatch.setattr(memory, "update", lambda memory_id, **kwargs: (
        False if memory_id == target and kwargs.get("status") == "rejected"
        else original_update(memory_id, **kwargs)
    ))
    monkeypatch.setattr("agent.loop.build_graph", lambda *_args, **_kwargs: FakeGraph(
        {"status": RunStatus.FAILED},
    ))

    result = Agent(
        settings=settings, llm=ScriptedClient.demo(), memory=memory, trace=False,
    ).run("fake cleanup failure", run_id="run-target", workspace=tmp_path / "ws",
          project="aca")

    assert result.status is RunStatus.FAILED
    assert "memory cleanup failed" in result.error
    assert [record.id for record in governed.pending_for_run(
        run_id="run-target", scope={"project": "aca"},
    )] == [target]


def test_cli_fake_store_rejects_explicit_abandoned_run(monkeypatch, settings, memory):
    # fake: replace persistence only; CLI validation and governance execute normally.
    governed = MemoryGovernance(memory)
    project = "aca"
    target = governed.add(
        "candidate from abandoned run", scope={"project": project},
        source="tool", run_id="run-abandoned",
    )
    memory.backend = "pg"
    monkeypatch.setattr("agent.cli.get_settings", lambda: settings.model_copy(
        update={"memory_backend": "pg"},
    ))
    monkeypatch.setattr("agent.memory.store.build_memory_store", lambda _settings: memory)

    result = CliRunner().invoke(app, [
        "memory", "reject-pending", "run-abandoned", "--project", project,
    ])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["rejected"] == [target]
    assert governed.pending_for_run(run_id="run-abandoned", scope={"project": project}) == []


def test_cli_fake_fallback_refuses_to_report_cleanup(monkeypatch, settings, memory):
    # fake: a pg configuration with an unavailable durable store returns an in-memory store.
    governed = MemoryGovernance(memory)
    target = governed.add(
        "candidate from abandoned run", scope={"project": "aca"},
        source="tool", run_id="run-abandoned",
    )
    monkeypatch.setattr("agent.cli.get_settings", lambda: settings.model_copy(
        update={"memory_backend": "pg"},
    ))
    monkeypatch.setattr("agent.memory.store.build_memory_store", lambda _settings: memory)

    result = CliRunner().invoke(app, [
        "memory", "reject-pending", "run-abandoned", "--project", "aca",
    ])
    assert result.exit_code != 0
    assert [record.id for record in governed.pending_for_run(
        run_id="run-abandoned", scope={"project": "aca"},
    )] == [target]
