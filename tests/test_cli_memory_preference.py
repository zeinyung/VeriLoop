"""CLI trust boundary for user-entered project preferences."""

from __future__ import annotations

from typer.testing import CliRunner

from agent.cli import app
from agent.config import get_settings
from agent.memory.embeddings import HashingEmbedder
from agent.memory.governance import MemoryGovernance, memory_project
from agent.memory.store import InMemoryStore


def test_cli_manual_preference_uses_governance_with_fake_store(tmp_path, monkeypatch):
    # fake: replace only the persistence backend; the Typer command and governance run.
    store = InMemoryStore(HashingEmbedder(32))
    monkeypatch.setattr("agent.memory.store.build_memory_store", lambda settings: store)
    monkeypatch.setenv("ACA_WORKSPACE_ROOT", str(tmp_path / "workspaces"))
    get_settings.cache_clear()
    runner = CliRunner()
    try:
        explicit = runner.invoke(
            app, ["memory", "add", "Always show concise test output",
                  "--kind", "preference", "--project", "aca",
                  "--subject", "test-output"],
        )
        assert explicit.exit_code == 0, explicit.output
        governed = MemoryGovernance(store)
        records = governed.recall("concise test output", scope={"project": "aca"})
        assert len(records) == 1
        assert records[0].metadata["source"] == "user"
        assert records[0].metadata["status"] == "active"
        assert records[0].metadata["subject"] == "test-output"
        assert governed.recall("concise test output", scope={"project": "other"}) == []

        fallback = runner.invoke(
            app, ["memory", "add", "Prefer short explanations", "--kind", "preference",
                  "--subject", "explanation-style"],
        )
        assert fallback.exit_code == 0, fallback.output
        project = memory_project(get_settings().workspace_root)
        assert len(governed.recall("short explanations", scope={"project": project})) == 1
    finally:
        get_settings.cache_clear()


def test_cli_preference_requires_subject_with_fake_store(tmp_path, monkeypatch):
    # fake: persistence only; the CLI validation runs unchanged.
    store = InMemoryStore(HashingEmbedder(32))
    monkeypatch.setattr("agent.memory.store.build_memory_store", lambda settings: store)
    result = CliRunner().invoke(app, [
        "memory", "add", "Always show concise test output", "--kind", "preference",
    ])
    assert result.exit_code != 0
    assert store.stats()["count"] == 0
