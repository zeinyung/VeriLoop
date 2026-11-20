"""Trusted runtime files stay outside the workspace before any run side effects."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent.cli import app as cli_app
from agent.config import Settings
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.memory.openviking_backend import OpenVikingMemoryBackend


def test_default_runtime_path_is_independent_of_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ACA_TRACE_DIR", raising=False)
    monkeypatch.delenv("ACA_MEMORY_STATE_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None)

    assert settings.trace_dir == (Path.home() / ".aca" / "runtime").resolve()
    assert settings.effective_memory_state_path == (
        settings.trace_dir / "memory-openviking.sqlite3"
    )


def test_explicit_runtime_and_memory_paths_become_absolute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None, trace_dir=Path("custom-traces"))
    assert settings.trace_dir == (tmp_path / "custom-traces").resolve()
    assert settings.effective_memory_state_path == (
        settings.trace_dir / "memory-openviking.sqlite3"
    )

    explicit = Settings(
        _env_file=None,
        trace_dir=Path("custom-traces"),
        memory_state_path=Path("custom-state/memory.sqlite3"),
    )
    assert (
        explicit.effective_memory_state_path
        == (tmp_path / "custom-state" / "memory.sqlite3").resolve()
    )


def test_environment_override_can_select_separated_legacy_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = tmp_path / "traces"
    workspace = tmp_path / "project"
    monkeypatch.setenv("ACA_TRACE_DIR", str(legacy.resolve()))
    monkeypatch.delenv("ACA_MEMORY_STATE_PATH", raising=False)
    settings = Settings(_env_file=None)

    assert settings.trace_dir == legacy.resolve()
    assert settings.effective_memory_state_path == legacy / "memory-openviking.sqlite3"
    settings.assert_trusted_paths_outside_workspace(workspace)


@pytest.mark.parametrize(
    "trace_relative,workspace_relative",
    [
        ("workspace/traces", "workspace"),
        ("runtime", "runtime/workspace"),
    ],
)
def test_trace_and_workspace_overlap_in_either_direction(
    tmp_path: Path,
    trace_relative: str,
    workspace_relative: str,
) -> None:
    settings = Settings(_env_file=None, trace_dir=tmp_path / trace_relative)
    workspace = tmp_path / workspace_relative
    with pytest.raises(ValueError, match="ACA_TRACE_DIR"):
        settings.assert_trusted_paths_outside_workspace(workspace)
    assert not workspace.exists()
    assert not settings.trace_dir.exists()


@pytest.mark.parametrize(
    "state_relative,workspace_relative",
    [
        ("workspace/state/memory.sqlite3", "workspace"),
        ("state/memory.sqlite3", "state/workspace"),
    ],
)
def test_memory_state_parent_and_workspace_overlap_in_either_direction(
    tmp_path: Path,
    state_relative: str,
    workspace_relative: str,
) -> None:
    settings = Settings(
        _env_file=None,
        trace_dir=tmp_path / "traces",
        memory_state_path=tmp_path / state_relative,
    )
    with pytest.raises(ValueError, match="ACA_MEMORY_STATE_PATH"):
        settings.assert_trusted_paths_outside_workspace(tmp_path / workspace_relative)


def test_symlinked_trace_directory_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    link = tmp_path / "linked-traces"
    try:
        link.symlink_to(workspace, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable")

    settings = Settings(_env_file=None, trace_dir=link)
    with pytest.raises(ValueError, match="ACA_TRACE_DIR"):
        settings.assert_trusted_paths_outside_workspace(workspace)


def test_agent_rejects_overlap_before_creating_workspace_or_checkpoint(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    settings = Settings(
        _env_file=None,
        trace_dir=workspace / "traces",
        sandbox="local",
    )
    agent = Agent(settings=settings, llm=ScriptedClient(queue=[]))

    with pytest.raises(ValueError, match="ACA_TRACE_DIR"):
        agent.run("read the project", workspace=workspace)
    assert not workspace.exists()
    assert not settings.trace_dir.exists()


@pytest.mark.parametrize("explicit_state", [False, True])
def test_openviking_database_and_lock_follow_effective_memory_path(
    tmp_path: Path,
    explicit_state: bool,
) -> None:
    options = {"memory_state_path": tmp_path / "state" / "memory.sqlite3"} if explicit_state else {}
    settings = Settings(_env_file=None, trace_dir=tmp_path / "runtime", **options)
    backend = OpenVikingMemoryBackend(settings)

    assert settings.effective_memory_state_path.exists()
    assert backend._lock_path == settings.effective_memory_state_path.with_suffix(".lock")


def test_cli_rejects_overlap_before_building_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    settings = Settings(_env_file=None, trace_dir=workspace / "traces")
    monkeypatch.setattr("agent.cli.get_settings", lambda: settings)

    def unexpected_memory(_settings: Settings) -> None:
        pytest.fail("memory backend was created before the path check")

    monkeypatch.setattr("agent.memory.store.build_memory_store", unexpected_memory)
    result = CliRunner().invoke(
        cli_app, ["run", "check", "--workspace", str(workspace), "--no-retrieval"]
    )
    assert result.exit_code != 0
    assert "ACA_TRACE_DIR" in result.output
    assert not workspace.exists()
