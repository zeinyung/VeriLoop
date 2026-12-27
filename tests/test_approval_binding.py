"""Exercise real checkpoints and approval resumes with scripted calls."""

import subprocess
import time
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.approval import approval, prepare_approvals
from agent.graph.state import initial_state
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.observability.events import EventBus
from agent.tools import registry, shell
from agent.types import ToolCall
from server.app import get_approval


@pytest.mark.parametrize("change", ["target", "created", "removed", "unrelated", "none", "early"])
def test_first_grant_survives_only_unrelated_changes(settings, change):
    root = settings.workspace_root / "repo"
    root.mkdir(parents=True)
    target = root / "requirements.txt"
    if change != "created":
        target.write_text("v1")
    calls = [
        ToolCall(id=key, name="write_file", arguments={"path": path, "content": "v2"})
        for key, path in [("first", target.name), ("second", "pyproject.toml")]
    ]
    settings.max_iterations = 3
    Agent(settings=settings, llm=ScriptedClient([LLMResponse(tool_calls=calls)])).run(
        "write files", strategy="react", run_id="race", workspace=root
    )

    def resume(key, approved):
        item = get_approval(settings, "race:" + key)
        assert item and item["call_id"] == key
        Agent(settings=settings, llm=ScriptedClient()).run(
            item["task"],
            run_id="race",
            workspace=root,
            resume={"approved": approved, "approval_id": item["id"]},
        )

    if change == "early":
        target.write_text("v3")
    resume("first", True)
    if change in ("target", "created"):
        target.write_text("v3")
    elif change == "removed":
        target.unlink()
    elif change == "unrelated":
        (root / "notes.txt").write_text("v3")
    resume("second", change == "early")
    if change == "early":
        assert target.read_text() == "v3"
        assert (root / "pyproject.toml").read_text() == "v2"
        return
    assert not (root / "pyproject.toml").exists()
    if change == "removed":
        assert not target.exists()
    else:
        assert target.read_text() == ("v3" if change in ("target", "created") else "v2")


@pytest.fixture
def bound(ctx, settings, monkeypatch):
    deps = Deps(
        settings=settings,
        llm=ScriptedClient(),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
        tool_names=registry.names(),
    )
    nodes = Nodes(deps)
    monkeypatch.setattr("agent.graph.nodes.approval.interrupt", lambda _: {"approved": True})

    def prepare(tool, args):
        state = initial_state(ctx.run_id, "review")
        message = AIMessage(content="", tool_calls=[{"id": "first", "name": tool, "args": args}])
        state["messages"] = [message]
        state["approval_batch"] = prepare_approvals(message, deps, time.time() + 300)
        state.update(approval(state, deps))
        assert not state["approval_refusals"]
        return state

    return nodes, prepare


@pytest.mark.parametrize("change", ["args", "target", "expiry", "policy", "missing", "unapproved"])
def test_check_again_inside_file_worker(bound, ctx, settings, change):
    nodes, prepare = bound
    state = prepare("write_file", {"path": "requirements.txt", "content": "pkg"})
    grant = state["approval_batch"][0]
    assert grant["approved"]
    if change == "args":
        state["messages"][-1].tool_calls[0]["args"]["path"] = "ordinary.txt"
    elif change == "target":
        ctx.workspace.write("requirements.txt", "other")
    elif change == "expiry":
        grant["expires_at"] = 1
    elif change == "policy":
        settings.max_file_bytes = 1
    elif change == "missing":
        del state["approval_batch"]
    else:
        grant["approved"] = False
    result = nodes.tools(state)["last_results"][0]
    assert not result.ok and not result.failure.execution_attempted
    assert result.failure.error_type == (
        "policy_denied" if change == "policy" else "approval_stale"
    )
    assert not nodes.tools._intent_path().exists()
    assert not ctx.workspace.exists("ordinary.txt")
    if change == "target":
        assert ctx.workspace.read("requirements.txt") == "other"
    else:
        assert not ctx.workspace.exists("requirements.txt")


@pytest.mark.parametrize("change", ["args", "workspace", "sandbox", "none"])
def test_command_grant_checked_before_intent(bound, ctx, settings, monkeypatch, change):
    nodes, prepare = bound
    launched = []

    def execute(argv, ctx, timeout):
        launched.append(argv)
        return SimpleNamespace(exit_code=0, stdout="ok", stderr="", timed_out=False)

    monkeypatch.setattr(shell, "_execute_result", execute)
    state = prepare("run_command", {"command": "echo one", "timeout": settings.shell_timeout + 1})
    assert state["approval_batch"][0]["approved"]
    if change == "args":
        state["messages"][-1].tool_calls[0]["args"]["command"] = "echo two"
    elif change == "workspace":
        ctx.workspace.write("a.py", "# changed")
    elif change == "sandbox":
        settings.sandbox = "docker"
    output = nodes.tools(state)
    result = output["last_results"][0]
    if change == "none":
        assert result.ok and output["approval_batch"] == []
        state["approval_batch"][0]["expires_at"] = 1
        replay = nodes.tools(state)["last_results"][0]
        assert replay.ok and replay.metadata["replayed"]
        assert launched == [["echo", "one"]]
    else:
        assert not result.ok and not result.failure.execution_attempted
        assert result.failure.error_type == "approval_stale"
        assert not launched and not nodes.tools._intent_path().exists()


@pytest.mark.parametrize("change", ["branch", "head"])
def test_git_metadata_changes_without_file_change(bound, ctx, monkeypatch, change):
    nodes, prepare = bound
    repo = ctx.workspace.root / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=t@example.invalid",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            check=True,
            capture_output=True,
        )

    git("init")
    git("commit", "--allow-empty", "-m", "initial")
    state = prepare("run_command", {"command": "git -C repo branch proposed"})
    assert state["approval_batch"][0]["approved"]
    if change == "branch":
        git("checkout", "-b", "other")
    else:
        git("commit", "--allow-empty", "-m", "new")
    monkeypatch.setattr(shell, "_execute_result", lambda *args: pytest.fail("ran stale command"))
    result = nodes.tools(state)["last_results"][0]
    assert result.failure.error_type == "approval_stale"
    assert not result.failure.execution_attempted


def test_reused_call_id_cannot_create_another_pending_approval(bound, ctx, monkeypatch):
    nodes, prepare = bound
    state = prepare("write_file", {"path": "requirements.txt", "content": "new"})
    state["messages"].insert(0, ToolMessage(content="earlier", tool_call_id="first"))
    monkeypatch.setattr(
        "agent.graph.nodes.approval.interrupt", lambda _: pytest.fail("reused approval")
    )
    state.update(approval(state, nodes.tools.d))
    assert "already used" in state["approval_refusals"]["first"]
    assert not nodes.tools(state)["last_results"][0].ok
    assert not ctx.workspace.exists("requirements.txt")


def test_policy_tightening_requires_a_new_command_grant(bound, ctx, settings, monkeypatch):
    nodes, prepare = bound
    state = prepare("run_command", {"command": "echo hello", "timeout": 10})
    assert state["approval_batch"][0]["level"] == "auto"
    settings.shell_timeout = 5
    monkeypatch.setattr(shell, "_execute_result", lambda *args: pytest.fail("ran without consent"))
    result = nodes.tools(state)["last_results"][0]
    assert result.failure.error_type == "approval_stale"
    assert not result.failure.execution_attempted
    assert not nodes.tools._intent_path().exists()


def test_branch_query_stays_automatic(bound):
    _, prepare = bound
    state = prepare("run_command", {"command": "git -C . branch --show-current"})
    assert state["approval_batch"][0]["level"] == "auto"


def test_mismatched_response_and_legacy_pause_cannot_grant(bound, ctx, monkeypatch):
    nodes, _ = bound
    deps = nodes.tools.d
    state = initial_state(ctx.run_id, "review")
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "write_file",
                "id": "new",
                "args": {"path": "requirements.txt", "content": "pkg"},
            }
        ],
    )
    state["messages"] = [message]
    assert "new" in approval(state, deps)["approval_refusals"]
    state["approval_batch"] = prepare_approvals(message, deps, time.time() + 60)
    monkeypatch.setattr(
        "agent.graph.nodes.approval.interrupt",
        lambda _: {"approved": True, "approval_id": ctx.run_id + ":old"},
    )
    state.update(approval(state, deps))
    assert state["approval_refusals"]["new"] == "approval response mismatched"
    assert not nodes.tools(state)["last_results"][0].ok
    assert not ctx.workspace.exists("requirements.txt")
