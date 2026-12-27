"""Offline regression cases for the execution and acceptance boundaries."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.checks import ProposedCheck, checks_digest
from agent.errors import LLMError, ToolError
from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.completion import CompletionNodes
from agent.graph.state import AgentState, initial_state
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.observability.events import EventBus, EventType
from agent.sandbox.docker import DockerBackend
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.types import ExecutionResult, RunResult, RunStatus, ToolCall
from evals.graders import run_check


@pytest.mark.parametrize("kind", ["python", "tests_pass"])
@pytest.mark.parametrize("available", [False, True])
def test_grader_uses_configured_docker(workspace, settings, monkeypatch, kind, available):
    settings.sandbox = "docker"
    events = []

    def start(self, path):
        events.append(("start", path))
        if not available:
            raise ToolError("unavailable")

    def execute(self, request):
        events.append(("execute", request.argv, request.network, request.timeout_s))
        return ExecutionResult(exit_code=0, stdout="1 passed", stderr="", backend="docker")

    monkeypatch.setattr(DockerBackend, "start", start)
    monkeypatch.setattr(DockerBackend, "execute", execute)
    monkeypatch.setattr(DockerBackend, "stop", lambda self: events.append("stop"))
    result = RunResult(run_id="test", task="test", status=RunStatus.SUCCEEDED)
    checked = run_check(
        {"type": kind, "code": "assert True", "timeout": 17},
        workspace,
        result,
        settings=settings,
    )
    assert checked.passed is available
    assert events[0] == ("start", workspace.root)
    assert events[-1] == "stop"
    if available:
        argv = (
            ["python", "-c", "assert True"]
            if kind == "python"
            else [
                "python",
                "-m",
                "pytest",
                "-q",
                "--no-header",
            ]
        )
        assert events[1] == ("execute", argv, False, 17)
    else:
        assert "unavailable" in checked.detail


def _nodes(workspace, settings):
    ctx = ToolContext(workspace=workspace, settings=settings, run_id="run_restore", memory=None)
    return Nodes(
        Deps(
            settings=settings,
            llm=ScriptedClient.demo(),
            registry=registry,
            ctx=ctx,
            bus=EventBus(ctx.run_id),
            tool_names=registry.names(),
        )
    )


@pytest.mark.parametrize("tool", ["submit_result", "propose_goal_checks"])
def test_restart_after_execute_tools(tmp_path, workspace, settings, tool):
    config = {"configurable": {"thread_id": "run_restore"}}
    args = (
        {"summary": "answer"}
        if tool == "submit_result"
        else {"checks": [{"requirement": "answer", "coverage": "read evidence"}]}
    )
    state = initial_state("run_restore", "task")
    state["messages"] = [
        AIMessage(content="", tool_calls=[{"name": tool, "args": args, "id": "call-1"}])
    ]
    for restart in (False, True):
        with closing(sqlite3.connect(tmp_path / "db", check_same_thread=False)) as conn:
            nodes = _nodes(workspace, settings)
            graph = StateGraph(AgentState)
            graph.add_node("execute_tools", nodes.tools)
            graph.add_node("collect_results", nodes.collect_results)
            graph.set_entry_point("execute_tools")
            graph.add_edge("execute_tools", "collect_results")
            graph.add_edge("collect_results", END)
            app = graph.compile(checkpointer=SqliteSaver(conn), interrupt_after=["execute_tools"])
            output = app.invoke(None if restart else state, config, durability="sync")
            assert output["last_results"][0].ok
            if not restart:
                assert app.get_state(config).next == ("collect_results",)
    if tool == "submit_result":
        assert output["submission"]["summary"] == "answer"
        assert output["submission"]["snapshot_digest"]
        # Replay a completed intent before its node checkpoint was written.
        workspace.write("later.txt", "external change")
        replay = _nodes(workspace, settings).tools(state)
        assert replay["submission"] == output["submission"]
        [path] = settings.trace_dir.glob("tool-intents-*.jsonl")
        records = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
        records[-1].pop("snapshot_digest")
        path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
        refused = _nodes(workspace, settings).tools(state)
        assert not refused["last_results"][0].ok
        assert not refused.get("submission")
    else:
        assert output["proposed_checks"][0].requirement == "answer"
        assert output["confirmed_checks"] == []


def _read_script():
    observed = LLMResponse(
        text=json.dumps(
            {
                "summary": "checked",
                "step_satisfied": True,
                "verdict": "continue",
            }
        )
    )
    return [
        LLMResponse(
            text=json.dumps(
                {
                    "verification_intent": "read_only",
                    "steps": [
                        {"description": "list files", "expected_tool": "list_dir"},
                        {"description": "submit", "expected_tool": "submit_result"},
                    ],
                }
            )
        ),
        LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={"path": "."})]),
        observed,
        LLMResponse(tool_calls=[ToolCall(name="submit_result", arguments={"summary": "empty"})]),
        observed,
    ]


@pytest.mark.parametrize("planned", [True, False])
def test_read_contract_restored_after_checklist_pause(settings, workspace, planned):
    from server.app import list_approvals

    script = _read_script()
    proposal = ToolCall(
        name="propose_goal_checks",
        arguments={"checks": [{"requirement": "list", "coverage": "manual"}]},
    )
    if planned:
        before = ScriptedClient(queue=[*script[:3], LLMResponse(tool_calls=[proposal]), script[2]])
    else:
        before = ScriptedClient(queue=[script[1], LLMResponse(tool_calls=[proposal])])
    paused = Agent(settings=settings, llm=before).run(
        "list files",
        workspace=workspace.root,
        delivery_kind="read_only",
        strategy="legacy" if planned else "react",
    )
    assert paused.status == RunStatus.ACTING
    [pending] = list_approvals(settings)
    assert pending["kind"] == "checklist_confirmation"
    # Listing and proposing checks are two rounds without new content (R4).
    judge = LLMResponse(text='{"decision":"continue","reason":"Submit the read result."}')
    tail = script[3:] if planned else [script[3]]
    resumed = Agent(settings=settings, llm=ScriptedClient(queue=[judge, *tail])).run(
        "list files",
        workspace=workspace.root,
        run_id=paused.run_id,
        resume={"approved": False, "approval_id": pending["id"]},
    )
    assert resumed.status == RunStatus.SUCCEEDED
    assert resumed.completion_status == "unverified"
    assert (resumed.plan is not None) == planned
    assert resumed.active_strategy == ("legacy" if planned else "react")


def test_rejected_replacement_preserves_previous_confirmation(settings, workspace, monkeypatch):
    state = initial_state("run_restore", "task")
    original = [ProposedCheck(requirement="keep", coverage="test", command=["pytest"])]
    digest = checks_digest(state["run_id"], original)
    state.update(confirmed_checks=original, confirmed_checks_digest=digest)
    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "propose_goal_checks",
                    "id": "proposal",
                    "args": {"checks": [{"requirement": "replace", "coverage": "manual"}]},
                }
            ],
        )
    ]
    state.update(_nodes(workspace, settings).tools(state))
    assert state["proposed_checks"][0].requirement == "replace"
    assert state["confirmed_checks_digest"] == digest
    monkeypatch.setattr("agent.graph.nodes.completion.interrupt", lambda _: {"approved": False})
    state.update(CompletionNodes._confirm_proposal(object(), state))
    assert state["proposed_checks"] == []
    assert state["confirmed_checks"] == original
    assert state["confirmed_checks_digest"] == digest


def test_summary_failure_preserves_accepted_outcome(settings, workspace):
    def fail(system, messages):
        assert "SUMMARISER" in system.upper()
        raise LLMError("private provider message")

    bus = EventBus()
    agent = Agent(settings=settings, llm=ScriptedClient(queue=_read_script(), responder=fail))
    result = agent.run("list files", workspace=workspace.root, bus=bus, delivery_kind="read_only")
    assert result.status == RunStatus.SUCCEEDED
    assert result.summary == "empty"
    assert sum(e.type == EventType.RUN_FINISHED for e in bus.history()) == 1
    assert any(e.type == EventType.WARNING and "LLMError" in str(e.data) for e in bus.history())
    assert "private provider message" not in str(bus.history())


def test_model_cannot_downgrade_creation_to_read_only(settings, workspace):
    agent = Agent(settings=settings, llm=ScriptedClient(queue=_read_script()))
    result = agent.run("Create missing.py with an add function", workspace=workspace.root)
    assert result.status != RunStatus.SUCCEEDED
    assert not workspace.exists("missing.py")
