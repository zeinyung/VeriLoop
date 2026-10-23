"""P6-2 graph-level tests with fake model tool calls and a real SQLite saver."""

import sqlite3
import time

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command

from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.tools import approval
from agent.graph.state import AgentState, initial_state
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tools import registry


def _graph(ctx, settings, db):
    deps = Deps(
        settings=settings, llm=ScriptedClient.demo(), registry=registry, ctx=ctx,
        bus=EventBus(ctx.run_id), tool_names=registry.names(),
    )
    nodes = Nodes(deps)
    conn = sqlite3.connect(db, check_same_thread=False)
    graph = StateGraph(AgentState)
    graph.add_node("approval", lambda state: approval(state, deps))
    graph.add_node("execute_tools", nodes.tools)
    graph.set_entry_point("approval")
    graph.add_edge("approval", "execute_tools")
    graph.add_edge("execute_tools", END)
    return graph.compile(checkpointer=SqliteSaver(conn)), conn


def _state(path="requirements.txt", deadline=None):
    state = initial_state("fake-run", "exercise approval")
    state["messages"] = [AIMessage(content="", tool_calls=[{
        "id": "write-1", "name": "write_file",
        "args": {"path": path, "content": "new dependency"},
    }])]
    state["approval_deadline_at"] = deadline or time.time() + 300
    return state


def test_fake_approval_pauses_without_workspace_change_and_resumes_after_restart(
    ctx, settings, tmp_path,
):
    db = tmp_path / "checkpoints.sqlite"
    config = {"configurable": {"thread_id": "approval-restart"}}
    graph, conn = _graph(ctx, settings, db)
    try:
        before = list(ctx.workspace.root.iterdir())
        paused = graph.invoke(_state(), config)
        assert paused["__interrupt__"]
        assert paused["workspace_version"] == 0
        assert list(ctx.workspace.root.iterdir()) == before
        payload = paused["__interrupt__"][0].value
        assert payload["tool"] == "write_file"
        assert payload["risk"]["level"] == "approve"
    finally:
        conn.close()

    graph, conn = _graph(ctx, settings, db)
    try:
        completed = graph.invoke(Command(resume={"approved": True, "reason": "reviewed"}), config)
        assert completed["last_results"][0].ok
        assert ctx.workspace.read("requirements.txt") == "new dependency"
        snapshot = ctx.workspace.read("requirements.txt")
        stamp = (ctx.workspace.root / "requirements.txt").stat().st_mtime_ns
        graph.invoke(Command(resume={"approved": True, "reason": "duplicate"}), config)
        assert ctx.workspace.read("requirements.txt") == snapshot
        assert (ctx.workspace.root / "requirements.txt").stat().st_mtime_ns == stamp
    finally:
        conn.close()


def test_fake_denial_returns_reason_and_no_write(ctx, settings, tmp_path):
    graph, conn = _graph(ctx, settings, tmp_path / "deny.sqlite")
    config = {"configurable": {"thread_id": "denied"}}
    try:
        assert graph.invoke(_state(), config)["__interrupt__"]
        completed = graph.invoke(
            Command(resume={"approved": False, "reason": "not authorized"}), config,
        )
        assert not completed["last_results"][0].ok
        assert "not authorized" in completed["messages"][-1].content
        assert not ctx.workspace.exists("requirements.txt")
        assert completed["workspace_version"] == 0
    finally:
        conn.close()


def test_fake_expired_approval_refuses_without_interrupt(ctx, settings, tmp_path):
    graph, conn = _graph(ctx, settings, tmp_path / "expired.sqlite")
    try:
        result = graph.invoke(
            _state(deadline=time.time() - 1),
            {"configurable": {"thread_id": "expired"}},
        )
        assert "__interrupt__" not in result
        assert result["last_results"][0].error == "approval expired"
        assert not ctx.workspace.exists("requirements.txt")
    finally:
        conn.close()


def test_fake_approval_expires_while_paused(ctx, settings, tmp_path):
    graph, conn = _graph(ctx, settings, tmp_path / "late.sqlite")
    config = {"configurable": {"thread_id": "late"}}
    try:
        assert graph.invoke(_state(deadline=time.time() + 1), config)["__interrupt__"]
        time.sleep(1.1)
        result = graph.invoke(Command(resume={"approved": True}), config)
        assert result["last_results"][0].error == "approval expired"
        assert not ctx.workspace.exists("requirements.txt")
    finally:
        conn.close()


def test_fake_hard_deny_never_requests_approval(ctx, settings, tmp_path):
    graph, conn = _graph(ctx, settings, tmp_path / "deny-path.sqlite")
    try:
        result = graph.invoke(
            _state(path="../outside.txt"),
            {"configurable": {"thread_id": "denied-path"}},
        )
        assert "__interrupt__" not in result
        assert "escapes workspace" in result["last_results"][0].error
    finally:
        conn.close()
