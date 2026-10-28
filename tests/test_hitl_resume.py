"""P6 HITL tests with fake model calls, real SQLite checkpoints and process kills."""

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command

from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.approval import approval, preference_approval_targets
from agent.graph.state import AgentState, initial_state
from agent.llm.scripted import ScriptedClient
from agent.memory.governance import run_governance, run_scope
from agent.observability.events import EventBus
from agent.tools import registry
from agent.tools.filesystem import file_intent

_CRASH_WORKER = r'''
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command

from agent.config import Settings
from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.approval import approval
from agent.graph.state import AgentState, initial_state
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace

mode, root, trace_dir, db_path, marker, result_path, tool, args_json = sys.argv[1:]
settings = Settings(_env_file=None, sandbox="local", trace_dir=Path(trace_dir),
                    embedding_provider="hashing")
ctx = ToolContext(workspace=Workspace(root), settings=settings, run_id="run-crash")
deps = Deps(settings=settings, llm=ScriptedClient.demo(), registry=registry,
            ctx=ctx, bus=EventBus(ctx.run_id), tool_names=registry.names())
node = Nodes(deps).tools
graph = StateGraph(AgentState)
if mode.startswith("approval_"):
    graph.add_node("approval", lambda state: approval(state, deps))
    graph.set_entry_point("approval")
    graph.add_edge("approval", "execute_tools")
else:
    graph.set_entry_point("execute_tools")
graph.add_node("execute_tools", node)
graph.add_edge("execute_tools", END)
config = {"configurable": {"thread_id": "killed-process"}}
args = json.loads(args_json)

if mode == "effect_crash":
    append = node._append_intent
    def stop_before_post(record):
        if record["phase"] == "post":
            Path(marker).write_text("tool finished; post not written", encoding="utf-8")
            while True:
                time.sleep(10)
        append(record)
    node._append_intent = stop_before_post

conn = sqlite3.connect(db_path, check_same_thread=False)
try:
    compiled = graph.compile(checkpointer=SqliteSaver(conn))
    if mode in {"effect_crash", "approval_pause"}:
        state = initial_state("run-crash", "exercise killed-process recovery")
        state["messages"] = [AIMessage(content="", tool_calls=[{
            "id": "call-1", "name": tool, "args": args,
        }])]
        if mode == "approval_pause":
            state["approval_deadline_at"] = time.time() + 300
        output = compiled.invoke(state, config)
    elif mode == "approval_resume":
        output = compiled.invoke(Command(resume={"approved": True,
                                                  "reason": "reviewed"}), config)
    else:
        output = compiled.invoke(None, config)
    if mode == "approval_pause":
        assert output["__interrupt__"]
        Path(marker).write_text("approval checkpointed", encoding="utf-8")
        while True:
            time.sleep(10)
    Path(result_path).write_text(json.dumps({
        "interrupt": (output["__interrupt__"][0].value
                      if "__interrupt__" in output else None),
        "results": [{"ok": item.ok, "error": item.error}
                    for item in output.get("last_results", [])],
    }), encoding="utf-8")
finally:
    conn.close()
'''


def _worker_args(tmp_path: Path, mode: str, tool: str, args: dict) -> list[str]:
    return [sys.executable, "-c", _CRASH_WORKER, mode,
            str(tmp_path / "workspace"), str(tmp_path / "traces"),
            str(tmp_path / "checkpoints.sqlite"), str(tmp_path / "marker"),
            str(tmp_path / "result.json"), tool, json.dumps(args)]


def _kill_after_marker(command: list[str], marker: Path) -> None:
    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 20
        while not marker.exists() and time.monotonic() < deadline:
            if process.poll() is not None:
                stdout, stderr = process.communicate(timeout=5)
                pytest.fail(f"crash worker exited before marker: {stdout}\n{stderr}")
            time.sleep(0.05)
        if not marker.exists():
            pytest.fail("crash worker did not reach the durable checkpoint/window")
        assert process.poll() is None
        process.kill()
        process.communicate(timeout=5)
        assert process.returncode != 0
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)


def _restart_worker(command: list[str], result: Path) -> dict:
    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    return json.loads(result.read_text(encoding="utf-8"))


def _graph(ctx, settings, db):
    deps = Deps(
        settings=settings, llm=ScriptedClient.demo(), registry=registry, ctx=ctx,
        bus=EventBus(ctx.run_id), tool_names=registry.names(),
    )
    nodes = Nodes(deps)
    conn = sqlite3.connect(db, check_same_thread=False)
    graph = StateGraph(AgentState)
    graph.add_node("bind_preferences", lambda state: {
        "preference_approval_targets": preference_approval_targets(state["messages"][-1], deps),
    })
    graph.add_node("approval", lambda state: approval(state, deps))
    graph.add_node("execute_tools", nodes.tools)
    graph.set_entry_point("bind_preferences")
    graph.add_edge("bind_preferences", "approval")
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


def _tool_state(tool, args, call_id="effect-1"):
    state = initial_state("fake-run", "exercise recovery")
    state["messages"] = [AIMessage(content="", tool_calls=[{
        "id": call_id, "name": tool, "args": args,
    }])]
    return state


def _execution_node(ctx, settings):
    deps = Deps(
        settings=settings, llm=ScriptedClient.demo(), registry=registry, ctx=ctx,
        bus=EventBus(ctx.run_id), tool_names=registry.names(),
    )
    return Nodes(deps).tools


def _leave_only_pre_record(settings):
    [path] = settings.trace_dir.glob("tool-intents-*.jsonl")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert any(item["phase"] == "pre" for item in records)
    path.write_text(
        "\n".join(json.dumps(item) for item in records if item["phase"] == "pre") + "\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("approved", [False, True])
def test_fake_actor_preference_override_waits_for_approval(
    ctx, settings, tmp_path, approved,
):
    # fake: the scripted model is unused; real governance, SQLite checkpoint and tool run.
    governed = run_governance(ctx)
    scope = run_scope(ctx)
    old = governed.add(
        "Always show concise test output", kind="preference", scope=scope,
        source="user", subject="test-output",
    )
    graph, conn = _graph(ctx, settings, tmp_path / "preference.sqlite")
    config = {"configurable": {"thread_id": f"preference-{approved}"}}
    state = initial_state(ctx.run_id, "exercise preference approval")
    state["messages"] = [AIMessage(content="", tool_calls=[{
        "id": "remember-1", "name": "remember", "args": {
            "text": "Always use detailed test output", "kind": "preference",
            "subject": "test-output",
        },
    }])]
    state["approval_deadline_at"] = time.time() + 300
    try:
        before = list(ctx.workspace.root.iterdir())
        paused = graph.invoke(state, config)
        assert paused["__interrupt__"]
        assert paused["workspace_version"] == 0
        assert list(ctx.workspace.root.iterdir()) == before
        assert paused["__interrupt__"][0].value["risk"]["level"] == "approve"
        assert governed.pending_for_run(run_id=ctx.run_id, scope=scope) == []
        assert [record.id for record in governed.backend.list(
            scope=scope, statuses=["active"],
        )] == [old]

        resumed = graph.invoke(Command(resume={"approved": approved}), config)
        assert resumed["last_results"][0].ok is approved
        pending = governed.pending_for_run(run_id=ctx.run_id, scope=scope)
        assert len(pending) == int(approved)
        assert [record.id for record in governed.backend.list(
            scope=scope, statuses=["active"],
        )] == [old]
    finally:
        conn.close()


@pytest.mark.parametrize("change", ["replace", "remove"])
def test_fake_preference_change_during_approval_refuses_stale_call(
    ctx, settings, tmp_path, change,
):
    # fake model; real governance and SQLite checkpoint keep the original target ID.
    governed = run_governance(ctx)
    scope = run_scope(ctx)
    old = governed.add("Concise tests", kind="preference", scope=scope,
                       source="user", subject="test-output")
    graph, conn = _graph(ctx, settings, tmp_path / f"changed-{change}.sqlite")
    config = {"configurable": {"thread_id": f"changed-{change}"}}
    state = _tool_state("remember", {
        "text": "Detailed tests", "kind": "preference", "subject": "test-output",
    })
    state["approval_deadline_at"] = time.time() + 300
    try:
        paused = graph.invoke(state, config)
        assert paused["__interrupt__"]
        assert graph.get_state(config).values["preference_approval_targets"] == {
            "effect-1": old,
        }
        if change == "replace":
            replacement = governed.add("User now wants quiet tests", kind="preference",
                                       scope=scope, source="user", subject="test-output")
            assert replacement != old
        else:
            governed.backend.update(old, status="superseded")
        resumed = graph.invoke(Command(resume={"approved": True}), config)
        assert resumed["last_results"][0].ok is False
        assert "preference changed" in resumed["last_results"][0].error
        assert governed.pending_for_run(run_id=ctx.run_id, scope=scope) == []
        assert resumed["workspace_version"] == 0
    finally:
        conn.close()


def test_fake_preference_added_during_unapproved_call_is_refused(
    ctx, settings, tmp_path,
):
    # fake model; a new user preference after binding cannot be overwritten.
    governed = run_governance(ctx)
    scope = run_scope(ctx)
    graph, conn = _graph(ctx, settings, tmp_path / "added.sqlite")
    config = {"configurable": {"thread_id": "added"}}
    state = _tool_state("remember", {
        "text": "Detailed tests", "kind": "preference", "subject": "test-output",
    })
    try:
        # Insert between the durable bind step and approval.
        updates = graph.stream(
            state, config, stream_mode="updates", interrupt_after=["bind_preferences"],
        )
        for _ in updates:
            pass
        governed.add("Concise tests", kind="preference", scope=scope,
                     source="user", subject="test-output")
        resumed = graph.invoke(None, config)
        assert "__interrupt__" not in resumed
        assert resumed["last_results"][0].ok is False
        assert "preference changed" in resumed["last_results"][0].error
        assert governed.pending_for_run(run_id=ctx.run_id, scope=scope) == []
    finally:
        conn.close()


def test_fake_preference_change_after_approval_is_refused_at_execution(
    ctx, settings,
):
    # fake model; the execution node rechecks the checkpointed target before remember.
    governed = run_governance(ctx)
    scope = run_scope(ctx)
    old = governed.add("Concise tests", kind="preference", scope=scope,
                       source="user", subject="test-output")
    state = _tool_state("remember", {
        "text": "Detailed tests", "kind": "preference", "subject": "test-output",
    })
    state["preference_approval_targets"] = {"effect-1": old}
    state["approval_refusals"] = {}
    governed.add("Quiet tests", kind="preference", scope=scope,
                 source="user", subject="test-output")
    result = _execution_node(ctx, settings)(state)
    assert result["last_results"][0].ok is False
    assert "preference changed" in result["last_results"][0].error
    assert governed.pending_for_run(run_id=ctx.run_id, scope=scope) == []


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


def test_fake_two_approvals_resume_in_order(ctx, settings, tmp_path):
    graph, conn = _graph(ctx, settings, tmp_path / "two.sqlite")
    config = {"configurable": {"thread_id": "two-approvals"}}
    state = _state()
    state["messages"] = [AIMessage(content="", tool_calls=[
        {"id": "first", "name": "write_file",
         "args": {"path": "requirements.txt", "content": "first"}},
        {"id": "second", "name": "write_file",
         "args": {"path": "pyproject.toml", "content": "second"}},
    ])]
    try:
        first = graph.invoke(state, config)
        assert first["__interrupt__"][0].value["call_id"] == "first"
        assert not ctx.workspace.exists("requirements.txt")
        second = graph.invoke(Command(resume={"approved": True}), config)
        assert second["__interrupt__"][0].value["call_id"] == "second"
        assert not ctx.workspace.exists("requirements.txt")
        complete = graph.invoke(Command(resume={"approved": True}), config)
        assert [item.ok for item in complete["last_results"]] == [True, True]
        assert ctx.workspace.read("requirements.txt") == "first"
        assert ctx.workspace.read("pyproject.toml") == "second"
    finally:
        conn.close()


def test_fake_write_edit_append_recover_from_pre_only(ctx, settings):
    cases = [
        ("write_file", {"path": "a.txt", "content": "new"}, "new"),
        ("edit_file", {"path": "a.txt", "find": "new", "replace": "edited"}, "edited"),
        ("append_file", {"path": "a.txt", "content": "tail"}, "edited\ntail"),
    ]
    node = _execution_node(ctx, settings)
    for index, (tool, args, expected) in enumerate(cases):
        state = _tool_state(tool, args, f"file-{index}")
        assert node(state)["last_results"][0].ok
        assert ctx.workspace.read("a.txt") == expected
        path = _leave_only_pre_record(settings)
        stamp = (ctx.workspace.root / "a.txt").stat().st_mtime_ns
        assert node(state)["last_results"][0].ok
        assert (ctx.workspace.root / "a.txt").stat().st_mtime_ns == stamp
        assert ctx.workspace.read("a.txt") == expected
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert any(item["phase"] == "post" and item["call_id"] == f"file-{index}"
                   for item in records)


def test_fake_submit_result_pre_only_does_not_record_twice(ctx, settings):
    node = _execution_node(ctx, settings)
    state = _tool_state("submit_result", {
        "summary": "finished and checked", "artifacts": [], "confidence": 0.8,
    }, "submit-1")
    assert node(state)["last_results"][0].ok
    original = ctx.scratch["submitted"]
    _leave_only_pre_record(settings)
    recovered = node(state)["last_results"][0]
    assert recovered.ok
    assert "already recorded" in recovered.content
    assert ctx.scratch["submitted"] is original


def test_fake_command_pre_only_pauses_for_manual_confirmation(ctx, settings, tmp_path):
    node = _execution_node(ctx, settings)
    state = _tool_state("run_python", {
        "code": "open('sentinel', 'w').write('ran')",
    }, "command-1")
    call = state["messages"][-1].tool_calls[0]
    node._append_intent({**node._intent_base(call), "phase": "pre", "effect": None})
    conn = sqlite3.connect(tmp_path / "unknown.sqlite", check_same_thread=False)
    graph = StateGraph(AgentState)
    graph.add_node("execute_tools", node)
    graph.set_entry_point("execute_tools")
    graph.add_edge("execute_tools", END)
    compiled = graph.compile(checkpointer=SqliteSaver(conn))
    config = {"configurable": {"thread_id": "unknown-command"}}
    try:
        paused = compiled.invoke(state, config)
        assert paused["__interrupt__"][0].value["kind"] == "unknown_side_effect"
        assert not ctx.workspace.exists("sentinel")
        result = compiled.invoke(Command(resume={"acknowledged": True}), config)
        assert not result["last_results"][0].ok
        assert "unknown_side_effect" in result["last_results"][0].error
        assert not ctx.workspace.exists("sentinel")
    finally:
        conn.close()


def test_fake_edit_digest_three_states(ctx, settings, tmp_path):
    ctx.workspace.write("three.txt", "before")
    node = _execution_node(ctx, settings)
    args = {"path": "three.txt", "find": "before", "replace": "after"}
    state = _tool_state("edit_file", args, "edit-before")
    call = state["messages"][-1].tool_calls[0]
    node._append_intent({
        **node._intent_base(call), "phase": "pre",
        "effect": file_intent(ctx, "edit_file", args),
    })
    assert node(state)["last_results"][0].ok  # current == before: execute
    assert ctx.workspace.read("three.txt") == "after"

    ctx.workspace.write("three.txt", "before")
    divergent = _tool_state("edit_file", args, "edit-diverged")
    call = divergent["messages"][-1].tool_calls[0]
    node._append_intent({
        **node._intent_base(call), "phase": "pre",
        "effect": file_intent(ctx, "edit_file", args),
    })
    ctx.workspace.write("three.txt", "third value")
    conn = sqlite3.connect(tmp_path / "diverged.sqlite", check_same_thread=False)
    graph = StateGraph(AgentState)
    graph.add_node("execute_tools", node)
    graph.set_entry_point("execute_tools")
    graph.add_edge("execute_tools", END)
    compiled = graph.compile(checkpointer=SqliteSaver(conn))
    config = {"configurable": {"thread_id": "diverged-edit"}}
    try:
        paused = compiled.invoke(divergent, config)
        assert paused["__interrupt__"][0].value["kind"] == "unknown_side_effect"
        result = compiled.invoke(Command(resume={"acknowledged": True}), config)
        assert result["last_results"][0].ok is False
        assert ctx.workspace.read("three.txt") == "third value"
    finally:
        conn.close()


@pytest.mark.parametrize(("tool", "initial", "args", "expected"), [
    ("write_file", None, {"path": "target.txt", "content": "after"}, "after"),
    ("edit_file", "before", {"path": "target.txt", "find": "before",
                              "replace": "after"}, "after"),
    ("append_file", "before", {"path": "target.txt", "content": "tail"},
     "before\ntail"),
    ("run_python", None, {"code": "from pathlib import Path; "
     "Path('command-hit.txt').open('a').write('hit\\n')"}, None),
])
def test_fake_killed_process_between_effect_and_post_recovers_without_retry(
    tmp_path, tool, initial, args, expected,
):
    """Fake model call, real child-process kill, SQLite checkpoint and intent log."""
    root = tmp_path / "workspace"
    root.mkdir()
    target = root / "target.txt"
    if initial is not None:
        target.write_text(initial, encoding="utf-8")

    marker = tmp_path / "marker"
    result = tmp_path / "result.json"
    _kill_after_marker(_worker_args(tmp_path, "effect_crash", tool, args), marker)
    assert not result.exists()
    [intent_path] = (tmp_path / "traces").glob("tool-intents-*.jsonl")
    records = [json.loads(line) for line in intent_path.read_text(
        encoding="utf-8").splitlines()]
    assert [item["phase"] for item in records] == ["pre"]

    if tool == "run_python":
        command_file = root / "command-hit.txt"
        assert command_file.read_text(encoding="utf-8") == "hit\n"
    else:
        assert target.read_text(encoding="utf-8") == expected
        # A replayed write changes this fixed timestamp even if its content is identical.
        fixed_mtime = 1_600_000_000_000_000_000
        os.utime(target, ns=(fixed_mtime, fixed_mtime))

    resumed = _restart_worker(_worker_args(tmp_path, "effect_resume", tool, args), result)
    if tool == "run_python":
        assert resumed["interrupt"]["kind"] == "unknown_side_effect"
        assert resumed["interrupt"]["call_id"] == "call-1"
        assert command_file.read_text(encoding="utf-8") == "hit\n"
    else:
        assert resumed["interrupt"] is None
        assert resumed["results"][0]["ok"]
        assert target.read_text(encoding="utf-8") == expected
        assert target.stat().st_mtime_ns == fixed_mtime
        records = [json.loads(line) for line in intent_path.read_text(
            encoding="utf-8").splitlines()]
        assert [item["phase"] for item in records] == ["pre", "post"]


def test_fake_approval_checkpoint_survives_killed_process(tmp_path):
    """Fake model call; kill the paused process, then resume from SQLite in a new one."""
    root = tmp_path / "workspace"
    root.mkdir()
    args = {"path": "requirements.txt", "content": "reviewed dependency"}
    marker = tmp_path / "marker"
    result = tmp_path / "result.json"
    _kill_after_marker(_worker_args(tmp_path, "approval_pause", "write_file", args),
                       marker)
    assert not (root / "requirements.txt").exists()
    assert not result.exists()
    resumed = _restart_worker(_worker_args(tmp_path, "approval_resume", "write_file",
                                           args), result)
    assert resumed["interrupt"] is None
    assert resumed["results"][0]["ok"]
    assert (root / "requirements.txt").read_text(encoding="utf-8") == args["content"]
