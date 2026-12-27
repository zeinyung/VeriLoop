"""Continuous tool-failure tracking and finite recovery-window tests."""

from __future__ import annotations

import sqlite3

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph

from agent.graph.nodes import Deps, Nodes
from agent.graph.replan_policy import evaluate, record_tool_outcomes
from agent.graph.state import AgentState, initial_state
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tool_failures import attempt_digest, make_failure
from agent.tools import registry
from agent.types import Plan, RecoveryWindow, Step, ToolCall, ToolResult
from agent.workspace.watcher import WorkspaceWatcher


def _state() -> AgentState:
    state = initial_state("failures", "repair")
    state["iterations"] = 1
    state["plan"] = Plan(goal="repair", steps=[Step(id="step-1", description="repair")])
    return state


def _failure(
    call: ToolCall,
    root: str,
    *,
    execution_attempted: bool = True,
    counts_toward_streak: bool = True,
) -> ToolResult:
    return ToolResult(
        call_id=call.id,
        tool=call.name,
        ok=False,
        error="safe model-visible error",
        failure=make_failure(
            "command_failed" if execution_attempted else "invalid_arguments",
            "change_approach" if execution_attempted else "change_arguments",
            "test",
            stable_fields={"root": root},
            execution_attempted=execution_attempted,
            counts_toward_streak=counts_toward_streak,
        ),
    )


def _record(state: AgentState, call: ToolCall, result: ToolResult) -> None:
    state.update(record_tool_outcomes(state, [call], [result]))


def test_attempt_digest_is_order_independent_and_history_contains_no_arguments() -> None:
    secret = "sk-private-value"
    first = attempt_digest("run_command", {"token": secret, "x": 1})
    second = attempt_digest("run_command", {"x": 1, "token": secret})
    assert first == second
    assert secret not in first

    state = _state()
    call = ToolCall(name="run_command", arguments={"token": secret, "x": 1})
    _record(state, call, _failure(call, "root"))
    assert secret not in state["failure_history"][0].model_dump_json()


def test_a_b_a_is_not_an_identical_attempt_or_root_streak() -> None:
    state = _state()
    for index, (argument, root) in enumerate([("A", "one"), ("B", "two"), ("A", "one")]):
        call = ToolCall(
            id=f"call-{index}", name="run_command", arguments={"command": argument}
        )
        _record(state, call, _failure(call, root))
    streak = next(iter(state["failure_streaks"].values()))
    assert streak.attempt_count == 1
    assert streak.root_count == 1
    assert evaluate(state) is None


def test_changed_arguments_with_same_root_trigger_root_r1() -> None:
    state = _state()
    for index, command in enumerate(["first", "second"]):
        call = ToolCall(
            id=f"call-{index}", name="run_command", arguments={"command": command}
        )
        _record(state, call, _failure(call, "same root"))
    trigger = evaluate(state)
    assert trigger is not None
    assert trigger.trigger_key.startswith("R1:root:")


def test_success_only_clears_its_tool_family_streak() -> None:
    state = _state()
    test_call = ToolCall(name="run_tests", arguments={"path": "."})
    _record(state, test_call, _failure(test_call, "tests"))

    read = ToolCall(name="read_file", arguments={"path": "a.py"})
    _record(state, read, ToolResult(call_id=read.id, tool=read.name, ok=True))
    assert any(item.tool_family == "test_execution" for item in state["failure_streaks"].values())

    passed = ToolCall(name="run_tests", arguments={"path": "."})
    _record(state, passed, ToolResult(call_id=passed.id, tool=passed.name, ok=True))
    assert state["failure_streaks"] == {}


def test_workspace_change_does_not_hide_the_same_failure_root() -> None:
    state = _state()
    for index, version in enumerate([0, 1]):
        state["workspace_version"] = version
        call = ToolCall(id=f"test-{index}", name="run_tests", arguments={"path": "."})
        _record(state, call, _failure(call, "same test failure"))
    assert next(iter(state["failure_streaks"].values())).root_count == 2
    assert evaluate(state) is not None


def test_window_separates_correction_and_execution_budgets() -> None:
    state = _state()
    baseline = ToolCall(name="run_command", arguments={"command": "bad"})
    state["recovery_epoch"] = 1
    state["recovery_window"] = RecoveryWindow(
        trigger_key="R1:root:abc:e0",
        decision="retry",
        recovery_epoch=1,
        baseline_tool_family="command_execution",
        baseline_attempt_digest=attempt_digest(baseline.name, baseline.arguments),
        baseline_failure_digest="a" * 64,
        allow_same_attempt=False,
        corrections_remaining=2,
        executions_remaining=2,
        opened_iteration=1,
    )
    for index in range(2):
        call = ToolCall(
            id=f"correction-{index}",
            name="run_command",
            arguments={"command": f"bad-{index}"},
        )
        _record(state, call, _failure(call, f"invalid-{index}", execution_attempted=False))
    window = state["recovery_window"]
    assert window.corrections_remaining == 0
    assert window.executions_remaining == 2
    assert window.exhausted

    # A later unrelated success in the batch cannot replenish correction credits.
    write = ToolCall(name="write_file", arguments={"path": "x.py", "content": "x"})
    _record(state, write, ToolResult(call_id=write.id, tool=write.name, ok=True))
    assert state["recovery_window"].executions_remaining == 1
    assert state["recovery_window"].exhausted
    assert evaluate(state).trigger_key == "R1:window:1"


def test_successful_unrelated_execution_consumes_budget_but_intent_replay_does_not() -> None:
    state = _state()
    state["recovery_epoch"] = 1
    state["recovery_window"] = RecoveryWindow(
        trigger_key="R1:root:abc:e0",
        decision="adjust",
        recovery_epoch=1,
        baseline_tool_family="test_execution",
        baseline_attempt_digest="a" * 64,
        baseline_failure_digest="b" * 64,
        allow_same_attempt=False,
        corrections_remaining=2,
        executions_remaining=2,
        opened_iteration=1,
    )
    write = ToolCall(name="write_file", arguments={"path": "a.py", "content": "x"})
    _record(
        state,
        write,
        ToolResult(
            call_id=write.id,
            tool=write.name,
            ok=True,
            metadata={"execution_attempted": True},
        ),
    )
    assert state["recovery_window"].executions_remaining == 1

    replay = ToolCall(name="write_file", arguments={"path": "b.py", "content": "x"})
    _record(
        state,
        replay,
        ToolResult(
            call_id=replay.id,
            tool=replay.name,
            ok=True,
            metadata={"execution_attempted": False},
        ),
    )
    assert state["recovery_window"].executions_remaining == 1


def test_non_executed_refusal_does_not_create_a_failure_streak() -> None:
    state = _state()
    call = ToolCall(name="run_command", arguments={"command": "blocked"})
    _record(
        state,
        call,
        _failure(call, "approval", execution_attempted=False, counts_toward_streak=False),
    )
    assert state["failure_streaks"] == {}
    assert state["failure_history"] == []


def test_old_checkpoint_without_new_fields_starts_with_empty_tracking() -> None:
    state = _state()
    for field in (
        "failure_history", "failure_streaks", "call_attempts",
        "recovery_epoch", "recovery_window",
    ):
        state.pop(field, None)
    call = ToolCall(name="run_tests", arguments={"path": "."})
    update = record_tool_outcomes(state, [call], [_failure(call, "root")])
    assert len(update["failure_history"]) == 1
    assert next(iter(update["failure_streaks"].values())).attempt_count == 1


def test_sqlite_checkpoint_preserves_recovery_window_budget(tmp_path) -> None:
    state = _state()
    state["recovery_epoch"] = 3
    state["recovery_window"] = RecoveryWindow(
        trigger_key="R1:root:abc:e2",
        decision="adjust",
        recovery_epoch=3,
        baseline_tool_family="command_execution",
        baseline_attempt_digest="a" * 64,
        baseline_failure_digest="b" * 64,
        allow_same_attempt=False,
        corrections_remaining=1,
        executions_remaining=2,
        opened_iteration=1,
    )
    graph = StateGraph(AgentState)
    graph.add_node("save", lambda _: {})
    graph.set_entry_point("save")
    graph.set_finish_point("save")
    connection = sqlite3.connect(tmp_path / "failure.sqlite", check_same_thread=False)
    try:
        compiled = graph.compile(checkpointer=SqliteSaver(connection))
        config = {"configurable": {"thread_id": "failure-window"}}
        compiled.invoke(state, config=config)
        restored = compiled.get_state(config).values
    finally:
        connection.close()
    window = RecoveryWindow.model_validate(restored["recovery_window"])
    assert restored["recovery_epoch"] == 3
    assert window.corrections_remaining == 1
    assert window.executions_remaining == 2


def test_adjust_rejects_baseline_but_allows_a_changed_call(ctx, settings, monkeypatch) -> None:
    deps = Deps(
        settings=settings,
        llm=ScriptedClient.demo(),
        registry=registry,
        ctx=ctx,
        bus=EventBus(),
        tool_names=registry.names(),
    )
    node = Nodes(deps).tools
    invoked: list[str] = []

    def fake_invoke(payload, *, runtime):
        call = payload["messages"][0].tool_calls[0]
        invoked.append(call["id"])
        result = ToolResult(call_id=call["id"], tool=call["name"], ok=True, content="ok")
        return {"messages": [ToolMessage(
            content="ok", name=call["name"], tool_call_id=call["id"],
            artifact=result.model_dump(),
        )]}

    monkeypatch.setattr(node.node, "invoke", fake_invoke)
    state = _state()
    baseline_args = {"path": "."}
    state["recovery_epoch"] = 1
    state["recovery_window"] = RecoveryWindow(
        trigger_key="R1:attempt:abc:e0",
        decision="adjust",
        recovery_epoch=1,
        baseline_tool_family="workspace_read",
        baseline_attempt_digest=attempt_digest("list_dir", baseline_args),
        baseline_failure_digest="a" * 64,
        allow_same_attempt=False,
        corrections_remaining=2,
        executions_remaining=2,
        opened_iteration=1,
    )
    state["messages"] = [AIMessage(content="", tool_calls=[
        {"id": "same", "name": "list_dir", "args": baseline_args},
        {"id": "changed", "name": "list_dir", "args": {"path": "agent"}},
    ])]
    update = node(state)
    assert update["last_results"][0].failure.error_type == "recovery_constraint"
    assert update["last_results"][1].ok
    assert invoked == ["changed"]


def test_adjust_retest_tracks_content_not_call_or_version(ctx, settings, monkeypatch):
    watcher = WorkspaceWatcher(ctx.workspace.root, record_path=settings.trace_dir / "watcher.jsonl")
    ctx.scratch["workspace_watcher"] = watcher
    node = Nodes(Deps(settings=settings, llm=ScriptedClient.demo(), registry=registry,
                      ctx=ctx, bus=EventBus(), tool_names=registry.names())).tools
    invoked = []
    target = ctx.workspace.root / "target.py"
    state = _state()
    state["trusted_run"] = {"progress_version": 3}
    call = ToolCall(id="failed", name="run_tests", arguments={})
    digest = attempt_digest(call.name, call.arguments)

    def change(content):
        target.write_text(content, encoding="utf-8")
        watcher.scan(full=True)
        state.update(workspace_version=watcher.workspace_version,
                     workspace_digest=watcher.workspace_digest)

    def invoke(payload, *, runtime):
        request = payload["messages"][0].tool_calls[0]
        invoked.append(request["id"])
        failure = _failure(call, "different failure")
        return {"messages": [ToolMessage(content="failed", tool_call_id=request["id"],
                                         artifact=failure.model_dump())]}

    def run(*ids):
        state["messages"] = [AIMessage(content="", tool_calls=[
            {"id": i, "name": "run_tests", "args": {}} for i in ids
        ])]
        return node(state)["last_results"]

    monkeypatch.setattr(node.node, "invoke", invoke)
    change("original")
    failed = _failure(call, "original failure")
    failed.metadata.update(workspace_before=watcher.workspace_digest,
                           workspace_digest=watcher.workspace_digest)
    _record(state, call, failed)
    state["recovery_window"] = RecoveryWindow(
        trigger_key="R2", decision="adjust", recovery_epoch=1,
        baseline_tool_family="test_execution", baseline_attempt_digest=digest,
        baseline_failure_digest=failed.failure.failure_digest, allow_same_attempt=False,
        corrections_remaining=2, executions_remaining=2, opened_iteration=1,
    )
    change("edited")
    change("original")
    assert run("rollback")[0].failure.error_type == "recovery_constraint"
    change("fixed")
    state["trusted_run"]["progress_version"] = 2
    assert run("old")[0].failure.error_type == "recovery_constraint"
    state["trusted_run"]["progress_version"] = 3
    state["recovery_window"].exhausted = True
    assert run("exhausted")[0].failure.error_type == "recovery_constraint"
    state["recovery_window"].exhausted = False
    retest, duplicate = run("retest", "duplicate")
    assert invoked == ["retest"]
    assert duplicate.failure.error_type == "recovery_constraint"
    _record(state, call.model_copy(update={"id": "retest"}), retest)
    assert state["recovery_window"].executions_remaining == 1
    assert run("unchanged")[0].failure.error_type == "recovery_constraint"
    assert invoked == ["retest"]
