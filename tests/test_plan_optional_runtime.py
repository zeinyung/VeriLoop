"""Plan and semantic observation are optional inputs to a shared runtime."""

import sqlite3
import sys
from contextlib import closing

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph

from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.planning import PlanningNodes
from agent.graph.nodes.recovery import RecoveryNode, record_terminal_round
from agent.graph.replan_policy import evaluate, record_round, recovery_scope
from agent.graph.state import AgentState, as_dict, initial_state
from agent.graph.verification_types import CheckSpec, ProgressSignal, RecoveryDecision
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.observability.events import EventBus, EventType
from agent.tools import registry
from agent.types import Plan, RunStatus, Step, ToolCall


def test_semantic_completion_does_not_reset_runtime():
    state = initial_state("progress", "inspect")
    state.update(iterations=3, no_progress_streak=2, progress=ProgressSignal(completed_step=True))
    assert record_terminal_round(state)["no_progress_streak"] == 3


def test_no_plan_stagnation():
    state = initial_state("progress", "inspect")
    state["iterations"] = 1
    state.update(record_round(state))
    state["iterations"] += 1
    assert evaluate(state).rule == "R4"


@pytest.fixture
def nodes(ctx, settings):
    return Nodes(
        Deps(
            settings=settings,
            llm=ScriptedClient(queue=[]),
            registry=registry,
            ctx=ctx,
            bus=EventBus(ctx.run_id),
            tool_names=registry.names(),
        )
    )


def batch(nodes, state, name, **args):
    state["iterations"] += 1
    call = {"id": str(state["iterations"]), "name": name, "args": args}
    message = AIMessage(content="", tool_calls=[call])
    state["messages"] = [message]
    updates = nodes.tools(state)
    state.update(updates)
    state["messages"] = [message, *updates["messages"]]
    state.update(nodes.collect_results(state))
    return state["last_results"][0]


def test_new_read_consumed_once(ctx, nodes):
    state = initial_state(ctx.run_id, "inspect")
    ctx.workspace.write("sample.py", "a=1")
    assert batch(nodes, state, "read_file", path="sample.py").ok
    assert state["progress"].read_only_progress
    state.update(nodes.collect_results(state))
    assert state["successful_reads"] == 1
    assert batch(nodes, state, "read_file", path="./sample.py", start_line=1).ok
    assert not state["progress"].read_only_progress
    assert batch(nodes, state, "read_file", path="sample.py", start_line=22).ok
    assert not state["progress"].read_only_progress
    ctx.workspace.write("sample.py", "a=2")
    assert batch(nodes, state, "read_file", path="sample.py").ok
    assert state["progress"].read_only_progress


@pytest.mark.parametrize("legacy", [False, True])
def test_changing_step_preserves_runtime_limits(ctx, nodes, legacy):
    state = initial_state(ctx.run_id, "inspect")
    if legacy:
        state.pop("recovery_scope_version", None)
    for i in range(3):
        state["plan"] = Plan(goal="fix", revision=i, steps=[Step(description=str(i))])
        result = batch(nodes, state, "read_file", path="missing.py")
        if i == 1 and not legacy:
            assert evaluate(state).rule == "R1"
    assert (result.failure.error_type == "repeat_guard") is (not legacy)


def test_net_workspace_progress_and_replay(ctx, nodes, settings):
    from agent.workspace.watcher import WorkspaceWatcher

    watcher = WorkspaceWatcher(ctx.workspace.root, record_path=settings.trace_dir / "writes.jsonl")
    ctx.scratch["workspace_watcher"] = watcher
    state = initial_state(ctx.run_id, "change")
    state["digest_history"] = [watcher.workspace_digest]
    for value, expected in [("x", True), ("x", False), ("y", True), ("x", False)]:
        assert batch(nodes, state, "write_file", path="sample.py", content=value).ok
        assert state["progress"].workspace_progress is expected
        state["digest_history"].append(watcher.workspace_digest)


def action(name, **args):
    return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])


@pytest.mark.parametrize("planned", [True, False])
@pytest.mark.parametrize("kind", ["execute", "read_only"])
def test_equivalent_gate_with_or_without_observer(monkeypatch, settings, workspace, planned, kind):
    workspace.write("a.py", "answer = 42")
    plan = Plan(goal="inspect", steps=[Step(description="inspect")])
    monkeypatch.setattr(PlanningNodes, "plan", lambda self, s: {"plan": plan} if planned else {})
    bus = EventBus("progress")
    calls = [action("read_file", path="a.py"), action("submit_result", summary="answer = 42")]
    observed = LLMResponse(text='{"summary":"done","step_satisfied":true,"verdict":"finish"}')
    llm = ScriptedClient(
        queue=[item for call in calls for item in ([call, observed] if planned else [call])]
        + [LLMResponse(text="ok")]
    )
    checks = []
    if kind == "execute":
        checks.append(
            CheckSpec(
                check_id="required",
                name="answer",
                source="task_meta",
                tool="run_command",
                command_template=[
                    sys.executable,
                    "-c",
                    "from a import answer; assert answer == 42",
                ],
            )
        )
    result = Agent(settings=settings, llm=llm).run(
        "Inspect answer", workspace=workspace.root, delivery_kind=kind, task_checks=checks, bus=bus
    )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.completion_status == ("verified" if checks else "unverified")
    assert (result.plan is not None) == planned
    assert sum("OBSERVER" in c["system"] for c in llm.calls) == (2 if planned else 0)
    rounds = [e.data for e in bus.history() if e.type is EventType.PROGRESS_EVALUATED]
    assert [r["read_only"] for r in rounds] == [True, False]
    assert [r["no_progress_streak"] for r in rounds] == [0, 1]


def test_planless_recovery_before_window(ctx, settings, nodes):
    state = initial_state(ctx.run_id, "inspect")
    for _ in range(2):
        batch(nodes, state, "read_file", path="missing.py")
    state["recovery_trigger"] = evaluate(state)
    assert state["recovery_trigger"].rule == "R1"
    llm = ScriptedClient(queue=[LLMResponse(text='{"decision":"replan","reason":"try again"}')])
    deps = Deps(settings=settings, llm=llm, registry=registry, ctx=ctx, bus=EventBus(ctx.run_id))
    state.update(RecoveryNode(deps)(state))
    assert state["recovery_decision"] is RecoveryDecision.ADJUST
    assert not state["recovery_window"].allow_same_attempt
    assert state["replans"] == 0
    refused = batch(nodes, state, "read_file", path="missing.py")
    assert refused.failure.error_type == "recovery_constraint"


def test_unknown_scope_rejected():
    state = initial_state("legacy", "inspect")
    state["recovery_scope_version"] = 99
    with pytest.raises(ValueError, match="scope version"):
        recovery_scope(state)


@pytest.mark.parametrize("legacy", [True, False])
def test_sqlite_restore_does_not_regrant_attempts(tmp_path, ctx, nodes, legacy):
    state = initial_state(ctx.run_id, "inspect")
    state["plan"] = Plan(goal="inspect", steps=[Step(id="one", description="inspect")])
    if legacy:
        del state["recovery_scope_version"]
    for _ in range(2):
        batch(nodes, state, "read_file", path="absent.py")
    assert evaluate(state).rule == "R1"
    if legacy:
        del state["progress_read_fingerprints"]
        assert recovery_scope(state) == "p0:sone:e0"

    def checkpoint():
        graph = StateGraph(AgentState)
        graph.add_node("save", lambda _: {})
        graph.set_entry_point("save")
        graph.set_finish_point("save")
        return graph

    path = tmp_path / "scope.sqlite"
    config = {"configurable": {"thread_id": ctx.run_id}}
    with closing(sqlite3.connect(path, check_same_thread=False)) as conn:
        app = checkpoint().compile(checkpointer=SqliteSaver(conn))
        app.invoke(state, config=config, durability="sync")
    with closing(sqlite3.connect(path, check_same_thread=False)) as conn:
        app = checkpoint().compile(checkpointer=SqliteSaver(conn))
        restored = app.get_state(config).values
    assert as_dict(restored)["recovery_scope_version"] == (1 if legacy else 2)
    assert recovery_scope(restored) == recovery_scope(state)
    assert evaluate(restored) == evaluate(state)
    assert (
        batch(nodes, restored, "read_file", path="absent.py").failure.error_type == "repeat_guard"
    )


def test_no_plan_recovers_then_submits(monkeypatch, workspace, settings):
    monkeypatch.setattr(PlanningNodes, "plan", lambda self, state: {})
    workspace.write("real.py", "value = 42")
    bus = EventBus("no-plan")
    llm = ScriptedClient(
        queue=[
            action("read_file", path="missing.py"),
            action("read_file", path="missing.py"),
            LLMResponse(text='{"decision":"replan","reason":"use the actual file"}'),
            action("read_file", path="real.py"),
            action("submit_result", summary="value is 42"),
            LLMResponse(text="done"),
        ]
    )
    result = Agent(settings=settings, llm=llm).run(
        "inspect", workspace=workspace.root, delivery_kind="read_only", bus=bus
    )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.plan is None and result.iterations == 4
    assert result.completion_status == "unverified"
    decisions = [e.data["decision"] for e in bus.history() if e.type is EventType.RECOVERY_DECIDED]
    assert decisions == ["adjust"]
    assert not any("OBSERVER" in c["system"] for c in llm.calls)


def test_no_plan_rejected_without_trusted_checks(monkeypatch, workspace, settings):
    monkeypatch.setattr(PlanningNodes, "plan", lambda self, state: {})
    settings.max_iterations = 1
    llm = ScriptedClient(queue=[action("submit_result", summary="finished")])
    result = Agent(settings=settings, llm=llm).run("implement", workspace=workspace.root)
    assert result.status is not RunStatus.SUCCEEDED
    assert result.completion_status == "unverified"
    assert result.iterations == 1 and result.plan is None


def test_archived_reads_use_content_not_preview(ctx, settings, nodes):
    settings.context_archive_enabled = True
    settings.context_output_threshold = 100
    state = initial_state(ctx.run_id, "inspect")
    for middle, expected in [("x", True), ("x", False), ("y", True)]:
        ctx.workspace.write("large.txt", "head\n" * 2000 + middle + "\nend" * 2000)
        result = batch(
            nodes, state, "read_file", path="large.txt", end_line=5000 + state["iterations"]
        )
        assert result.ok and "context_output" in result.metadata
        assert state["progress"].read_only_progress is expected
    assert len(as_dict(state)["progress_read_fingerprints"]) == 2


def test_progress_on_unrelated_read_preserves_window(ctx, settings, nodes):
    from agent.graph.nodes.completion import CompletionNodes
    from agent.graph.verification import CompletionGate
    from agent.types import RecoveryWindow

    state = initial_state(ctx.run_id, "inspect")
    state["recovery_epoch"] = 1
    state["recovery_window"] = RecoveryWindow(
        trigger_key="R1:window:0",
        decision="adjust",
        recovery_epoch=1,
        baseline_tool_family="command_execution",
        baseline_attempt_digest="a" * 64,
        baseline_failure_digest="b" * 64,
        allow_same_attempt=False,
        corrections_remaining=1,
        executions_remaining=1,
        opened_iteration=0,
    )
    ctx.workspace.write("tip.txt", "inspect this file")
    assert batch(nodes, state, "read_file", path="tip.txt").ok
    deps = Deps(
        settings=settings,
        llm=ScriptedClient([]),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
    )
    node = CompletionNodes(
        deps, CompletionGate(ctx, []), memory_runtime=None, gate_enabled=True, replan_enabled=True
    )
    state.update(node.completion(state))
    assert state["progress"].read_only_progress
    assert state["no_progress_streak"] == 0
    assert state["recovery_window"].executions_remaining == 1
    assert not state["recovery_window"].allow_same_attempt
