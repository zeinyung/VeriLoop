import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.graph.replan_policy import ReplanTrigger
from agent.graph.state import initial_state
from agent.graph.strategy import select_strategy, validate_strategy
from agent.graph.verification_types import RecoveryDecision
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.observability.events import EventBus, EventType
from agent.types import RunStatus, ToolCall

PLAN = LLMResponse(text='{"steps":[{"description":"Find actual path"}]}')
JUDGE = LLMResponse(text='{"decision":"replan","reason":"Wrong path"}')


def call(name, **args):
    return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])


def failures():
    return [call("read_file", path="absent") for _ in range(2)] + [JUDGE]


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("先阅读接口，再基于接口实现客户端。", "explicit_dependency"),
        ("First parse inputs, then validate the result.", "explicit_dependency"),
        ("First define x.py, then edit y.py.", "explicit_dependency"),
        ("1. Read\n2. Implement", "ordered_subtasks"),
        ("1、检查\n2、实现", "ordered_subtasks"),
        ("复杂重构" * 500, "default_react"),
        ("修复\n```\n1. A\n2. B\n```", "default_react"),
        ("Example:\n1. A\n2. B", "default_react"),
        ("示例：先解析 A，再实现 B", "default_react"),
        ("fix `first A then B`", "default_react"),
        ("1. inspect", "default_react"),
    ],
)
def test_classifier(task, expected):
    assert select_strategy(task, "auto") == (
        "react" if expected == "default_react" else "plan_execute",
        expected,
    )


@pytest.mark.parametrize("rule", ["R1", "R2", "R3", "R4", "R5", "R6"])
def test_switch_guards(rule):
    from agent.graph.strategy import upgrade_reason
    from agent.graph.verification_types import CompletionDecision

    state = initial_state("id", "inspect", trusted_run={"requested_strategy": "auto"})
    state.update(
        iterations=2,
        recovery_decision=RecoveryDecision.ADJUST,
        recovery_trigger=ReplanTrigger(rule, 1, "key", "reason"),
    )
    if rule in {"R2", "R5"}:
        assert not upgrade_reason(state, 4)
        return
    assert upgrade_reason(state, 4) == rule
    assert not upgrade_reason(state, 3)
    for key, value in [
        ("submission", {}),
        ("submission_revalidation_pending", True),
        ("submission_accepted", True),
        ("finished", True),
        ("strategy_switch_count", 1),
        ("recovery_trigger", None),
        ("program_stop_reason", "halt"),
        ("recovery_decision", RecoveryDecision.RETRY),
        ("recovery_decision", RecoveryDecision.CONTINUE),
        ("trusted_run", {"requested_strategy": "react"}),
        ("active_strategy", "plan_execute"),
        ("proposed_checks", ["pending"]),
    ]:
        assert not upgrade_reason({**state, key: value}, 4)
    for key in ("unexecuted_submission_checks", "invalid_checks"):
        gate = CompletionDecision(
            allowed=False, status="unverified", reasons=[], evidence_ids=[], **{key: ["required"]}
        )
        assert not upgrade_reason({**state, "completion": gate}, 4)


def test_switch_once_and_resume(settings, workspace):
    bus = EventBus()
    llm = ScriptedClient(
        queue=[*failures(), PLAN, call("write_file", path="pyproject.toml", content="blocked")]
    )
    paused = Agent(settings=settings, llm=llm, _evaluation_variant="auto_v1").run(
        "inspect", strategy="auto", delivery_kind="read_only", workspace=workspace.root, bus=bus
    )
    assert paused.summary == "Awaiting tool approval", paused.error
    assert paused.active_strategy == "plan_execute"
    assert paused.strategy_switch_count == 1
    assert "absent" in str(llm.calls[3]["messages"])
    assert "read_only" in str(llm.calls[3]["messages"])
    assert "workspace_digest" in str(llm.calls[3]["messages"])
    with closing(sqlite3.connect(settings.trace_dir / "checkpoints.sqlite")) as conn:
        values = SqliteSaver(conn).get({"configurable": {"thread_id": paused.run_id}})[
            "channel_values"
        ]
        assert values["no_progress_streak"] == 2
        assert not values["recovery_window"].allow_same_attempt
        assert values["replans"] == 0
        assert values["trusted_run"]["contract"]["delivery_kind"] == "read_only"
        validate_strategy(values["trusted_run"], values)
        with pytest.raises(ValueError):
            validate_strategy(values["trusted_run"], {**values, "strategy_switch_count": 2})
    denied = Agent(settings=settings, llm=ScriptedClient()).run(
        "inspect",
        workspace=workspace.root,
        run_id=paused.run_id,
        resume={"approved": False},
        bus=bus,
    )
    assert denied.error == "hard risk deny"
    assert denied.strategy_switch_count == 1
    assert denied.active_strategy == "plan_execute"
    assert [e.type.value for e in bus.history() if e.type.value.startswith("strategy.")] == [
        "strategy.selected",
        "strategy.switch_requested",
        "strategy.switched",
    ]


@pytest.mark.parametrize("boundary", ["plan", "context_prepare"])
def test_reopen_before_or_after_upgrade(settings, workspace, boundary, monkeypatch):
    from agent.graph.nodes.context_prepare import ContextPrepareNode
    from agent.graph.nodes.planning import PlanningNodes

    workspace.write("a.py", "answer = 42")
    cls, name = (PlanningNodes, "plan") if boundary == "plan" else (ContextPrepareNode, "__call__")
    original = getattr(cls, name)

    def crash(self, state):
        if state.get("pending_upgrade") or state.get("strategy_switch_count"):
            raise RuntimeError("simulated stop")
        return original(self, state)

    with monkeypatch.context() as patch:
        patch.setattr(cls, name, crash)
        result = Agent(
            settings=settings,
            _evaluation_variant="auto_v1",
            llm=ScriptedClient(queue=[*failures(), PLAN]),
        ).run("inspect", strategy="auto", workspace=workspace.root, delivery_kind="read_only")
    assert "simulated stop" in result.error
    assert result.strategy_switch_count == int(boundary == "context_prepare")
    assert result.active_strategy == ("react" if boundary == "plan" else "plan_execute")
    next_llm = ScriptedClient(
        queue=(
            ([PLAN] if boundary == "plan" else [])
            + [
                call("read_file", path="a.py"),
                call("submit_result", summary="42"),
                LLMResponse(text="ok"),
            ]
        )
    )
    bus = EventBus()
    resumed = Agent(settings=settings, llm=next_llm).run(
        "inspect", workspace=workspace.root, run_id=result.run_id, resume={}, bus=bus
    )
    assert resumed.status is RunStatus.SUCCEEDED, resumed.error
    assert resumed.active_strategy == "plan_execute"
    assert resumed.strategy_switch_count == 1
    assert resumed.iterations == 4
    assert sum(c.get("schema_name") == "plan" for c in next_llm.calls) == int(boundary == "plan")
    assert not any(e.type is EventType.STRATEGY_SELECTED for e in bus.history())


def test_cross_process_does_not_reclassify(settings, workspace):
    llm = ScriptedClient(
        queue=[*failures(), PLAN, call("write_file", path="pyproject.toml", content="blocked")]
    )
    paused = Agent(settings=settings, llm=llm, _evaluation_variant="auto_v1").run(
        "inspect", strategy="auto", workspace=workspace.root
    )
    assert paused.strategy_switch_count == 1
    worker = """
import sys
from pathlib import Path
from agent.config import Settings
from agent.loop import Agent
from agent.llm.scripted import ScriptedClient
config = Settings(_env_file=None, sandbox="local", trace_dir=Path(sys.argv[1]))
llm = ScriptedClient()
result = Agent(settings=config, llm=llm).run(
    "inspect", workspace=sys.argv[2], run_id=sys.argv[3], resume={"approved": False}
)
assert result.requested_strategy == "auto"
assert (result.active_strategy, result.strategy_switch_count) == ("plan_execute", 1), result
assert result.error == "hard risk deny" and not llm.calls, result.error
"""
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            worker,
            str(settings.trace_dir),
            str(workspace.root),
            paused.run_id,
        ],
        timeout=30,
        text=True,
        capture_output=True,
    )
    assert process.returncode == 0, process.stderr
    assert not (workspace.root / "pyproject.toml").exists()


@pytest.mark.parametrize("limit", [0, 1])
def test_auto_initial_plan_obeys_replan_limit(settings, workspace, limit):
    settings.max_replans = limit
    workspace.write("a.py", "answer = 42")
    llm = ScriptedClient(
        queue=[
            PLAN,
            *failures(),
            *([PLAN] if limit else []),
            call("read_file", path="a.py"),
            call("submit_result", summary="42"),
            LLMResponse(text="ok"),
        ]
    )
    result = Agent(settings=settings, llm=llm, _evaluation_variant="auto_v1").run(
        "First inspect the source then report",
        strategy="auto",
        workspace=workspace.root,
        delivery_kind="read_only",
    )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.strategy_reason == "explicit_dependency"
    assert result.active_strategy == "plan_execute"
    assert result.strategy_switch_count == 0
    assert result.plan.revision == limit


def test_no_upgrade_with_one_remaining_turn(settings, workspace):
    settings.max_iterations = 3
    llm = ScriptedClient(queue=[*failures(), LLMResponse(text="no more actions")])
    result = Agent(settings=settings, llm=llm, _evaluation_variant="auto_v1").run(
        "inspect", strategy="auto", workspace=workspace.root
    )
    assert result.status is RunStatus.ABORTED
    assert result.active_strategy == "react"
    assert result.iterations == 3
    assert not any(c.get("schema_name") == "plan" for c in llm.calls)


def test_failed_plan_does_not_switch(settings, workspace):
    bus = EventBus()
    llm = ScriptedClient(queue=failures())
    result = Agent(settings=settings, llm=llm, _evaluation_variant="auto_v1").run(
        "inspect", strategy="auto", workspace=workspace.root, bus=bus
    )
    assert result.status is RunStatus.ABORTED
    assert result.active_strategy == "react"
    assert not result.strategy_switch_count
    assert "StructuredOutputError" in result.error
    assert not any(e.type is EventType.STRATEGY_SWITCHED for e in bus.history())
