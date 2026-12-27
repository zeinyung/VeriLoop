import pytest

from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.observability.events import EventBus, EventType
from agent.types import RunStatus, ToolCall


def action(name, **kwargs):
    return LLMResponse(tool_calls=[ToolCall(name=name, arguments=kwargs)])


PLAN = LLMResponse(text='{"steps":[{"description":"Read it"},{"description":"Report it"}]}')


@pytest.mark.parametrize("strategy", ["react", "plan_execute"])
def test_direct_actor(settings, workspace, strategy):
    workspace.write("a.py", "answer = 42")
    bus = EventBus()
    llm = ScriptedClient(
        queue=([PLAN] if strategy == "plan_execute" else [])
        + [
            action("read_file", path="a.py"),
            action("submit_result", summary="42"),
            LLMResponse(text="ok"),
        ]
    )
    result = Agent(settings=settings, llm=llm).run(
        "inspect", strategy=strategy, delivery_kind="read_only", workspace=workspace.root, bus=bus
    )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.requested_strategy == result.active_strategy == strategy
    assert result.strategy_switch_count == 0
    assert len(llm.calls) == (4 if strategy == "plan_execute" else 3)
    assert not any("OBSERVER" in c["system"] for c in llm.calls)
    steps = [e.data["step_id"] for e in bus.history() if e.type is EventType.STEP_STARTED]
    assert steps == [None, None]
    if strategy == "plan_execute":
        assert all(s.attempts == 0 for s in result.plan.steps)
        for c in llm.calls[1:3]:
            assert "Report it" in str(c["messages"])
            assert "first unfinished" not in str(c)
    else:
        assert result.plan is None


def test_invalid_strategy_and_snapshots(settings):
    from agent.graph.strategy import validate_strategy

    with pytest.raises(ValueError, match="strategy"):
        Agent(settings=settings, llm=ScriptedClient()).run("inspect", strategy="unknown")
    for version in (1, 2):
        validate_strategy({"version": version}, {})
    snap = {"version": 3, "requested_strategy": "react", "strategy_version": 1}
    valid = dict(active_strategy="react", strategy_switch_count=0, strategy_reason="manual")
    validate_strategy(snap, valid)
    for key in valid:
        with pytest.raises(ValueError):
            validate_strategy(snap, {k: v for k, v in valid.items() if k != key})
    with pytest.raises(ValueError):
        validate_strategy(snap, {**valid, "active_strategy": "legacy"})


def test_strategy_resume(settings, workspace, caplog):
    bus = EventBus()
    llm = ScriptedClient(
        queue=[
            action(
                "propose_goal_checks",
                checks=[
                    {
                        "requirement": "passes tests",
                        "command": ["python", "-m", "pytest"],
                        "coverage": "check the code",
                    }
                ],
            )
        ]
    )
    first = Agent(settings=settings, llm=llm).run(
        "inspect", strategy="react", workspace=workspace.root, bus=bus
    )
    assert first.status is RunStatus.ACTING
    assert first.active_strategy == "react"
    agent = Agent(settings=settings, llm=ScriptedClient())
    args = dict(run_id=first.run_id, workspace=workspace.root, resume={"approved": False})
    refused = agent.run("inspect", strategy="legacy", **args)
    assert "strategy cannot be replaced" in refused.error
    resumed = agent.run("inspect", bus=bus, **args)
    assert "event subscriber failed" not in caplog.text
    assert resumed.active_strategy == resumed.requested_strategy == "react"
    assert resumed.iterations > first.iterations


@pytest.mark.parametrize("version", [1, 2, 3])
def test_resume_original_snapshot(monkeypatch, settings, workspace, version):
    from langgraph.graph.state import CompiledStateGraph

    original = CompiledStateGraph.invoke

    def old_snapshot(self, state, *args, **kwargs):
        if not isinstance(state, dict):
            return original(self, state, *args, **kwargs)
        for key in ("active_strategy", "strategy_reason", "strategy_switch_count"):
            del state[key]
        trusted = state["trusted_run"]
        trusted["version"] = version
        del trusted["strategy_version"], trusted["requested_strategy"]
        if version == 1:
            del trusted["contract"]
        return original(self, state, *args, **kwargs)

    if version < 3:
        monkeypatch.setattr(CompiledStateGraph, "invoke", old_snapshot)
    strategy = "legacy" if version < 3 else "plan_execute"
    llm = ScriptedClient(queue=[PLAN, action("write_file", path="pyproject.toml", content="x")])
    paused = Agent(settings=settings, llm=llm).run(
        "change", workspace=workspace.root, strategy=strategy
    )
    assert paused.summary == "Awaiting tool approval"
    resumed = Agent(settings=settings, llm=ScriptedClient()).run(
        "change", workspace=workspace.root, run_id=paused.run_id, resume={"approved": False}
    )
    assert resumed.active_strategy == resumed.requested_strategy == strategy
    assert resumed.error == "hard risk deny"
    assert not (workspace.root / "pyproject.toml").exists()


@pytest.mark.parametrize("strategy", ["react", "plan_execute"])
def test_recovery_replans_only_when_guided(settings, workspace, strategy):
    workspace.write("a.py", "answer = 42")
    missing = action("read_file", path="missing.py")
    judge = LLMResponse(text='{"decision":"replan","reason":"Wrong path"}')
    revised = LLMResponse(text='{"steps":[{"description":"Read a.py instead"}]}')
    guided = strategy == "plan_execute"
    llm = ScriptedClient(
        queue=(
            ([PLAN] if guided else [])
            + [missing, action("read_file", path="missing.py"), judge]
            + ([revised] if guided else [])
            + [
                action("read_file", path="a.py"),
                action("submit_result", summary="42"),
                LLMResponse(text="done"),
            ]
        )
    )
    result = Agent(settings=settings, llm=llm).run(
        "inspect", strategy=strategy, delivery_kind="read_only", workspace=workspace.root
    )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.active_strategy == strategy
    assert result.strategy_switch_count == 0
    if guided:
        assert result.plan.revision == 1
        assert [s.description for s in result.plan.steps] == ["Read a.py instead"]
        assert "Read a.py instead" in str(llm.calls[-2]["messages"])
        assert "first unfinished" not in str(llm.calls[-2]["messages"])
    else:
        assert result.plan is None


def test_cli_strategy(monkeypatch, settings):
    from typer.testing import CliRunner

    from agent import cli
    from agent.types import RunResult

    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    def fake_run(self, task, **kwargs):
        assert kwargs["strategy"] == "plan_execute"
        return RunResult(run_id="r", task=task, status=RunStatus.SUCCEEDED)

    monkeypatch.setattr(Agent, "run", fake_run)
    monkeypatch.setattr(Agent, "__init__", lambda self, **kwargs: None)
    args = ["run", "inspect", "--no-memory", "--no-retrieval", "--strategy"]
    assert CliRunner().invoke(cli.app, args + ["plan_execute"]).exit_code == 0
    assert CliRunner().invoke(cli.app, args + ["invalid"]).exit_code == 2
