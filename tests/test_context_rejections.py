"""Rejected inputs are observable even when no model request is sent."""

import json
import sqlite3
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.context.budget import ContextBudget
from agent.errors import ConfigError, ContextBudgetError, ProviderContextOverflow
from agent.graph.nodes.common import Deps, ModelNode
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.llm.structured import PlanOutput
from agent.loop import Agent
from agent.observability.events import EventBus, EventType
from agent.observability.metrics import RunMetrics
from agent.run_recovery import recovery_blocker
from agent.runtime_state import read_snapshots
from agent.tools import registry
from agent.types import Plan, RunStatus, ToolCall, Usage


@pytest.mark.parametrize("kind", ["message", "segments", "structured", "schema"])
def test_budget_rejection_is_counted_without_a_model_call(ctx, settings, kind):
    settings.context_window = 4000
    settings.max_tokens = 256
    llm = ScriptedClient(queue=[])
    bus = EventBus(ctx.run_id)
    metrics = RunMetrics(ctx.run_id)
    metrics.attach(bus)
    node = ModelNode(Deps(settings=settings, llm=llm, registry=registry, ctx=ctx, bus=bus))
    with pytest.raises((ContextBudgetError, ConfigError)):
        if kind == "segments":
            node._complete(
                system="system", label="act", segments={"task": [HumanMessage(content="x" * 20000)]}
            )
        elif kind == "structured":
            node._call_structured(
                system="system",
                user="x" * 20000,
                label="plan",
                output_model=PlanOutput,
                schema_name="plan",
            )
        else:
            node._call(
                system="s" * 10000 if kind == "schema" else "system",
                user="x" * 20000,
                label="observe",
            )
    events = [e for e in bus.history() if e.type.value == "context.budget_rejected"]
    assert len(events) == 1
    assert events[0].data["reason_code"]
    assert events[0].data["window"] == 4000
    assert "x" * 100 not in str(events[0].data)
    assert llm.calls == []
    assert not any(e.type is EventType.LLM_CALL for e in bus.history())
    assert metrics.snapshot()["context_budget_rejections"] == 1
    assert metrics.llm_requests == 0


def test_latest_complete_tool_batch_survives_small_history_quota():
    call = AIMessage(
        content="",
        tool_calls=[{"id": "current", "name": "read_file", "args": {"path": "source.py"}}],
    )
    result = ToolMessage(content="diagnostic " * 400, tool_call_id="current")
    kept, _ = ContextBudget(window=4000, output_reserve=256).fit_segments(
        {
            "task": [HumanMessage(content="inspect")],
            "history": [HumanMessage(content="old " * 1000), call, result],
        }
    )
    assert kept["history"][-2:] == [call, result]


def test_oversized_latest_batch_is_rejected_instead_of_silently_dropped():
    call = AIMessage(
        content="",
        tool_calls=[{"id": "current", "name": "read_file", "args": {"path": "source.py"}}],
    )
    result = ToolMessage(content="x" * 20000, tool_call_id="current")
    with pytest.raises(ContextBudgetError):
        ContextBudget(window=4000, output_reserve=256).fit_segments(
            {
                "task": [HumanMessage(content="inspect")],
                "history": [call, result],
            }
        )


def test_structured_repair_never_sends_only_correction_without_task(ctx, settings):
    settings.context_window = 4000
    settings.max_tokens = 256
    llm = ScriptedClient(
        queue=[
            LLMResponse(text="x" * 9000),
            LLMResponse(text='{"steps":[{"description":"inspect"}]}'),
        ]
    )
    bus = EventBus(ctx.run_id)
    node = ModelNode(Deps(settings=settings, llm=llm, registry=registry, ctx=ctx, bus=bus))
    with pytest.raises(ContextBudgetError):
        node._call_structured(
            system="plan",
            user="ORIGINAL TASK " * 350,
            label="plan",
            output_model=PlanOutput,
            schema_name="plan",
        )
    assert len(llm.calls) == 1
    assert any(e.type.value == "context.budget_rejected" for e in bus.history())


def test_context_abort_reports_committed_steps_and_can_resume(settings, workspace):
    task = "write four files"
    window = settings.context_window
    steps = [{"description": f"write f{i}.py"} for i in range(1, 5)]
    queue = [LLMResponse(text=json.dumps({"steps": steps}))]
    for i in range(1, 4):
        queue.append(
            LLMResponse(
                tool_calls=[
                    ToolCall(name="write_file", arguments={"path": f"f{i}.py", "content": "x"})
                ],
                usage=Usage(requests=1, usd=0.01),
            )
        )
        queue.append(
            LLMResponse(
                text=json.dumps(
                    {
                        "summary": "written",
                        "step_satisfied": True,
                        "verdict": "continue",
                        "evidence": [f"E{i}"],
                    }
                )
            )
        )
    bus = EventBus()

    def shrink_after_third_observation(event):
        if (
            event.type is EventType.OBSERVATION
            and sum(e.type is EventType.OBSERVATION for e in bus.history()) == 3
        ):
            settings.context_window = 32

    bus.subscribe(shrink_after_third_observation)
    client = ScriptedClient(queue=queue)
    result = Agent(settings=settings, llm=client).run(task, workspace=workspace.root, bus=bus)
    assert result.status == RunStatus.ABORTED and result.completion_status == "unverified"
    assert result.error.startswith("ContextBudgetError: no variable input capacity")
    assert len(client.calls) == 7 and result.usage.usd == pytest.approx(0.03)
    assert sorted(workspace.snapshot()) == ["f1.py", "f2.py", "f3.py"]
    saved = read_snapshots(settings.trace_dir, result.run_id)[result.run_id]
    assert "branch:to:context_prepare" in saved.values
    assert recovery_blocker(saved, settings, time.time()) is None
    assert result.iterations == saved.values["iterations"] == 3
    assert result.plan == Plan.model_validate(saved.values["plan"])
    assert result.plan.progress() == (3, 4)

    # Only an explicit takeover may continue. Rejection during Observe must
    # report the newer checkpoint, not the snapshot from the start of resume.
    settings.context_window = window

    def fourth(system, messages):
        if "OBSERVER" in system:
            raise ContextBudgetError("observation too large")
        return LLMResponse(
            tool_calls=[ToolCall(name="write_file", arguments={"path": "f4.py", "content": "x"})],
            usage=Usage(requests=1, usd=0.02),
        )

    after = ScriptedClient(responder=fourth)
    resumed = Agent(settings=settings, llm=after).run(
        task,
        workspace=workspace.root,
        run_id=result.run_id,
        resume_checkpoint_id=saved.checkpoint_id,
    )
    assert resumed.status == RunStatus.ABORTED and resumed.error.startswith("ContextBudgetError:")
    assert len(after.calls) == 2 and resumed.usage.usd == pytest.approx(0.05)
    assert resumed.iterations == 4 and resumed.plan.current.attempts == 1


@pytest.mark.parametrize("strategy", ["react", "plan_execute", "auto"])
def test_context_abort_preserves_strategy_progress(settings, workspace, strategy):
    workspace.write("a.py", "x")

    def read(system, messages):
        settings.context_window = 32
        return LLMResponse(tool_calls=[ToolCall(name="read_file", arguments={"path": "a.py"})])

    queue = []
    if strategy == "auto":
        queue.extend(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            name="request_plan",
                            arguments={"reason": "linked tasks", "evidence_ids": []},
                        )
                    ]
                ),
                LLMResponse(text='{"decision":"approved","reason":"linked tasks"}'),
            ]
        )
    if strategy != "react":
        queue.append(LLMResponse(text='{"steps":[{"description":"inspect a.py"}]}'))
    result = Agent(settings=settings, llm=ScriptedClient(queue=queue, responder=read)).run(
        "inspect", strategy=strategy, workspace=workspace.root, delivery_kind="read_only"
    )
    assert result.status == RunStatus.ABORTED and result.error.startswith("ContextBudgetError:")
    assert result.iterations == (2 if strategy == "auto" else 1)
    assert result.strategy_switch_count == int(strategy == "auto")
    if strategy == "react":
        assert result.active_strategy == "react" and result.plan is None
    else:
        assert result.active_strategy == "plan_execute"
        assert result.plan.steps[0].description == "inspect a.py"


@pytest.mark.parametrize(
    "failure",
    ["missing", "unreadable", "wrong_task", "wrong_run", "invalid_plan", "bad_round", "strategy"],
)
def test_bad_progress_snapshot_preserves_context_error(
    settings, workspace, monkeypatch, caplog, failure
):
    original = SqliteSaver.get

    def broken(self, config):
        if failure == "missing":
            return None
        if failure == "unreadable":
            raise sqlite3.OperationalError("sensitive storage detail")
        checkpoint = original(self, config)
        values = checkpoint["channel_values"]
        if failure == "wrong_task":
            values["task"] = "different task"
        elif failure == "wrong_run":
            values["trusted_run"]["run_id"] = "different"
        elif failure == "bad_round":
            values["iterations"] = -1
        elif failure == "strategy":
            values["active_strategy"] = "react"
        else:
            values["plan"] = {"steps": "invalid"}
        return checkpoint

    monkeypatch.setattr(SqliteSaver, "get", broken)

    def reject(system, messages):
        settings.context_window = 32
        return LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={"path": "."})])

    client = ScriptedClient(
        queue=[LLMResponse(text='{"steps":[{"description":"inspect"}]}')], responder=reject
    )
    result = Agent(settings=settings, llm=client).run("inspect", workspace=workspace.root)
    assert result.status == RunStatus.ABORTED and result.error.startswith("ContextBudgetError:")
    assert result.iterations == 0 and result.plan is None
    assert "cannot read committed progress" in caplog.text
    assert "sensitive storage detail" not in caplog.text


def test_provider_rejection_does_not_trigger_local_progress_read(settings, workspace, monkeypatch):
    def reject(system, messages):
        raise ProviderContextOverflow("remote limit")

    def unexpected_read(self, config):
        pytest.fail("unexpected checkpoint read for a provider rejection")

    monkeypatch.setattr(SqliteSaver, "get", unexpected_read)
    client = ScriptedClient(
        queue=[LLMResponse(text='{"steps":[{"description":"inspect"}]}')], responder=reject
    )
    result = Agent(settings=settings, llm=client).run("inspect", workspace=workspace.root)
    assert result.status == RunStatus.ABORTED
    assert result.error == "ProviderContextOverflow: remote limit"
