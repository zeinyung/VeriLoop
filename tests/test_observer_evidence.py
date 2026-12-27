"""Q4 项目默认的逐批观察与历史兼容。"""

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agent.graph.nodes import Deps, Nodes
from agent.graph.state import initial_state
from agent.graph.strategy import strategy_contract, validate_strategy
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.observability.events import EventBus, EventType
from agent.tools import registry
from agent.types import Plan, RunStatus, Step, StepStatus, ToolCall, ToolResult, Verdict
from agent.workspace.watcher import WorkspaceWatcher


def _state():
    trusted = {
        "version": 3,
        "requested_strategy": "legacy",
        "observer_version": 2,
        **strategy_contract("legacy", None),
    }
    state = initial_state("run_test", "inspect", trusted_run=trusted)
    state["plan"] = Plan(goal="inspect", steps=[Step(description="check source and tests")])
    state.update(workspace_version=1, workspace_digest="ws1", workspace_files={"a.py": "a1"})
    return state


def _record(state, key, tool="read_file", *, body="value = 41", ok=True, **meta):
    data = {"workspace_version": 1, "workspace_digest": "ws1", "workspace_before": "ws1"}
    if tool == "read_file":
        data.update(source_path="a.py", source_file_digest="a1")
    result = ToolResult(
        call_id=key,
        tool=tool,
        ok=ok,
        content=body,
        metadata={**data, **meta},
        error=None if ok else "missing file",
    )
    state["messages"].extend(
        [
            AIMessage(content="", tool_calls=[{"id": key, "name": tool, "args": {}}]),
            ToolMessage(
                content=body,
                name=tool,
                tool_call_id=key,
                artifact=result.model_dump(),
                status="success" if ok else "error",
            ),
        ]
    )
    state["last_results"] = [result]
    return result


def _reply(refs):
    return LLMResponse(
        text=json.dumps(
            dict(
                summary="optimistic",
                verdict="finish",
                step_satisfied=True,
                evidence=refs,
            )
        )
    )


def _observe(ctx, state, refs, during=None):
    def respond(system, messages):
        if during:
            during()
        return _reply(refs)

    client = ScriptedClient(responder=respond)
    deps = Deps(ctx.settings, client, registry, ctx, EventBus())
    out = Nodes(deps).observe(state)
    assert len(client.calls) == 1
    return out, client.calls[0]["messages"][0].content


@pytest.mark.parametrize("legacy", [False, True])
def test_adjacent_test_target_is_not_verified_by_tool_name(ctx, legacy):
    state = _state()
    if legacy:
        del state["trusted_run"]["observer_version"]
    state["plan"].steps = [
        Step(description=f"run test_{name}.py", expected_tool="run_tests") for name in "ab"
    ]
    _record(state, "test", "run_tests", body="test_a.py passed", self_test=True)
    out, prompt = _observe(ctx, state, ["E1"] if not legacy else [])
    assert "test_b.py" not in prompt
    assert [step.status for step in out["plan"].steps] == [
        StepStatus.DONE,
        StepStatus.DONE if legacy else StepStatus.PENDING,
    ]


@pytest.mark.parametrize("refs", [[], ["E1"], ["E1", "E2"], ["E99"], ["exit code 0"]])
def test_changed_file_hidden_and_invalid_references_cannot_finish(ctx, refs):
    state = _state()
    _record(state, "src")
    state.update(workspace_files={"a.py": "a2", "test.py": "t"}, workspace_version=2)
    _record(state, "test", body="test body", source_path="test.py", source_file_digest="t")
    out, prompt = _observe(ctx, state, refs)
    assert "value = 41" not in prompt
    assert "E1" in prompt and "a.py" in prompt and "E2" in prompt and "test body" in prompt
    assert out["plan"].current is not None
    assert not out["progress"].completed_step
    assert out["last_observation"].verdict == Verdict.CONTINUE
    assert out["review_feedback"] and out["last_observation"].concerns


def test_unchanged_file_is_reusable_after_unrelated_write(ctx):
    state = _state()
    _record(state, "src")
    state.update(workspace_files={"a.py": "a1", "b.py": "b2"}, workspace_version=2)
    _record(state, "new", "write_file", body="saved", source_path="b.py", source_file_digest="b2")
    out, prompt = _observe(ctx, state, ["E1", "E2"])
    assert "value = 41" in prompt and "E1" in prompt and "E2" in prompt
    assert out["plan"].complete


def test_offline_observer_cites_current_result_not_prior_history(ctx):
    state = _state()
    _record(state, "first")
    _record(state, "second")
    deps = Deps(ctx.settings, ScriptedClient.demo(), registry, ctx, EventBus())
    out = Nodes(deps).observe(state)
    assert out["last_observation"].evidence == ["E2"]
    assert out["plan"].complete


@pytest.mark.parametrize("reason", ["failed", "ambiguous", "unknown", "tests", "partial", "old"])
def test_uncitable_records_do_not_advance(ctx, reason):
    state = _state()
    if reason == "tests":
        _record(state, "src", "run_tests", self_test=True)
        state.update(workspace_version=2, workspace_digest="ws2")
    else:
        _record(state, "src", ok=reason != "failed")
    if reason == "ambiguous":
        _record(state, "src")
    if reason == "unknown":
        state["messages"][1].artifact["metadata"] = {}
    if reason == "old":
        for n in range(8):
            _record(state, f"other{n}")
    current = _record(state, "final")
    if reason == "partial":
        _record(state, "bad", ok=False)
        state["last_results"].insert(0, current)
    out, _ = _observe(ctx, state, ["E1"])
    assert not out["plan"].complete
    assert not out["last_observation"].step_satisfied


def test_recheck_on_model_return_and_before_prompt(ctx, tmp_path):
    state = _state()
    ctx.workspace.write("a.py", "value = 41")
    watcher = WorkspaceWatcher(ctx.workspace.root, record_path=tmp_path / "scans.jsonl")
    ctx.scratch["workspace_watcher"] = watcher
    _record(state, "src", source_file_digest=watcher.snapshot.digests["a.py"])
    out, prompt = _observe(ctx, state, ["E1"], lambda: ctx.workspace.write("a.py", "value = 99"))
    assert "value = 41" in prompt and not out["plan"].complete
    out, prompt = _observe(ctx, state, ["E1"])
    assert "value = 41" not in prompt and not out["plan"].complete


@pytest.mark.parametrize("submission_step", [True, False])
def test_submission_only_marks_a_submission_step(ctx, submission_step):
    state = _state()
    if submission_step:
        state["plan"].steps[0].expected_tool = "submit_result"
    _record(state, "submit", "submit_result", body="candidate")
    out, _ = _observe(ctx, state, [])
    assert out["plan"].complete == submission_step


@pytest.mark.parametrize("frozen, changed", [(True, True), (False, True), (False, False)])
def test_resume_before_observer_keeps_original_policy(
    settings, workspace, monkeypatch, frozen, changed
):
    from agent.graph.nodes.observe import ObserveNode

    workspace.write("a.py", "value = 41")
    before = ScriptedClient(
        queue=[
            LLMResponse(text='{"steps":[{"description":"inspect a.py"}]}'),
            LLMResponse(tool_calls=[ToolCall(name="read_file", arguments={"path": "a.py"})]),
        ]
    )

    def crash(self, state):
        raise RuntimeError("interrupted before observation")

    with monkeypatch.context() as patch:
        patch.setattr(ObserveNode, "__call__", crash)
        paused = Agent(
            settings=settings, llm=before, _evaluation_variant="legacy_v1" if frozen else None
        ).run("inspect", workspace=workspace.root, delivery_kind="read_only")
    assert "interrupted before observation" in paused.error
    if changed:
        workspace.write("a.py", "value = 99")
    after = ScriptedClient(
        queue=[
            _reply([] if frozen else ["E1"]),
            LLMResponse(tool_calls=[ToolCall(name="submit_result", arguments={"summary": "done"})]),
            _reply([]),
            LLMResponse(text="done"),
        ]
    )
    bus = EventBus()
    Agent(settings=settings, llm=after).run(
        "inspect", workspace=workspace.root, run_id=paused.run_id, resume={}, bus=bus
    )
    first = after.calls[0]
    assert first["schema_name"] == "observation"
    assert ("value = 41" in first["messages"][0].content) == (frozen or not changed)
    observation = next(e for e in bus.history() if e.type is EventType.OBSERVATION)
    assert observation.data["step_satisfied"] == (frozen or not changed)
    if changed and not frozen:
        assert "stale step evidence" in str(after.calls[1]["messages"])


@pytest.mark.parametrize("version", [True, 3, "2"])
def test_invalid_observer_version_rejected(version):
    state = _state()
    state["trusted_run"]["observer_version"] = version
    with pytest.raises(ValueError, match="observer"):
        validate_strategy(state["trusted_run"], state)


@pytest.mark.parametrize("frozen", [False, True])
def test_observer_policy_and_early_submission(settings, workspace, frozen):
    workspace.write("a.py", "value = 41")
    client = ScriptedClient(
        queue=[
            LLMResponse(
                text=json.dumps(
                    {
                        "steps": [
                            {"description": "read a.py"},
                            {"description": "inspect output"},
                            {"description": "submit_result", "expected_tool": "submit_result"},
                        ]
                    }
                )
            ),
            LLMResponse(tool_calls=[ToolCall(name="read_file", arguments={"path": "a.py"})]),
            _reply(["E1"] if not frozen else []),
            LLMResponse(tool_calls=[ToolCall(name="submit_result", arguments={"summary": "41"})]),
            _reply([]),
            LLMResponse(text="41"),
        ]
    )
    result = Agent(
        settings=settings, llm=client, _evaluation_variant="legacy_v1" if frozen else None
    ).run("inspect", workspace=workspace.root, delivery_kind="read_only")
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.iterations == 2
    assert ("E1" in client.calls[2]["messages"][0].content) == (not frozen)
    assert result.plan.steps[0].status == StepStatus.DONE
    # Act starts the second step before submitting early.
    assert result.plan.steps[1].status == StepStatus.ACTIVE
    assert result.plan.steps[2].status == StepStatus.PENDING
