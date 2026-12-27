"""Offline submission guidance, approval and snapshot regressions for EVAL-003."""

import pytest

from agent.context.act import can_suggest_submission
from agent.graph.state import initial_state
from agent.graph.verification_progress import (
    has_effective_progress,
    progress_from_gate,
    progress_from_tools,
)
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.types import RunStatus, ToolCall, ToolResult
from evals.runner import run_trial


def result(**overrides):
    return ToolResult(
        call_id="test",
        tool="run_tests",
        ok=True,
        content="1 passed",
        metadata={
            "self_test": True,
            "execution_attempted": True,
            "workspace_before": "a",
            "workspace_digest": "a",
            "workspace_version": 1,
            **overrides,
        },
    )


def consume(state, batch, digest="a", version=1):
    state["iterations"] += 1
    state.update(progress_from_tools(state, batch))
    state.update(
        progress_from_gate(
            state, results=batch, workspace_digest=digest, workspace_version=version, evidence=[]
        )
    )
    state.update(workspace_version=version, workspace_digest=digest)
    return has_effective_progress(state["progress"])


def test_credit_once_per_version_and_revoke_advice_on_failure():
    state = initial_state("test", "repair")
    assert consume(state, [result()])
    assert can_suggest_submission(state)
    assert not consume(state, [result()])
    assert not consume(state, [result().model_copy(update={"ok": False})])
    assert not can_suggest_submission(state)
    assert not consume(state, [result()])
    assert can_suggest_submission(state)
    state["rejected_submission_version"] = 1
    assert not can_suggest_submission(state)
    assert not consume(state, [], "b", 2)
    assert not can_suggest_submission(state)
    changed = result(workspace_version=2, workspace_before="b", workspace_digest="b")
    assert consume(state, [changed], "b", 2)
    assert can_suggest_submission(state)
    assert not state["evidence"] and not state["submission"] and not state["finished"]


@pytest.mark.parametrize(
    "batch",
    [
        [result(execution_attempted=False)],
        [result(workspace_before="another")],
        [result(workspace_version=0)],
        [result(workspace_digest="old")],
        [result(self_test=False)],
        [result().model_copy(update={"tool": "run_command"})],
        [result(), result().model_copy(update={"ok": False})],
    ],
)
def test_no_credit_for_unexecuted_stale_or_mixed_results(batch):
    state = initial_state("test", "repair")
    assert not consume(state, batch)
    assert not can_suggest_submission(state)


def action(name, **args):
    return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])


@pytest.mark.parametrize("strategy", ["legacy", "react", "plan_execute", "auto"])
@pytest.mark.parametrize("proposal", [False, True])
def test_fixed_checks_preserve_real_gate_and_interrupt(settings, workspace, strategy, proposal):
    workspace.write("test_public.py", "def test_ok(): assert 2 + 2 == 4\n")
    queue = []
    if strategy in {"legacy", "plan_execute"}:
        queue.append(LLMResponse(text='{"steps":[{"description":"Check and report"}]}'))
    observation = LLMResponse(
        text='{"summary":"observed","step_satisfied":false,"verdict":"continue"}'
    )
    queue.append(action("run_tests"))
    if strategy == "legacy":
        queue.append(observation)
    if proposal:
        queue.append(
            action(
                "propose_goal_checks",
                checks=[{"requirement": "additional check", "coverage": "extra validation"}],
            )
        )
    else:
        queue.append(action("submit_result", summary="pytest passed"))
    if strategy == "legacy":
        queue.append(observation)
    queue.append(LLMResponse(text="done"))
    client = ScriptedClient(queue=queue)
    _, _, facts, run = run_trial(
        {"prompt": "Check the project"}, workspace, settings, strategy, client
    )
    actors = [c for c in client.calls if c["tools"]]
    assert len(actors) == 2, run.error
    assert all("fixed acceptance checks" in c["system"] for c in actors)
    assert all("propose_goal_checks" not in c["system"] for c in actors)
    assert "test_public.py" in str(actors[0]["messages"])
    assert "Exploratory pytest passed" in str(actors[1]["messages"])
    assert facts.progress[0]["first_self_test_pass"]
    assert not facts.recoveries
    if proposal:
        assert run.status == RunStatus.ACTING
        assert run.summary == "Awaiting acceptance checklist confirmation"
        assert not facts.evidence
    else:
        assert run.status == RunStatus.SUCCEEDED, run.error
        assert run.completion_status == "verified"
        assert any(item["status"] == "passed" for item in facts.evidence)
