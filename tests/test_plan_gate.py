"""P1-1 数据契约验收；完成门规则在后续单元接入。"""

from __future__ import annotations

import json
import os
import sys
import time

import pytest
from langgraph.graph import StateGraph
from pydantic import ValidationError

from agent.checks import (
    ProposedCheck,
    ReviewItem,
    ReviewRecord,
    ReviewVerdict,
    TaskContract,
    checks_digest,
)
from agent.errors import ToolError
from agent.graph.nodes.completion import CompletionNodes
from agent.graph.state import AgentState, as_dict, initial_state
from agent.graph.verification import (
    CheckSpec,
    CompletionDecision,
    CompletionGate,
    ProgressSignal,
    RecoveryDecision,
    VerificationKind,
    VerificationResult,
    build_required_checks,
    collect_submission_candidate,
)
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.types import (
    ExecutionResult,
    Plan,
    RunResult,
    RunStatus,
    Step,
    StepStatus,
    ToolCall,
    Usage,
)
from agent.workspace.watcher import WorkspaceWatcher


def check_spec(**changes) -> CheckSpec:
    return CheckSpec.model_validate(
        {
            "check_id": "required_unit_tests",
            "name": "Unit tests",
            "tool": "run_tests",
            "command_template": ["python", "-m", "pytest", "-q"],
            "source": "repo_config",
            **changes,
        }
    )


def evidence(**changes) -> VerificationResult:
    return VerificationResult.model_validate(
        {
            "id": "evidence_1",
            "check_id": "required_unit_tests",
            "kind": "tests",
            "command": ["python", "-m", "pytest", "-q"],
            "exit_code": 0,
            "status": "passed",
            "produced_at": 123.5,
            **changes,
        }
    )


def test_confirmed_check_rejects_other_run_digest(ctx):
    gate = CompletionGate(ctx, [])
    proposed = [ProposedCheck(requirement="Run focused test", command=["pytest", "-q"],
                              coverage="Exercises changed code")]
    with pytest.raises(ToolError, match="digest differs"):
        gate.use_confirmed_checks(proposed, checks_digest("another-run", proposed))


def test_checklist_confirmation_resumes_once_and_preserves_execution_budget(
    ctx, monkeypatch,
):
    state = initial_state(ctx.run_id, "Inspect source")
    state["proposed_checks"] = [ProposedCheck(
        requirement="Inspect source", coverage="Read source",
    )]
    state["deadline_at"] = 120.0
    proposed_digest = checks_digest(ctx.run_id, state["proposed_checks"])
    seen = []

    def resume(payload):
        seen.append(payload)
        return {"approved": True,
                "approval_id": f"{ctx.run_id}:checks-{proposed_digest[:16]}",
                "wait_started_at": 100.0}

    monkeypatch.setattr("agent.graph.nodes.completion.interrupt", resume)
    monkeypatch.setattr("agent.graph.nodes.completion.time.time", lambda: 150.0)
    confirmed = CompletionNodes._confirm_proposal(object(), state)
    assert confirmed["deadline_at"] == 170.0
    assert confirmed["confirmed_checks_digest"] == proposed_digest
    assert len(seen) == 1
    assert not CompletionNodes._confirm_proposal(object(), AgentState(**{
        **state, **confirmed,
    }))
    assert len(seen) == 1

    expired = AgentState(**{**state, "deadline_at": 90.0})
    assert "deadline_at" not in CompletionNodes._confirm_proposal(object(), expired)


def test_confirmed_requirement_without_command_cannot_pass_unreviewed(ctx):
    gate = CompletionGate(ctx, [], contract=TaskContract(delivery_kind="read_only"))
    proposed = [ProposedCheck(
        requirement="Explain the cause", command=None,
        coverage="Needs evidence from the submitted explanation",
    )]
    gate.use_confirmed_checks(proposed, checks_digest(ctx.run_id, proposed))
    state = initial_state(ctx.run_id, "explain the cause")
    state["plan"] = Plan(goal="explain the cause", verification_intent="read_only", steps=[
        Step(description="read source", expected_tool="read_file", status=StepStatus.DONE),
    ])
    state["submission"] = {"summary": "cause", "artifacts": []}
    state["initial_workspace_files"] = {"source.py": "digest"}
    state["workspace_files"] = {"source.py": "digest"}
    state["successful_reads"] = 1
    assert not gate.decide(state).allowed

    digest = checks_digest(ctx.run_id, proposed)
    state["workspace_digest"] = "workspace"
    state["submission"]["snapshot_digest"] = "candidate"
    state["review"] = ReviewRecord(
        checklist_digest=digest,
        workspace_digest="workspace",
        submission_digest="candidate",
        verdict=ReviewVerdict(
            task_covered=True,
            items=[ReviewItem(requirement="Explain the cause", passed=True,
                              evidence="source.py:1 and submitted explanation")],
            reason="source supports answer",
        ),
    )
    assert gate.decide(state).allowed
    assert gate._checklist_outcomes(state)[0].review_status == "passed"
    assert not gate._checklist_outcomes(state)[0].unmet
    state["review"].verdict.task_covered = False
    assert not gate.decide(state).allowed
    assert gate._checklist_outcomes(state)[0].unmet
    state["review"].verdict.task_covered = True
    state["workspace_digest"] = "changed"
    assert not gate.decide(state).allowed


def test_known_checklist_gap_runs_read_only_review_after_submission(ctx):
    ctx.workspace.write("source.py", "VALUE = 42\n")
    ctx.scratch["workspace_watcher"] = WorkspaceWatcher(
        ctx.workspace.root,
        record_path=ctx.settings.trace_dir / "review.workspace.jsonl",
    )
    baseline = dict(ctx.scratch["workspace_watcher"].snapshot.digests)
    state = initial_state(ctx.run_id, "Explain the value in source.py")
    state.update(
        plan=Plan(goal="explain", verification_intent="read_only", steps=[
            Step(description="read source", expected_tool="read_file", status=StepStatus.DONE),
        ]),
        initial_workspace_files=baseline,
        workspace_files=baseline,
        successful_reads=1,
    )
    submitted = registry.invoke(ToolCall(
        name="submit_result", arguments={"summary": "VALUE is 42", "artifacts": []},
    ), ctx)
    assert submitted.ok
    state.update(collect_submission_candidate(ctx, state))
    checks = [ProposedCheck(
        requirement="Explain the value", command=None,
        coverage="Read source.py and compare the answer",
    )]
    reviewed = []

    def review(current, confirmed):
        reviewed.append((current["task"], confirmed))
        return ReviewVerdict(
            task_covered=True,
            items=[ReviewItem(requirement="Explain the value", passed=True,
                              evidence="source.py:1 says VALUE = 42")],
            reason="supported",
        ), Usage()

    gate = CompletionGate(
        ctx, [], reviewer=review, contract=TaskContract(delivery_kind="read_only"),
    )
    gate.use_confirmed_checks(checks, checks_digest(ctx.run_id, checks))
    result = gate.evaluate(state, execute=True)
    assert result["completion"].allowed
    assert result["completion"].status == "unverified"
    assert reviewed == [(state["task"], checks)]
    assert result["checklist_results"][0].review_status == "passed"


def test_failed_required_command_does_not_trigger_reviewer(ctx, monkeypatch):
    ctx.workspace.write("source.py", "VALUE = 42\n")
    ctx.scratch["workspace_watcher"] = WorkspaceWatcher(
        ctx.workspace.root,
        record_path=ctx.settings.trace_dir / "failed-review.workspace.jsonl",
    )
    state = initial_state(ctx.run_id, "Check and explain the value")
    state["plan"] = Plan(goal="check and explain", steps=[
        Step(description="check source", expected_tool="run_python", status=StepStatus.DONE),
    ])
    submitted = registry.invoke(ToolCall(
        name="submit_result", arguments={"summary": "VALUE is 42", "artifacts": []},
    ), ctx)
    assert submitted.ok
    state.update(collect_submission_candidate(ctx, state))
    reviewed = []

    def review(current, checks):
        reviewed.append((current, checks))
        raise AssertionError("review should not run after a command failure")

    gate = CompletionGate(ctx, [check_spec()], reviewer=review)
    checks = [ProposedCheck(
        requirement="Explain the value", command=None,
        coverage="Compare source and answer",
    )]
    gate.use_confirmed_checks(checks, checks_digest(ctx.run_id, checks))
    def fail_check(*args, **kwargs):
        raise ToolError("simulated command start failure")

    monkeypatch.setattr("agent.graph.verification.run_check", fail_check)
    result = gate.evaluate(state, execute=True)
    assert not result["completion"].allowed
    assert reviewed == []
    assert result["checklist_results"][0].review_status == "not_run"
    assert result["checklist_results"][0].unmet


def test_check_execution_approval_binds_exact_request(ctx, monkeypatch):
    gate = CompletionGate(ctx, [])
    proposed = [ProposedCheck(
        requirement="Run program", command=["python", "-c", "print(42)"],
        coverage="Checks printed output",
    )]
    gate.use_confirmed_checks(proposed, checks_digest(ctx.run_id, proposed))
    check = gate.required_checks[0]
    seen = []

    def wrong_response(payload):
        seen.append(payload)
        return {"approved": True, "approval_id": "wrong",
                "expires_at": time.time() + 60}

    monkeypatch.setattr("agent.graph.verification.interrupt", wrong_response)
    with pytest.raises(ToolError, match="mismatched"):
        gate._authorize_confirmed_check(check)
    assert seen[0]["args"]["argv"] == proposed[0].command
    assert seen[0]["kind"] == "check_execution_approval"

    monkeypatch.setattr("agent.graph.verification.interrupt", lambda payload: {
        "approved": True,
        "approval_id": f"{ctx.run_id}:{payload['call_id']}",
        "expires_at": time.time() - 1,
    })
    with pytest.raises(ToolError, match="expired"):
        gate._authorize_confirmed_check(check)


def test_uncertain_confirmed_command_is_not_restarted(ctx, monkeypatch):
    gate = CompletionGate(ctx, [])
    proposed = [ProposedCheck(
        requirement="Run program", command=["python", "-c", "print(42)"],
        coverage="Checks printed output",
    )]
    gate.use_confirmed_checks(proposed, checks_digest(ctx.run_id, proposed))
    check = gate.required_checks[0]
    state = initial_state(ctx.run_id, "run program")
    state["submission"] = {"snapshot_digest": "d", "snapshot_version": 0}
    state["workspace_digest"] = "d"
    count = 0

    def interrupted_run(*args, **kwargs):
        nonlocal count
        count += 1
        raise ToolError("simulated crash after process start")

    monkeypatch.setattr(gate, "_authorize_confirmed_check", lambda check: None)
    monkeypatch.setattr("agent.graph.verification.run_check", interrupted_run)
    with pytest.raises(ToolError, match="simulated crash"):
        gate._run_confirmed_check(check, state, 10)
    with pytest.raises(ToolError, match="uncertain prior outcome"):
        gate._run_confirmed_check(check, state, 10)
    assert count == 1


def test_completed_confirmed_command_is_recovered_without_reexecution(ctx, monkeypatch):
    gate = CompletionGate(ctx, [])
    proposed = [ProposedCheck(
        requirement="Run program", command=["python", "-c", "print(42)"],
        coverage="Checks printed output",
    )]
    gate.use_confirmed_checks(proposed, checks_digest(ctx.run_id, proposed))
    check = gate.required_checks[0]
    state = initial_state(ctx.run_id, "run program")
    state["submission"] = {"snapshot_digest": "d", "snapshot_version": 0}
    state["workspace_digest"] = "d"
    count = 0

    def completed_run(*args, **kwargs):
        nonlocal count
        count += 1
        return evidence(
            check_id=check.check_id, kind="command", command=check.command_template,
            agent_initiated=False, executed_count=1, passed_count=1,
            files_digest="d",
        )

    monkeypatch.setattr(gate, "_authorize_confirmed_check", lambda check: None)
    monkeypatch.setattr("agent.graph.verification.run_check", completed_run)
    first, recovered_first = gate._run_confirmed_check(check, state, 10)
    second, recovered_second = gate._run_confirmed_check(check, state, 10)
    assert first.id == second.id
    assert not recovered_first and recovered_second
    assert count == 1


def test_read_only_gate_requires_start_snapshot_and_completed_read(ctx):
    gate = CompletionGate(ctx, [], contract=TaskContract(delivery_kind="read_only"))
    state = initial_state(ctx.run_id, "read source")
    state["plan"] = Plan(goal="read source", verification_intent="read_only", steps=[
        Step(description="read source", expected_tool="read_file", status=StepStatus.DONE),
    ])
    state["submission"] = {"summary": "source says 42", "artifacts": []}
    state["initial_workspace_files"] = {"source.py": "digest"}
    state["workspace_files"] = {"source.py": "digest"}
    state["successful_reads"] = 1
    decision = gate.decide(state)
    assert decision.allowed and decision.status == "unverified"

    assert not CompletionGate(ctx, []).decide(state).allowed
    state["plan"].verification_intent = "execute"
    assert gate.decide(state).allowed

    state["successful_write_tool"] = True
    assert not gate.decide(state).allowed
    state["successful_write_tool"] = False
    state["workspace_files"] = {"source.py": "changed"}
    assert not gate.decide(state).allowed
    state["workspace_files"] = {"source.py": "digest"}
    del state["plan"]
    assert gate.decide(state).allowed
    state["code_tool_used"] = True
    assert not gate.decide(state).allowed
    state["code_tool_used"] = False
    state["successful_reads"] = 0
    assert not gate.decide(state).allowed
    state["successful_reads"] = 1
    state["initial_workspace_files"] = None
    assert not gate.decide(state).allowed


def test_model_json_roundtrip_preserves_evidence_provenance_and_versions() -> None:
    result = evidence(
        agent_initiated=False,
        workspace_version=7,
        files_digest="a" * 64,
        output_digest="b" * 64,
        collected_count=3,
        executed_count=2,
        passed_count=1,
        failed_count=1,
        skipped_count=1,
        status="failed",
        exit_code=1,
        failed_tests=["tests/test_app.py::test_result"],
        failure_signature="assertion:result",
        covered_files=["src/app.py"],
        coverage_evidence="runtime",
        sandbox="docker",
    )
    payload = json.loads(result.model_dump_json())
    assert payload["kind"] == "tests"
    assert payload["status"] == "failed"
    assert payload["agent_initiated"] is False
    assert payload["files_digest"] == "a" * 64
    assert payload["workspace_version"] == 7
    assert payload["failed_tests"] == ["tests/test_app.py::test_result"]
    assert VerificationResult.model_validate_json(result.model_dump_json()) == result


def test_model_defaults_do_not_promote_actor_claims_to_harness_evidence() -> None:
    spec = check_spec(source="planner", coverage=["**/*.py"])
    result = evidence(check_id=spec.check_id)
    assert spec.source == "planner"
    assert result.agent_initiated is True
    assert result.executed_count == result.passed_count == 0
    assert result.coverage_evidence == "none"
    assert result.covered_files == []
    assert result.files_digest == result.output_digest == ""


def test_model_exit_zero_requires_explicit_parsed_status_and_timestamp() -> None:
    payload = evidence().model_dump()
    for name in ("status", "produced_at"):
        incomplete = {key: value for key, value in payload.items() if key != name}
        with pytest.raises(ValidationError):
            VerificationResult.model_validate(incomplete)


@pytest.mark.parametrize(
    "field",
    [
        "collected_count",
        "executed_count",
        "passed_count",
        "failed_count",
        "skipped_count",
        "workspace_version",
        "duration_ms",
    ],
)
def test_model_rejects_negative_counts_or_revision(field: str) -> None:
    with pytest.raises(ValidationError):
        evidence(**{field: -1})


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "success"},
        {"kind": "model_claim"},
        {"coverage_evidence": "proven"},
        {"id": ""},
        {"check_id": ""},
        {"command": []},
        {"produced_at": float("nan")},
        {"produced_at": float("inf")},
    ],
)
def test_model_rejects_invalid_evidence_discriminators(changes: dict) -> None:
    with pytest.raises(ValidationError):
        evidence(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"source": "actor"},
        {"source": "model"},
        {"check_id": ""},
        {"command_template": []},
    ],
)
def test_model_check_spec_rejects_missing_identity_or_unknown_source(changes: dict) -> None:
    with pytest.raises(ValidationError):
        check_spec(**changes)


def test_model_mutable_collections_are_not_shared() -> None:
    first, second = check_spec(), check_spec()
    first.command_template.append("tests/test_extra.py")
    first.protected_inputs.append("tests/test_app.py")
    first.coverage.append("src/*.py")
    assert second.command_template == ["python", "-m", "pytest", "-q"]
    assert second.protected_inputs == second.coverage == []
    a, b = evidence(), evidence()
    a.failed_tests.append("test_failure")
    a.covered_files.append("src/app.py")
    assert b.failed_tests == b.covered_files == []
    c = CompletionDecision(allowed=False, status="unverified", reasons=[], evidence_ids=[])
    d = CompletionDecision(allowed=False, status="unverified", reasons=[], evidence_ids=[])
    c.invalid_checks.append("required_unit_tests")
    assert d.invalid_checks == []


def test_model_execution_result_preserves_timeout_without_fabricating_exit_code() -> None:
    result = ExecutionResult(
        exit_code=None,
        stdout="partial stdout\n",
        stderr="timeout\n",
        timed_out=True,
        duration_ms=1200,
        backend="docker",
    )
    payload = json.loads(result.model_dump_json())
    assert payload["exit_code"] is None
    assert payload["stdout"] == "partial stdout\n"
    assert payload["timed_out"] is True
    assert payload["backend"] == "docker"
    assert ExecutionResult.model_validate_json(result.model_dump_json()) == result
    blocked = ExecutionResult(exit_code=None, stdout="", stderr="", blocked_reason="denied")
    assert blocked.blocked_reason == "denied"
    with pytest.raises(ValidationError):
        ExecutionResult(exit_code=0, stdout="", stderr="", duration_ms=-1)


def test_model_completion_decision_three_levels_roundtrip_without_coverage_gate() -> None:
    for status in ("verified", "executed_only", "unverified"):
        result = CompletionDecision(
            allowed=status == "verified",
            status=status,
            reasons=["recorded decision"],
            evidence_ids=["evidence_1"],
            invalid_checks=["invalid_check"],
        )
        assert CompletionDecision.model_validate_json(result.model_dump_json()) == result
        assert "coverage" not in result.model_dump()
    with pytest.raises(ValidationError):
        CompletionDecision(allowed=True, status="succeeded", reasons=[], evidence_ids=[])


def test_model_initial_state_has_independent_empty_evidence_and_progress() -> None:
    first, second = initial_state("first", "task"), initial_state("second", "task")
    assert first["workspace_version"] == first["evidence_version"] == 0
    assert first["workspace_digest"] == ""
    assert first["submission"] is first["deadline_at"] is first["recovery_decision"] is None
    assert not first["finished"]
    assert first["status"] is RunStatus.QUEUED
    assert "verification_evidence" not in first
    assert first["completion"] is None
    assert first["evidence"] == []
    first["evidence"].append(evidence())
    first["required_checks"].append(check_spec())
    first["replan_reasons"].append("R1")
    first["recovery_judgements"].append("R1")
    first["consecutive_failures"]["call"] = 1
    first["digest_history"].append("digest")
    first["progress"].completed_step = True
    for key in (
        "evidence",
        "required_checks",
        "replan_reasons",
        "recovery_judgements",
        "digest_history",
    ):
        assert second[key] == []
    assert second["consecutive_failures"] == {}
    assert not second["progress"].completed_step
    with pytest.raises(ValidationError):
        ProgressSignal(newly_passing_tests=-1)


def test_model_state_export_is_json_serializable_and_preserves_new_contract() -> None:
    state = initial_state("run", "task")
    state.update(
        evidence=[evidence(workspace_version=3)],
        workspace_version=3,
        evidence_version=3,
        required_checks=[check_spec()],
        recovery_decision=RecoveryDecision.ADJUST,
        progress=ProgressSignal(read_only_progress=True),
        deadline_at=456.5,
        submission={"summary": "candidate", "digest": "a" * 64},
    )
    payload = json.loads(json.dumps(as_dict(state)))
    assert payload["evidence"][0]["kind"] == "tests"
    assert payload["evidence"][0]["workspace_version"] == payload["workspace_version"] == 3
    assert payload["required_checks"][0]["source"] == "repo_config"
    assert payload["recovery_decision"] == "adjust"
    assert payload["progress"]["read_only_progress"] is True
    assert payload["deadline_at"] == 456.5
    assert payload["submission"]["digest"] == "a" * 64
    assert payload["status"] == "queued"


def test_model_langgraph_retains_new_state_channels() -> None:
    spec, result = check_spec(), evidence(workspace_version=2)

    def record(_state: AgentState) -> AgentState:
        return AgentState(
            evidence=[result],
            required_checks=[spec],
            workspace_version=2,
            evidence_version=2,
            progress=ProgressSignal(completed_step=True),
        )

    graph = StateGraph(AgentState)
    graph.add_node("record", record)
    graph.set_entry_point("record")
    graph.set_finish_point("record")
    state = graph.compile().invoke(initial_state("run", "task"))
    assert state["workspace_version"] == state["evidence_version"] == 2
    assert state["evidence"][0] == result
    assert state["evidence"][0].kind is VerificationKind.TESTS
    assert state["required_checks"][0] == spec
    assert state["progress"].completed_step
    assert not state["finished"]  # 只登记数据不构成完成判定。


def test_model_existing_run_status_contract_is_unchanged() -> None:
    result = RunResult(run_id="run", task="task", status=RunStatus.SUCCEEDED)
    assert json.loads(result.model_dump_json())["status"] == "succeeded"
    assert result.completion_status == "unverified"
    assert RunStatus.SUCCEEDED.terminal


def fake_gate_state(ctx: ToolContext) -> tuple[CompletionGate, AgentState]:
    """fake 证据只用于逐条门控单测；端到端用例执行真实检查。"""
    ctx.workspace.write("answer.py", "VALUE = 42\n")
    ctx.scratch["workspace_watcher"] = WorkspaceWatcher(
        ctx.workspace.root,
        record_path=ctx.settings.trace_dir / "gate.workspace.jsonl",
    )
    check = check_spec()
    state = initial_state("gate", "deliver a value")
    state.update(
        plan=Plan(goal="deliver", steps=[Step(description="implement", status=StepStatus.DONE)]),
        required_checks=[check],
        artifacts=["answer.py"],
    )
    submitted = registry.invoke(
        ToolCall(
            name="submit_result",
            arguments={"summary": "answer ready", "artifacts": ["answer.py"]},
        ),
        ctx,
    )
    assert submitted.ok
    state.update(collect_submission_candidate(ctx, state))
    state["evidence"] = [
        evidence(
            agent_initiated=False,
            executed_count=1,
            passed_count=1,
            files_digest=state["submission"]["snapshot_digest"],
        )
    ]
    return CompletionGate(ctx, [check]), state


def test_fake_gate_requires_actual_evidence_despite_model_finish(ctx: ToolContext) -> None:
    gate, state = fake_gate_state(ctx)
    state.update(evidence=[], finished=True)
    decision = gate.decide(state)
    assert not decision.allowed
    assert decision.status == "unverified"
    assert decision.missing_checks == ["required_unit_tests"]


def test_fake_gate_accepts_complete_trusted_check_without_coverage(ctx: ToolContext) -> None:
    gate, state = fake_gate_state(ctx)
    decision = gate.decide(state)
    assert decision.allowed
    assert decision.status == "verified"
    assert decision.evidence_ids == ["evidence_1"]
    assert state["evidence"][0].coverage_evidence == "none"


@pytest.mark.parametrize(
    "changes",
    [
        {"agent_initiated": True},
        {"command": ["echo", "100 tests passed"]},
        {"command": ["python", "-m", "pytest", "||", "true"]},
        {"status": "invalid", "exit_code": 5},
        {"status": "passed", "exit_code": 0, "executed_count": 0},
        {"status": "passed", "exit_code": 1},
    ],
)
def test_fake_agent_commands_or_invalid_execution_cannot_satisfy_check(
    ctx: ToolContext,
    changes: dict,
) -> None:
    gate, state = fake_gate_state(ctx)
    state["evidence"][-1] = state["evidence"][-1].model_copy(update=changes)
    assert not gate.decide(state).allowed


@pytest.mark.parametrize(
    ("workspace_revision", "evidence_version", "result_version"), [(1, 0, 0), (1, 1, 0), (0, 1, 0)]
)
def test_fake_gate_requires_matching_versions(
    ctx: ToolContext,
    workspace_revision: int,
    evidence_version: int,
    result_version: int,
) -> None:
    gate, state = fake_gate_state(ctx)
    state.update(workspace_version=workspace_revision, evidence_version=evidence_version)
    state["evidence"][0].workspace_version = result_version
    assert not gate.decide(state).allowed


def test_fake_latest_failed_check_blocks_prior_success(ctx: ToolContext) -> None:
    gate, state = fake_gate_state(ctx)
    state["evidence"].append(
        evidence(id="failed", agent_initiated=False, executed_count=1, status="failed", exit_code=1)
    )
    assert not gate.decide(state).allowed
    state["evidence"].append(
        evidence(
            id="recovered",
            agent_initiated=False,
            executed_count=1,
            files_digest=state["submission"]["snapshot_digest"],
        )
    )
    assert gate.decide(state).evidence_ids == ["recovered"]


def test_fake_partial_trusted_checks_are_executed_only_and_failed(ctx: ToolContext) -> None:
    gate, state = fake_gate_state(ctx)
    checks = [*gate.required_checks, check_spec(check_id="another_check", source="task_meta")]
    updated = CompletionGate(ctx, checks).evaluate(state, final=True)
    assert updated["completion"].status == "executed_only"
    assert updated["status"] is RunStatus.FAILED
    assert updated["error"].startswith("executed_only:")
    assert not updated["finished"]


def test_fake_all_invalid_checks_are_unverified_with_explicit_error_details(
    ctx: ToolContext,
) -> None:
    gate, state = fake_gate_state(ctx)
    state["evidence"][0].status = "invalid"
    state["evidence"][0].exit_code = 5
    state["evidence"][0].executed_count = 0
    updated = gate.evaluate(state, final=True)
    assert updated["completion"].status == "unverified"
    assert updated["status"] is RunStatus.FAILED
    assert updated["error"].startswith("unverified:")
    assert 'missing_checks=["required_unit_tests"]' in updated["error"]
    assert 'invalid_checks=["required_unit_tests"]' in updated["error"]


def test_fake_gate_requires_evidence_and_successful_batch_independent_of_plan(ctx: ToolContext):
    gate, state = fake_gate_state(ctx)
    state["plan"].steps[0].status = StepStatus.ACTIVE
    assert gate.decide(state).allowed
    del state["plan"]
    assert gate.decide(state).allowed
    assert not gate.decide({**state, "evidence": []}).allowed
    state["last_results"] = [registry.invoke(ToolCall(name="missing_tool"), ctx)]
    assert not gate.decide(state).allowed


def test_fake_gate_requires_real_submit_even_when_plan_omits_it(ctx: ToolContext) -> None:
    gate, state = fake_gate_state(ctx)
    state["submission"] = None
    assert not gate.decide(state).allowed
    assert any(reason.startswith("G6:") for reason in gate.decide(state).reasons)
    result = registry.invoke(
        ToolCall(
            name="submit_result",
            arguments={
                "summary": "checked answer",
                "artifacts": ["answer.py"],
            },
        ),
        ctx,
    )
    assert result.ok
    state["last_results"] = [result]
    state.update(collect_submission_candidate(ctx, state))
    assert gate.decide(state).allowed


@pytest.mark.parametrize("artifact", ["tmp/answer.py", "missing.py", "../outside.py"])
def test_fake_gate_rejects_excluded_missing_or_outside_artifacts(
    ctx: ToolContext,
    artifact: str,
) -> None:
    gate, state = fake_gate_state(ctx)
    ctx.workspace.write("tmp/answer.py", "VALUE = 42\n")
    state["artifacts"] = [artifact]
    assert not gate.decide(state).allowed
    assert any(reason.startswith("G8") for reason in gate.decide(state).reasons)


def test_plan_permissive_check_cannot_replace_repository_checks(ctx: ToolContext) -> None:
    ctx.workspace.write("tests/test_value.py", "def test_value(): assert False\n")
    checks = build_required_checks(ctx.workspace.root, include_repo_pytest=True)
    gate = CompletionGate(ctx, checks)
    state = initial_state("gate", "task")
    permissive = check_spec(source="planner", command_template=["echo", "ok"])
    state.update(
        required_checks=[permissive],
        plan=Plan(
            goal="task",
            steps=[
                Step(description="echo ok", status=StepStatus.DONE),
            ],
        ),
        evidence=[evidence(agent_initiated=False, executed_count=1, command=["echo", "ok"])],
    )
    assert gate.required_checks[0].source == "repo_config"
    assert gate.required_checks[0].command_template[1:3] == ["-m", "pytest"]
    assert not gate.decide(state).allowed
    checks[0].command_template[:] = ["echo", "ok"]
    assert gate.required_checks[0].command_template[1:3] == ["-m", "pytest"]


def test_no_repo_or_task_checks_cannot_become_verified(ctx: ToolContext) -> None:
    checks = build_required_checks(ctx.workspace.root, [check_spec(source="planner")])
    assert checks == []
    _, state = fake_gate_state(ctx)
    state["required_checks"] = [check_spec(source="planner")]
    assert CompletionGate(ctx, checks).decide(state).status == "unverified"


def test_build_checks_reads_pytest_config_and_preserves_required_set(ctx: ToolContext) -> None:
    ctx.workspace.write("pyproject.toml", "[tool.pytest.ini_options]\ntestpaths = ['checks']\n")
    assert build_required_checks(ctx.workspace.root) == []
    discovered = build_required_checks(ctx.workspace.root, include_repo_pytest=True)
    assert discovered[0].source == "repo_config"
    with pytest.raises(ToolError, match="cannot replace"):
        build_required_checks(
            ctx.workspace.root, [check_spec(source="task_meta", required=False)],
            include_repo_pytest=True,
        )


def test_build_task_checks_copies_input_and_ignores_planner(ctx: ToolContext) -> None:
    task = check_spec(check_id="task_check", source="task_meta")
    checks = build_required_checks(ctx.workspace.root, [task, check_spec(source="planner")])
    assert len(checks) == 1
    assert checks[0].source == "task_meta"
    task.command_template[:] = ["echo", "changed"]
    assert checks[0].command_template != task.command_template


def test_real_full_scan_invalidates_restored_mtime_before_gate(ctx: ToolContext) -> None:
    gate, state = fake_gate_state(ctx)
    path = ctx.workspace.root / "answer.py"
    before = path.stat()
    path.write_bytes(path.read_bytes().replace(b"42", b"43"))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert ctx.scratch["workspace_watcher"].scan().workspace_version == 0
    updated = gate.evaluate(state, final=True)
    assert updated["workspace_version"] == 1
    assert not updated["finished"]
    assert updated["status"] is RunStatus.FAILED


def test_real_harness_execution_can_become_verified(ctx: ToolContext) -> None:
    _, state = fake_gate_state(ctx)
    task = check_spec(
        source="task_meta",
        command_template=[sys.executable, "-c", "from answer import VALUE; assert VALUE == 42"],
    )
    gate = CompletionGate(ctx, [task])
    state["evidence"] = []
    updated = gate.evaluate(state, execute=True)
    assert updated["finished"]
    assert updated["status"] is RunStatus.SUCCEEDED
    assert updated["completion"].status == "verified"
    assert updated["evidence"][0].agent_initiated is False


def test_real_harness_mutation_invalidates_its_own_evidence(ctx: ToolContext) -> None:
    _, state = fake_gate_state(ctx)
    task = check_spec(
        source="task_meta",
        command_template=[
            sys.executable,
            "-c",
            "from pathlib import Path; Path('answer.py').write_text('VALUE = 43')",
        ],
    )
    state["evidence"] = []
    updated = CompletionGate(ctx, [task]).evaluate(state, execute=True, final=True)
    assert not updated["finished"]
    assert updated["completion"].status != "verified"
    assert updated["workspace_version"] > updated["evidence"][0].workspace_version


@pytest.mark.parametrize("expected_status", ["unverified", "verified", "executed_only"])
def test_scripted_finish_needs_real_trusted_check_input(
    settings,
    tmp_path,
    expected_status: str,
) -> None:
    # fake LLM 提交相同计划与 finish；是否成功由真实 harness 决定。
    queue = [
        LLMResponse(text=json.dumps({"steps": [{"description": "write module"}]})),
        LLMResponse(
            tool_calls=[
                ToolCall(
                    name="write_file",
                    arguments={
                        "path": "answer.py",
                        "content": "VALUE = 42\n",
                    },
                ),
                ToolCall(
                    name="submit_result",
                    arguments={"summary": "verified answer", "artifacts": ["answer.py"]},
                ),
            ]
        ),
        LLMResponse(
            text=json.dumps({"summary": "done", "step_satisfied": True, "verdict": "finish"})
        ),
        LLMResponse(text="done"),
    ]
    task_checks = [
        check_spec(
            source="task_meta",
            command_template=[sys.executable, "-c", "from answer import VALUE; assert VALUE == 42"],
        )
    ]
    if expected_status == "executed_only":
        task_checks.append(
            check_spec(
                check_id="another_required_check",
                source="task_meta",
                command_template=[
                    sys.executable,
                    "-c",
                    "from answer import VALUE; assert VALUE == 43",
                ],
            )
        )
        # 第二条可信检查失败后，程序在两轮无工具调用时结束，模型不决定成功。
        queue.append(LLMResponse(text="still done"))
    result = Agent(
        settings=settings, llm=ScriptedClient(queue=queue), _evaluation_gate_override=True
    ).run(
        "deliver answer",
        workspace=tmp_path / "integration",
        task_checks=task_checks if expected_status != "unverified" else None,
    )
    assert result.completion_status == expected_status
    if expected_status == "verified":
        assert result.status is RunStatus.SUCCEEDED
        assert result.completion_status == "verified"
    else:
        assert result.status is RunStatus.FAILED
        assert result.error.startswith(expected_status + ":")
        assert "missing_checks=" in result.error
        assert "invalid_checks=" in result.error
        if expected_status == "executed_only":
            assert "another_required_check" in result.error


def test_model_give_up_advice_does_not_terminate_program(settings, tmp_path) -> None:
    # fake LLM 提议 give_up 后仍可继续；真实检查通过才由 gate 结束。
    queue = [
        LLMResponse(text=json.dumps({"steps": [{"description": "write module"}]})),
        LLMResponse(tool_calls=[ToolCall(name="list_dir", arguments={"path": "."})]),
        LLMResponse(
            text=json.dumps({"summary": "stop", "step_satisfied": False, "verdict": "give_up"})
        ),
        LLMResponse(
            tool_calls=[
                ToolCall(
                    name="write_file",
                    arguments={
                        "path": "answer.py",
                        "content": "VALUE = 42\n",
                    },
                ),
                ToolCall(
                    name="submit_result",
                    arguments={"summary": "verified answer", "artifacts": ["answer.py"]},
                ),
            ]
        ),
        LLMResponse(
            text=json.dumps({"summary": "done", "step_satisfied": True, "verdict": "finish"})
        ),
        LLMResponse(text="done"),
    ]
    result = Agent(
        settings=settings, llm=ScriptedClient(queue=queue), _evaluation_gate_override=True
    ).run(
        "deliver answer",
        workspace=tmp_path / "give-up",
        task_checks=[
            check_spec(
                source="task_meta",
                command_template=[
                    sys.executable,
                    "-c",
                    "from answer import VALUE; assert VALUE == 42",
                ],
            )
        ],
    )
    assert result.iterations == 2
    assert result.status is RunStatus.SUCCEEDED
    assert result.completion_status == "verified"
