"""P1-1 数据契约验收；完成门规则在后续单元接入。"""

from __future__ import annotations

import json

import pytest
from langgraph.graph import StateGraph
from pydantic import ValidationError

from agent.graph.state import AgentState, as_dict, initial_state
from agent.graph.verification import (
    CheckSpec,
    CompletionDecision,
    ProgressSignal,
    RecoveryDecision,
    VerificationKind,
    VerificationResult,
)
from agent.types import ExecutionResult, RunResult, RunStatus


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
    first["verification_evidence"].append("legacy observer text")
    assert first["evidence"] == []  # 不把旧字符串自动包装成结构化证据。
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
    assert "completion_status" not in result.model_dump()  # P1-3 接入终态映射。
    assert RunStatus.SUCCEEDED.terminal
