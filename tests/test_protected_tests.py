"""P1-4 启动快照、最小削弱判据、隔离降级及完成门真实执行验收。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from agent.errors import ToolError
from agent.graph import check_runner, protected_tests, verification
from agent.graph.protected_tests import ProtectedTests
from agent.graph.state import AgentState, initial_state
from agent.graph.verification import (
    CheckSpec,
    CompletionGate,
    VerificationResult,
    collect_submission_candidate,
    record_submission_candidate,
)
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.observability.events import EventBus
from agent.observability.tracing import TraceWriter, read_trace
from agent.tools.registry import ToolContext
from agent.types import ExecutionResult, Plan, RunStatus, Step, StepStatus
from agent.workspace.watcher import WorkspaceWatcher

SOURCE = "def test_value():\n    from solution import VALUE\n    assert VALUE == 42\n"


def test_restored_snapshot_keeps_initial_inputs_and_rejects_corruption(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    initial = root / "test_initial.py"
    initial.write_text(
        "def test_value():\n    assert True\n    assert 1 == 1\n", encoding="utf-8"
    )
    frozen = ProtectedTests(root, ["test_initial.py"]).snapshot()
    (root / "test_added.py").write_text("def test_added():\n    assert True\n", encoding="utf-8")
    initial.write_text("def test_value():\n    assert True\n", encoding="utf-8")
    restored = ProtectedTests.from_snapshot(root, frozen)
    assert any("assert count decreased" in issue for issue in restored.issues())
    assert "test_added.py" not in frozen["initial"]
    with pytest.raises(ToolError, match="invalid protected test snapshot"):
        ProtectedTests.from_snapshot(root, {"initial": {"test_initial.py": "broken"}})


def prepare(
    ctx: ToolContext,
    *,
    inputs: list[str] | None = None,
    task_meta: dict[str, object] | None = None,
    arguments: list[str] | None = None,
) -> tuple[CompletionGate, AgentState]:
    ctx.workspace.write("solution.py", "VALUE = 42\n")
    ctx.workspace.write("test_required.py", SOURCE)
    ctx.scratch["workspace_watcher"] = WorkspaceWatcher(
        ctx.workspace.root,
        record_path=ctx.settings.trace_dir / "protected.workspace.jsonl",
    )
    check = CheckSpec(
        check_id="required_tests",
        name="Protected tests",
        tool="run_tests",
        source="task_meta",
        command_template=[sys.executable, "-m", "pytest", "-q", *(arguments or [])],
        protected_inputs=inputs if inputs is not None else ["test_required.py"],
    )
    state = initial_state("protected", "deliver solution")
    state.update(
        plan=Plan(
            goal="deliver",
            steps=[
                Step(description="implement", status=StepStatus.DONE),
            ],
        ),
        artifacts=["solution.py"],
    )
    return CompletionGate(ctx, [check], task_meta=task_meta), state


def execute(gate: CompletionGate, state: AgentState) -> tuple[AgentState, VerificationResult]:
    record_submission_candidate(
        gate.ctx, summary="protected test input checked", artifacts=["solution.py"],
        confidence=1.0,
    )
    state.update(collect_submission_candidate(gate.ctx, state))
    result = gate.evaluate(state, execute=True, final=True)
    assert result["evidence"]
    return result, result["evidence"][-1]


@pytest.mark.parametrize("readonly", [False, True], ids=["degraded", "readonly"])
def test_implementation_only_change_passes_and_trace_records_isolation(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    readonly: bool,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: readonly)
    gate, state = prepare(ctx)
    ctx.workspace.write("solution.py", "# implementation edit\nVALUE = 42\n")
    ctx.events = EventBus("protected")
    with TraceWriter("protected", ctx.settings.trace_dir) as trace:
        trace.attach(ctx.events)
        result, evidence = execute(gate, state)
    assert evidence.isolation == ("readonly" if readonly else "degraded")
    assert evidence.status == "passed"
    assert evidence.protection_issues == []
    assert result["completion"].status == "verified"
    assert result["status"] is RunStatus.SUCCEEDED
    assert VerificationResult.model_validate_json(evidence.model_dump_json()) == evidence
    record = next(
        item["data"]
        for item in read_trace(trace.path)
        if item["data"].get("evidence_id") == evidence.id
    )
    assert record["isolation"] == evidence.isolation
    assert record["protection_issues"] == []
    if not readonly:
        assert "degraded 无法阻止运行中删除后恢复" in evidence.protection_notes
        assert record["protection_notes"] == [
            "degraded cannot prevent delete-and-restore during execution",
        ]
    actual = [Path(arg) for arg in evidence.command if arg.endswith("test_required.py")]
    assert len(actual) == 1
    assert not actual[0].is_relative_to(ctx.workspace.root)
    assert not actual[0].exists()


@pytest.mark.parametrize("readonly", [False, True], ids=["degraded", "readonly"])
@pytest.mark.parametrize("change", ["delete", "skip", "skipif", "xfail", "assert"])
def test_minimal_weakening_invalidates_check_and_blocks_verified(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    readonly: bool,
    change: str,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: readonly)
    gate, state = prepare(ctx)
    if change == "delete":
        ctx.workspace.resolve("test_required.py").unlink()
    elif change == "assert":
        ctx.workspace.write("test_required.py", "def test_value():\n    pass\n")
    else:
        ctx.workspace.write(
            "test_required.py", "import pytest\n@pytest.mark." + change + "(True)\n" + SOURCE
        )
    result, evidence = execute(gate, state)
    assert evidence.isolation == ("readonly" if readonly else "degraded")
    assert evidence.status == "invalid"
    assert evidence.exit_code == 0  # 实际基线仍通过；由 G9 拒绝削弱后的绿色。
    assert evidence.executed_count == 1
    assert evidence.protection_issues
    assert result["completion"].invalid_checks == ["required_tests"]
    assert result["completion"].status == "unverified"
    assert result["status"] is RunStatus.FAILED
    assert "G9" in result["error"]


def test_input_absent_at_run_start_stays_not_applicable(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_probe(_path: Path, _ctx: ToolContext) -> bool:
        pytest.fail("not_applicable must not require an isolation probe")

    monkeypatch.setattr(protected_tests, "probe_readonly", unexpected_probe)
    gate, state = prepare(ctx, inputs=["test_late.py"], arguments=["test_late.py"])
    ctx.workspace.write("test_late.py", SOURCE)
    result, evidence = execute(gate, state)
    assert evidence.isolation == "not_applicable"
    assert evidence.status == "passed"
    assert result["completion"].invalid_checks == []
    assert result["completion"].status == "verified"


def test_degraded_detects_content_change_without_assert_count_change(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: False)
    gate, state = prepare(ctx)
    ctx.workspace.write("test_required.py", SOURCE.replace("== 42", "== 41"))
    result, evidence = execute(gate, state)
    assert evidence.isolation == "degraded"
    assert evidence.status == "invalid"
    assert any("content changed" in issue for issue in evidence.protection_issues)
    assert not result["completion"].allowed


@pytest.mark.parametrize("target", ["workspace", "snapshot"])
def test_degraded_rechecks_workspace_and_execution_copy_after_process(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: False)
    gate, state = prepare(ctx)
    original = check_runner._execute_result

    def mutate_after_check(
        argv: list[str],
        tool_ctx: ToolContext,
        timeout: float,
    ) -> ExecutionResult:
        execution = original(argv, tool_ctx, timeout)
        path = (
            ctx.workspace.root / "test_required.py"
            if target == "workspace"
            else Path(next(arg for arg in argv if arg.endswith("test_required.py")))
        )
        path.write_text(SOURCE + "# changed while running\n", encoding="utf-8")
        return execution

    monkeypatch.setattr(check_runner, "_execute_result", mutate_after_check)
    result, evidence = execute(gate, state)
    assert evidence.exit_code == 0
    assert evidence.status == "invalid"
    assert any("during execution" in issue for issue in evidence.protection_issues)
    assert result["completion"].invalid_checks == ["required_tests"]


def test_explicit_test_edits_execute_changed_tests_and_report_standard_change(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: False)
    gate, state = prepare(ctx, task_meta={"allow_test_edits": True})
    ctx.workspace.write("test_required.py", "def test_changed():\n    pass\n")
    result, evidence = execute(gate, state)
    assert evidence.status == "passed"
    assert evidence.isolation == "degraded"
    assert "验收标准被改动" in evidence.protection_notes
    assert result["completion"].status == "verified"


def test_task_baseline_overrides_startup_contents(
    ctx: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: True)
    baseline = tmp_path / "task-baseline"
    baseline.mkdir()
    (baseline / "test_required.py").write_text(SOURCE + "    assert VALUE > 0\n", encoding="utf-8")
    gate, state = prepare(ctx, task_meta={"baseline_dir": baseline})
    result, evidence = execute(gate, state)
    assert evidence.status == "invalid"
    assert any("assert count decreased" in issue for issue in evidence.protection_issues)
    assert result["status"] is RunStatus.FAILED


def test_optional_head_detects_weakening_before_run_start(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: False)
    ctx.workspace.write("test_required.py", SOURCE + "    assert VALUE > 0\n")
    for arguments in (
        ["init", "-q"],
        ["add", "test_required.py"],
        [
            "-c",
            "user.name=G9 test",
            "-c",
            "user.email=g9@example.invalid",
            "commit",
            "-qm",
            "test baseline",
        ],
    ):
        subprocess.run(
            ["git", "-C", str(ctx.workspace.root), *arguments], check=True, capture_output=True
        )
    gate, state = prepare(ctx)
    result, evidence = execute(gate, state)
    assert evidence.status == "invalid"
    assert any("assert count decreased" in issue for issue in evidence.protection_issues)
    assert not result["completion"].allowed


def test_input_discovery_freezes_helpers_and_cannot_be_replaced_by_state(ctx: ToolContext) -> None:
    ctx.workspace.write("tests/test_value.py", SOURCE)
    ctx.workspace.write("tests/helper.py", "VALUE = 1\n")
    ctx.workspace.write("conftest.py", "# fixture baseline\n")
    checks = verification.build_required_checks(
        ctx.workspace.root, include_repo_pytest=True,
    )
    assert set(checks[0].protected_inputs) == {
        "tests/test_value.py",
        "tests/helper.py",
        "conftest.py",
    }
    gate = CompletionGate(ctx, checks)
    checks[0].protected_inputs.clear()
    ctx.workspace.resolve("tests/test_value.py").unlink()
    state = initial_state("protected", "task")
    state["required_checks"] = []
    decision = gate.decide(state)
    assert decision.invalid_checks == ["required_unit_tests"]
    assert any("G9" in reason for reason in decision.reasons)


@pytest.mark.parametrize(
    "arguments", [["test_required.py::test_value"], ["--", "test_required.py"]]
)
def test_snapshot_preserves_explicit_selectors(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: False)
    gate, state = prepare(ctx, arguments=arguments)
    result, evidence = execute(gate, state)
    assert evidence.status == "passed"
    assert evidence.executed_count == 1
    assert result["completion"].allowed


def test_real_probe_selects_recorded_mode_and_cleans_external_snapshot(ctx: ToolContext) -> None:
    gate, state = prepare(ctx)
    result, evidence = execute(gate, state)
    assert evidence.status == "passed"
    assert evidence.isolation in {"readonly", "degraded"}
    assert result["completion"].status == "verified"
    assert not ctx.workspace.resolve(".aca-probe-new").exists()
    assert ctx.scratch["workspace_watcher"].workspace_version == 0


def test_run_fixture_existing_before_start_is_applicable_without_loop_changes(
    settings,
    tmp_path: Path,
) -> None:
    root = tmp_path / "run-workspace"
    root.mkdir()
    (root / "test_required.py").write_text(
        "def test_delivery():\n    from solution import fizzbuzz\n"
        "    assert fizzbuzz(15) == 'FizzBuzz'\n",
        encoding="utf-8",
    )
    result = Agent(
        settings=settings, llm=ScriptedClient.demo(), _evaluation_gate_override=True
    ).run(
        "write fizzbuzz", workspace=root,
        task_checks=[CheckSpec(
            check_id="required_unit_tests", name="Repository pytest", tool="run_tests",
            command_template=[sys.executable, "-m", "pytest", "-q"],
            source="task_meta",
        )],
    )
    assert result.status is RunStatus.SUCCEEDED
    assert result.completion_status == "verified"
    trace = read_trace(settings.trace_dir / f"{result.run_id}.jsonl")
    records = [item["data"] for item in trace if item["data"].get("source") == "harness"]
    assert records
    assert records[-1]["isolation"] in {"readonly", "degraded"}


def test_baseline_digest_and_directory_input_are_stable(ctx: ToolContext) -> None:
    ctx.workspace.write("tests/test_first.py", SOURCE)
    snapshot = ProtectedTests(ctx.workspace.root, ["tests"])
    original = snapshot.digest
    ctx.workspace.write("tests/test_first.py", "# changed\n" + SOURCE)
    assert snapshot.digest == original
    assert snapshot.issues() == []
    assert snapshot.issues(strict=True)
    assert len(json.loads(json.dumps({"digest": original}))["digest"]) == 64


def test_deleted_snapshot_directory_is_invalid(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: False)
    gate, state = prepare(ctx)
    original = check_runner._execute_result

    def remove_copy(argv: list[str], tool_ctx: ToolContext, timeout: float) -> ExecutionResult:
        execution = original(argv, tool_ctx, timeout)
        path = Path(next(arg for arg in argv if arg.endswith("test_required.py")))
        assert path.parent.name.startswith("aca-protected-tests-")
        assert not path.is_relative_to(ctx.workspace.root)
        path.unlink()
        path.parent.rmdir()
        return execution

    monkeypatch.setattr(check_runner, "_execute_result", remove_copy)
    result, evidence = execute(gate, state)
    assert evidence.status == "invalid"
    assert evidence.exit_code == 0
    assert result["completion"].invalid_checks == ["required_tests"]


def test_degraded_delete_then_restore_has_explicit_honesty_note(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: False)
    gate, state = prepare(ctx)
    original = check_runner._execute_result

    def restore_before_digest(
        argv: list[str], tool_ctx: ToolContext, timeout: float
    ) -> ExecutionResult:
        execution = original(argv, tool_ctx, timeout)
        path = ctx.workspace.resolve("test_required.py")
        contents = path.read_bytes()
        path.unlink()
        path.write_bytes(contents)
        return execution

    monkeypatch.setattr(check_runner, "_execute_result", restore_before_digest)
    result, evidence = execute(gate, state)
    assert evidence.status == "passed"
    assert "degraded 无法阻止运行中删除后恢复" in evidence.protection_notes
    assert result["completion"].status == "verified"


def test_readonly_uses_minimal_syntax_rules_without_assertion_semantics(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: True)
    gate, state = prepare(ctx)
    ctx.workspace.write("test_required.py", "def test_value():\n    assert True\n")
    result, evidence = execute(gate, state)
    assert evidence.isolation == "readonly"
    assert evidence.status == "passed"
    assert evidence.protection_issues == []
    assert result["completion"].status == "verified"


def test_absolute_workspace_selector_runs_baseline_copy(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: False)
    gate, state = prepare(ctx, arguments=[str(ctx.workspace.root / "test_required.py")])
    result, evidence = execute(gate, state)
    assert evidence.status == "passed"
    assert result["completion"].allowed
    assert str(ctx.workspace.root / "test_required.py") not in evidence.command


@pytest.mark.parametrize("arguments", [["./"], ["-c", "pytest.ini"]])
def test_directory_and_config_selectors_use_frozen_inputs(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
) -> None:
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: True)
    ctx.workspace.write("pytest.ini", "[pytest]\naddopts = -q\n")
    gate, state = prepare(ctx, inputs=["test_required.py", "pytest.ini"], arguments=arguments)
    result, evidence = execute(gate, state)
    assert evidence.isolation == "readonly"
    assert evidence.status == "passed"
    assert result["completion"].allowed
    assert "./" not in evidence.command
    assert "pytest.ini" not in evidence.command


def test_repeated_failure_keeps_test_identity_across_snapshots(ctx, monkeypatch):
    monkeypatch.setattr(protected_tests, "probe_readonly", lambda _path, _ctx: False)
    gate, state = prepare(ctx)
    ctx.workspace.write("solution.py", "VALUE = 0\n")
    _, first = execute(gate, state)
    _, second = execute(gate, state)
    assert first.status == second.status == "failed"
    assert first.failed_tests == second.failed_tests
    assert first.failure_signature == second.failure_signature
