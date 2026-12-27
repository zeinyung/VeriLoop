"""P2-3 失败指纹、真实 ProgressSignal 生产与振荡闭环验收。"""

from __future__ import annotations

import json
import sys

from agent.graph.builder import build_graph
from agent.graph.nodes import Deps
from agent.graph.replan_policy import evaluate
from agent.graph.state import AgentState, initial_state
from agent.graph.verification import (
    CheckSpec,
    ProgressSignal,
    VerificationKind,
    VerificationResult,
    normalize_failure_signature,
    progress_from_gate,
)
from agent.graph.verification_progress import progress_from_tools
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tools import registry
from agent.types import RunStatus, ToolCall, ToolResult
from agent.workspace.watcher import WorkspaceWatcher


def evidence(identifier: str, **changes: object) -> VerificationResult:
    return VerificationResult.model_validate(
        {
            "id": identifier,
            "check_id": "required",
            "kind": VerificationKind.TESTS,
            "command": ["pytest", "-q"],
            "exit_code": 1,
            "status": "failed",
            "collected_count": 2,
            "executed_count": 2,
            "passed_count": 1,
            "failed_count": 1,
            "collected_tests": ["test_task.py::test_a", "test_task.py::test_b"],
            "passed_tests": ["test_task.py::test_a"],
            "failed_tests": ["test_task.py::test_b"],
            "failure_signature": "a" * 64,
            "agent_initiated": False,
            "produced_at": 1.0,
            **changes,
        }
    )


def gate_progress(
    state: AgentState,
    evidence_items: list[VerificationResult],
    *,
    digest: str = "A",
    version: int = 0,
) -> AgentState:
    return progress_from_gate(
        state,
        evidence=evidence_items,
        workspace_version=version,
        workspace_digest=digest,
        results=[],
    )


def test_failure_signature_ignores_volatile_paths_time_ids_and_duration() -> None:
    first = """2026-10-22T10:11:12Z pid=1234
File "C:\\Users\\one\\AppData\\Local\\Temp\\run-a\\service.py", line 41
ValueError: expected 42 at 0x7fabc123 in 12.4ms
request 123e4567-e89b-12d3-a456-426614174000 token abcdef1234567890
"""
    second = """2027-01-03T01:02:03+08:00 process 9999
File "D:\\Temp\\run-z\\service.py", line 41
ValueError: expected 42 at 0x7fff9999 in 88ms
request 923e4567-e89b-12d3-a456-426614174999 token 9999999999999999
"""
    failed = ["tests/test_service.py::test_answer"]
    assert normalize_failure_signature(first, failed_tests=failed) == (
        normalize_failure_signature(second, failed_tests=failed)
    )


def test_failure_signature_changes_for_a_substantive_error() -> None:
    common = 'File "/tmp/run/service.py", line 41\n'
    first = normalize_failure_signature(
        common + "AssertionError: assert answer == 42",
        failed_tests=["tests/test_service.py::test_answer"],
    )
    changed_assertion = normalize_failure_signature(
        common + "AssertionError: assert answer == 43",
        failed_tests=["tests/test_service.py::test_answer"],
    )
    changed_node = normalize_failure_signature(
        common + "AssertionError: assert answer == 42",
        failed_tests=["tests/test_service.py::test_other"],
    )
    assert len({first, changed_assertion, changed_node}) == 3


def test_newly_passing_tests_requires_the_same_complete_test_set() -> None:
    state = initial_state("progress", "compare checks")
    state["iterations"] = 1
    state.update(gate_progress(state, [evidence("first")]))
    assert state["progress"].newly_passing_tests == 0

    state["iterations"] = 2
    state["progress"] = ProgressSignal()
    improved = evidence(
        "second",
        exit_code=0,
        status="passed",
        passed_count=2,
        failed_count=0,
        passed_tests=["test_task.py::test_a", "test_task.py::test_b"],
        failed_tests=[],
        failure_signature="",
    )
    update = gate_progress(state, [evidence("first"), improved])
    assert update["progress"].newly_passing_tests == 1
    state.update(update)

    state["iterations"] = 3
    state["progress"] = ProgressSignal()
    different_set = evidence(
        "third",
        exit_code=0,
        status="passed",
        collected_count=3,
        executed_count=3,
        passed_count=3,
        failed_count=0,
        collected_tests=[
            "test_task.py::test_a",
            "test_task.py::test_b",
            "test_task.py::test_c",
        ],
        passed_tests=[
            "test_task.py::test_a",
            "test_task.py::test_b",
            "test_task.py::test_c",
        ],
        failed_tests=[],
        failure_signature="",
    )
    update = gate_progress(state, [evidence("first"), improved, different_set])
    assert update["progress"].newly_passing_tests == 0


def test_replayed_evidence_and_diagnostic_content_are_not_new_progress() -> None:
    state = initial_state("dedupe", "consume once")
    state["iterations"] = 1
    failed = evidence("same")
    state.update(gate_progress(state, [failed]))
    assert state["progress"].new_diagnostic_evidence

    state["iterations"] = 2
    state["progress"] = ProgressSignal()
    state.update(gate_progress(state, [failed, failed.model_copy(deep=True)]))
    assert state["progress"] == ProgressSignal()

    diagnostic = ToolResult(
        call_id="read-1",
        tool="read_file",
        ok=True,
        content='File "C:\\Temp\\run\\app.py", line 9\nValueError: bad input',
        metadata={"mutating": False},
    )
    first = progress_from_tools(state, [diagnostic])
    assert first["progress"].new_diagnostic_evidence
    assert first["progress"].read_only_progress
    state.update(first)
    second = progress_from_tools(state, [diagnostic.model_copy(deep=True)])
    assert second["progress"] == ProgressSignal()


def test_plain_read_only_success_is_not_diagnostic_progress() -> None:
    state = initial_state("read", "inspect")
    result = ToolResult(
        call_id="list",
        tool="list_dir",
        ok=True,
        content="app.py\ntests",
        metadata={"mutating": False},
    )
    update = progress_from_tools(state, [result])
    assert update["progress"] == ProgressSignal()


def test_real_aba_and_bab_share_one_generated_r6_key() -> None:
    first = initial_state("aba", "oscillate")
    first.update(iterations=3, digest_history=["A", "B"], progress=ProgressSignal())
    first.update(gate_progress(first, [], digest="A", version=3))
    assert first["progress"].oscillating_changes

    second = initial_state("bab", "oscillate")
    second.update(iterations=3, digest_history=["B", "A"], progress=ProgressSignal())
    second.update(gate_progress(second, [], digest="B", version=3))
    assert second["progress"].oscillating_changes
    assert evaluate(first).trigger_key == evaluate(second).trigger_key


def test_real_workspace_digest_cycle_triggers_r6_unless_tests_improve(ctx, settings) -> None:
    source = ctx.workspace.root / "module.py"
    source.write_text("value = 'A'\n", encoding="utf-8")
    watcher = WorkspaceWatcher(
        ctx.workspace.root,
        record_path=settings.trace_dir / "p2-3-cycle.workspace.jsonl",
    )
    state = initial_state("cycle", "detect a real content cycle")
    state.update(
        workspace_digest=watcher.workspace_digest,
        workspace_version=watcher.workspace_version,
        digest_history=[watcher.workspace_digest],
    )
    for iteration, content in enumerate(["value = 'B'\n", "value = 'A'\n"], start=1):
        source.write_text(content, encoding="utf-8")
        change = watcher.scan(full=True)
        state.update(iterations=iteration, progress=ProgressSignal())
        state.update(
            progress_from_gate(
                state,
                evidence=[],
                workspace_version=change.workspace_version,
                workspace_digest=change.snapshot.workspace_digest,
                results=[],
            )
        )
        state.update(
            workspace_version=change.workspace_version,
            workspace_digest=change.snapshot.workspace_digest,
        )
    assert state["progress"].oscillating_changes
    assert evaluate(state).rule == "R6"
    state["progress"].newly_passing_tests = 1
    assert evaluate(state) is None


def _plan_response() -> LLMResponse:
    return LLMResponse(
        text=json.dumps(
            {
                "steps": [
                    {"description": "write implementation", "expected_tool": "write_file"},
                    {"description": "inspect implementation", "expected_tool": "read_file"},
                    {"description": "verify implementation", "expected_tool": "run_tests"},
                    {"description": "deliver result", "expected_tool": "submit_result"},
                ]
            }
        )
    )


def _tool_response(name: str, **arguments: object) -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(name=name, arguments=arguments)])


def _observation() -> LLMResponse:
    return LLMResponse(
        text=json.dumps(
            {"summary": "step verified", "step_satisfied": True, "verdict": "continue"}
        )
    )


def test_four_round_write_verify_submit_keeps_condition_a_clear(ctx, settings) -> None:
    """真实工具/harness 四轮任务持续获得进展，不能被默认全负信号提前终止。"""
    test_file = ctx.workspace.root / "test_required.py"
    test_file.write_text(
        "def test_answer():\n    from solution import answer\n    assert answer == 42\n",
        encoding="utf-8",
    )
    watcher = WorkspaceWatcher(
        ctx.workspace.root,
        record_path=settings.trace_dir / "p2-3-progress.workspace.jsonl",
    )
    ctx.scratch["workspace_watcher"] = watcher
    bus = EventBus("p2-3-progress")
    ctx.events = bus
    queue = [
        _plan_response(),
        _tool_response("write_file", path="solution.py", content="answer = 42\n"),
        _observation(),
        _tool_response("read_file", path="solution.py"),
        _observation(),
        _tool_response("run_tests", target="test_required.py"),
        _observation(),
        _tool_response(
            "submit_result",
            summary="implemented and verified",
            artifacts=["solution.py"],
            confidence=1.0,
        ),
        _observation(),
        LLMResponse(text="completed"),
    ]
    deps = Deps(
        settings=settings,
        ctx=ctx,
        llm=ScriptedClient(queue=queue),
        registry=registry,
        bus=bus,
        tool_names=["write_file", "read_file", "run_tests", "submit_result"],
    )
    check = CheckSpec(
        check_id="required",
        name="required pytest",
        tool="run_tests",
        command_template=[sys.executable, "-m", "pytest", "-q", "test_required.py"],
        source="task_meta",
        protected_inputs=["test_required.py"],
    )
    graph = build_graph(deps, required_checks=[check])
    snapshots = list(
        graph.stream(
            initial_state("p2-3-progress", "write verify and deliver"),
            stream_mode="values",
        )
    )
    terminal_rounds: dict[int, int] = {}
    for snapshot in snapshots:
        round_number = snapshot.get("terminal_round", 0)
        if round_number:
            terminal_rounds[round_number] = snapshot.get("no_progress_streak", -1)
    final = snapshots[-1]
    # First exploration earns one progress signal, never trusted evidence.
    assert terminal_rounds == {1: 0, 2: 0, 3: 0, 4: 1}
    explored = next(s for s in snapshots if s.get("terminal_round") == 3)
    assert explored["progress"].first_self_test_pass and not explored["evidence"]
    assert final["iterations"] == 4
    assert final["no_progress_streak"] == 1
    assert len(final["digest_history"]) == 2
    assert final["digest_history"][0] != final["digest_history"][1]
    assert final["program_stop_reason"] is None
    assert final["status"] is RunStatus.SUCCEEDED
    assert final["completion"].status == "verified"


def test_prose_round_resets_an_old_positive_signal_before_condition_a(ctx, settings) -> None:
    bus = EventBus("p2-3-prose-reset")
    ctx.events = bus
    deps = Deps(
        settings=settings,
        ctx=ctx,
        llm=ScriptedClient(
            queue=[
                LLMResponse(text=json.dumps({"steps": [{"description": "keep working"}]})),
                LLMResponse(text="first prose"),
                LLMResponse(text="second prose"),
                LLMResponse(text="third prose"),
                LLMResponse(text="fourth prose"),
            ]
        ),
        registry=registry,
        bus=bus,
        tool_names=["list_dir"],
    )
    state = initial_state("p2-3-prose-reset", "do not reuse old progress")
    state["progress"] = ProgressSignal(completed_step=True)
    snapshots = list(build_graph(deps, required_checks=[]).stream(state, stream_mode="values"))
    streaks: dict[int, int] = {}
    for snapshot in snapshots:
        round_number = snapshot.get("terminal_round", 0)
        if round_number:
            streaks[round_number] = snapshot.get("no_progress_streak", -1)
    final = snapshots[-1]
    assert streaks == {1: 1, 2: 2, 3: 3, 4: 4}
    assert final["status"] is RunStatus.FAILED
    assert "condition A" in final["error"]
