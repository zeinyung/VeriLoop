"""P2-4 replanner 输入结构化验收；证据与工具结果为显式 fake，不声称实际执行检查。"""

from __future__ import annotations

from agent import prompts
from agent.graph.verification import VerificationKind, VerificationResult
from agent.types import Plan, Step, StepStatus, ToolResult


def failed_evidence(identifier: str, **changes: object) -> VerificationResult:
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
            "collected_tests": ["test_task.py::test_ok", "test_task.py::test_critical_thing"],
            "passed_tests": ["test_task.py::test_ok"],
            "failed_tests": ["test_task.py::test_critical_thing"],
            "failure_signature": "a" * 64,
            "agent_initiated": False,
            "produced_at": 1.0,
            **changes,
        }
    )


def plan_with_done_steps() -> Plan:
    return Plan(
        goal="deliver",
        steps=[
            Step(id="s1", description="read the failing test", status=StepStatus.DONE),
            Step(id="s2", description="fix implementation", status=StepStatus.DONE),
            Step(id="s3", description="verify with pytest", status=StepStatus.ACTIVE),
        ],
    )


def test_failure_after_the_thirteenth_history_entry_still_reaches_replanner() -> None:
    """关键失败放在第 13 条之后的历史里，仍由结构化证据进入 replanner 输入。"""
    history = [f"round {i}" for i in range(20)]
    history[13] = "round 13: FAILED test_critical_thing"
    user = prompts.replanner_user(
        "make tests pass",
        plan_with_done_steps(),
        evidence=[failed_evidence("e1")],
        recovery_results=[],
        history=history,
    )
    assert "RECENT FAILURE EVIDENCE" in user
    assert "test_critical_thing" in user
    # 该失败只存在于结构化证据：历史里的第 14 条既不在最近 3 轮，也不在更早摘要尾部。
    assert "round 13: FAILED" not in user
    assert "EARLIER HISTORY SUMMARY" in user


def test_replanner_input_keeps_exit_code_and_stderr_tail() -> None:
    """exit code 与失败用例名必保；工具错误只保留 stderr 尾部 40 行。"""
    long_error = "\n".join(f"stderr line {i} token {i:03d}" for i in range(1, 61))
    failed = ToolResult(call_id="c1", tool="run_tests", ok=False, error=long_error)
    user = prompts.replanner_user(
        "make tests pass",
        plan_with_done_steps(),
        evidence=[failed_evidence("e1", exit_code=2)],
        recovery_results=[failed],
        history=[],
    )
    assert "exit_code=2" in user
    assert "test_critical_thing" in user
    assert "token 060" in user
    assert "token 001" not in user


def test_completed_steps_are_rendered_alongside_plan_status() -> None:
    user = prompts.replanner_user("deliver", plan_with_done_steps(), history=[])
    assert "COMPLETED STEPS" in user
    assert "read the failing test" in user
    assert "fix implementation" in user
    assert "CURRENT PLAN (revision 0)" in user
    assert "verify with pytest" in user


def test_no_failures_omits_failure_section() -> None:
    user = prompts.replanner_user("deliver", plan_with_done_steps(), history=[])
    assert "RECENT FAILURE EVIDENCE" not in user
    assert "CURRENT PLAN" in user


def test_older_history_is_summarized_and_deduplicated() -> None:
    history = [f"round {i}" for i in range(10)] + ["round 7"]
    user = prompts.replanner_user("deliver", plan_with_done_steps(), history=history)
    assert "RECENT HISTORY (last 3 rounds)" in user
    assert "round 9" in user
    assert "round 0" not in user
    assert "earlier round(s) omitted" in user
