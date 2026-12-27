"""P2-1 纯策略验收；证据/工具结果为显式 fake 输入，不声称实际执行检查。"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict

import pytest
from langgraph.graph import StateGraph

from agent.graph.replan_policy import (
    evaluate,
    record_round,
    record_tool_outcomes,
    suppressed_trigger,
)
from agent.graph.state import AgentState, as_dict, initial_state
from agent.graph.verification import ProgressSignal, VerificationKind, VerificationResult
from agent.types import Observation, Plan, Step, StepStatus, ToolCall, ToolResult, Verdict


def policy_state() -> AgentState:
    state = initial_state("policy", "exercise deterministic triggers")
    state["iterations"] = 1
    state["plan"] = Plan(
        goal="fix",
        steps=[
            Step(
                id="step-1",
                description="fix implementation",
                status=StepStatus.ACTIVE,
                attempts=1,
            )
        ],
    )
    return state


def fake_evidence(identifier: str, **changes: object) -> VerificationResult:
    return VerificationResult.model_validate(
        {
            "id": identifier,
            "check_id": "required",
            "kind": VerificationKind.TESTS,
            "command": ["pytest", "-q"],
            "status": "failed",
            "exit_code": 1,
            "executed_count": 1,
            "failure_signature": "a" * 64,
            "agent_initiated": False,
            "produced_at": 1.0,
            **changes,
        }
    )


def positive(rule: str) -> AgentState:
    state = policy_state()
    if rule == "R1":
        call = ToolCall(name="run_tests", arguments={"target": "tests"})
        for index in range(2):
            call.id = f"r1-{index}"
            state.update(record_tool_outcomes(
                state,
                [call],
                [ToolResult(call_id=call.id, tool=call.name, ok=False, error="failed")],
            ))
    elif rule == "R2":
        state["progress"] = ProgressSignal(newly_passing_tests=1)
        state["evidence"] = [fake_evidence("old", status="passed", exit_code=0)]
        state["evidence_version"] = 5
        state.update(record_round(state))
        state["iterations"] += 1
        state["plan"].current.attempts = 3
    elif rule == "R3":
        state["progress"] = ProgressSignal(new_diagnostic_evidence=True)
        state["evidence"] = [fake_evidence("first")]
        state.update(record_round(state))
        state["iterations"] += 1
        state["evidence"].append(fake_evidence("second"))
    elif rule == "R4":
        state.update(record_round(state))
        state["iterations"] += 1
    elif rule == "R5":
        state["last_observation"] = Observation(summary="premise invalid", verdict=Verdict.REPLAN)
    elif rule == "R6":
        state["digest_history"] = ["a" * 64, "b" * 64, "a" * 64]
        state["progress"] = ProgressSignal(oscillating_changes=True)
    return state


@pytest.mark.parametrize(
    ("rule", "priority"),
    [
        ("R1", 3),
        ("R2", 4),
        ("R3", 2),
        ("R4", 5),
        ("R5", 1),
        ("R6", 2),
    ],
)
def test_each_frozen_rule_produces_only_a_trigger(rule: str, priority: int) -> None:
    state = positive(rule)
    before = copy.deepcopy(state)
    trigger = evaluate(state)
    assert trigger is not None
    assert trigger.rule == rule and trigger.priority == priority
    assert trigger.trigger_key.startswith(rule + ":")
    assert set(asdict(trigger)) == {"rule", "priority", "trigger_key", "reason"}
    assert state == before
    assert not state["finished"] and state["recovery_decision"] is None


def test_r1_failure_streak_success_reset_and_argument_pairing_are_real_transitions() -> None:
    state = policy_state()
    for index, ok in enumerate([False, False, True, False]):
        call = ToolCall(id=f"call-{index}", name="run_tests", arguments={"target": "tests"})
        result = ToolResult(call_id=call.id, tool=call.name, ok=ok)
        before = copy.deepcopy(state)
        updated = record_tool_outcomes(state, [call], [result])
        assert state == before
        state.update(updated)
        trigger = evaluate(state)
        assert (trigger is not None and trigger.rule == "R1") is (index == 1)
    assert next(iter(state["failure_streaks"].values())).attempt_count == 1


def test_r1_three_successful_identical_calls_never_trigger_or_use_seen_calls() -> None:
    state = policy_state()
    for index in range(3):
        call = ToolCall(id=f"success-{index}", name="run_tests", arguments={"target": "tests"})
        result = ToolResult(call_id=call.id, tool=call.name, ok=True)
        state.update(record_tool_outcomes(state, [call], [result]))
    state["seen_calls"] = {"legacy": 999}
    state["idle_turns"] = 999
    assert evaluate(state) is None


def test_r1_duplicate_result_for_one_call_does_not_count_as_two_failures() -> None:
    call = ToolCall(id="one-call", name="run_tests", arguments={})
    result = ToolResult(call_id=call.id, tool=call.name, ok=False)
    state = policy_state()
    state.update(record_tool_outcomes(state, [call], [result, result.model_copy(deep=True)]))
    assert next(iter(state["failure_streaks"].values())).attempt_count == 1


def test_r1_changed_arguments_with_same_root_trigger_while_unpaired_results_are_ignored() -> None:
    calls = [
        ToolCall(id="one", name="run_tests", arguments={"target": "one"}),
        ToolCall(id="two", name="run_tests", arguments={"target": "two"}),
    ]
    results = [ToolResult(call_id=call.id, tool=call.name, ok=False) for call in calls]
    results += [
        ToolResult(call_id="unknown", tool="run_tests", ok=False),
        ToolResult(call_id="one", tool="different_tool", ok=False),
    ]
    state = policy_state()
    state.update(record_tool_outcomes(state, calls, results))
    streak = next(iter(state["failure_streaks"].values()))
    assert streak.attempt_count == 1
    assert streak.root_count == 2
    assert evaluate(state).trigger_key.startswith("R1:root:")


def test_r1_key_is_stable_across_dict_order_and_does_not_reveal_arguments() -> None:
    secret = "sk-fake-private-argument"
    first, second = policy_state(), policy_state()
    for state, arguments in [
        (first, {"token": secret, "x": 1}),
        (second, {"x": 1, "token": secret}),
    ]:
        for index in range(2):
            call = ToolCall(id=f"call-{index}", name="run_command", arguments=arguments)
            state.update(record_tool_outcomes(
                state,
                [call],
                [ToolResult(call_id=call.id, tool=call.name, ok=False, error="failed")],
            ))
    assert evaluate(first) == evaluate(second)
    assert secret not in json.dumps(asdict(evaluate(first)))


@pytest.mark.parametrize("attempts", [0, 1, 2])
def test_r2_attempt_threshold_is_not_cumulative_call_count(attempts: int) -> None:
    state = positive("R2")
    state["plan"].current.attempts = attempts
    assert evaluate(state) is None


def test_r2_evidence_version_progress_prevents_the_trigger() -> None:
    state = positive("R2")
    state["evidence_version"] += 1
    state["evidence"].append(fake_evidence("new", status="passed", exit_code=0))
    assert evaluate(state) is None


def test_r2_does_not_reuse_the_previous_steps_evidence_baseline() -> None:
    state = positive("R2")
    state["plan"].steps = [Step(id="step-2", description="new step", attempts=3)]
    assert evaluate(state) is None
    state.update(record_round(state))
    assert state["replan_snapshot"]["step_id"] == "step-2"
    assert state["replan_snapshot"]["step_evidence_version"] == 5


@pytest.mark.parametrize(
    "changes",
    [
        {"failure_signature": "b" * 64},
        {"failure_signature": ""},
        {"agent_initiated": True},
        {"status": "invalid", "exit_code": 5},
        {"status": "passed", "exit_code": 0},
    ],
)
def test_r3_needs_new_matching_trusted_failed_evidence(changes: dict[str, object]) -> None:
    state = positive("R3")
    state["evidence"][-1] = fake_evidence("second", **changes)
    assert evaluate(state) is None


def test_r3_consumed_evidence_cannot_be_replayed_as_new() -> None:
    state = positive("R3")
    assert evaluate(state).rule == "R3"
    state.update(record_round(state))
    assert evaluate(state) is None
    assert state["last_failure_signature"] == "a" * 64


@pytest.mark.parametrize("tail", ["passed", "different_failure"])
def test_r3_later_check_does_not_hide_a_repeated_failure_in_the_same_batch(tail: str) -> None:
    state = positive("R3")
    state["evidence"].append(
        fake_evidence(
            "tail",
            status="passed" if tail == "passed" else "failed",
            exit_code=0 if tail == "passed" else 1,
            failure_signature="b" * 64,
        )
    )
    assert evaluate(state).rule == "R3"
    assert record_round(state)["last_failure_signature"] == (
        "a" * 64 if tail == "passed" else "b" * 64
    )


def test_r3_reappending_consumed_evidence_id_is_not_a_new_failure() -> None:
    state = positive("R3")
    state["evidence"][-1] = state["evidence"][0].model_copy(deep=True)
    assert evaluate(state) is None


@pytest.mark.parametrize(
    "signal",
    [
        ProgressSignal(new_diagnostic_evidence=True),
        ProgressSignal(workspace_progress=True),
        ProgressSignal(newly_passing_tests=1),
        ProgressSignal(read_only_progress=True),
    ],
)
def test_r4_effective_progress_resets_two_round_stagnation(signal: ProgressSignal) -> None:
    state = positive("R4")
    state["progress"] = signal
    assert evaluate(state) is None
    updated = record_round(state)
    assert updated["replan_snapshot"]["stagnant_rounds"] == 0


@pytest.mark.parametrize("kind", ["flag", "workspace", "step", "evidence", "success"])
def test_r4_raw_activity_without_effective_progress_does_not_reset_window(kind: str) -> None:
    state = positive("R4")
    if kind == "flag":
        state["files_changed_since_step"] = True
    elif kind == "workspace":
        state["workspace_version"] += 1
    elif kind == "step":
        state["step_progress_version"] += 1
    elif kind == "evidence":
        state["evidence"].append(fake_evidence("diagnostic", status="invalid", exit_code=2))
    else:
        state["last_success_tool_seq"] += 1
        state["last_results"] = [ToolResult(call_id="success", tool="run_tests", ok=True)]
    assert evaluate(state).rule == "R4"


def test_r4_plain_readonly_success_is_not_productive_progress() -> None:
    state = positive("R4")
    state["last_success_tool_seq"] += 1
    state["last_results"] = [
        ToolResult(call_id="read", tool="read_file", ok=True, metadata={"mutating": False})
    ]
    assert evaluate(state).rule == "R4"
    state["progress"] = ProgressSignal(read_only_progress=True)
    assert evaluate(state) is None


def test_r4_one_quiet_round_or_idle_turn_count_is_insufficient() -> None:
    state = policy_state()
    state["idle_turns"] = 999
    assert evaluate(state) is None
    assert record_round(state)["replan_snapshot"]["stagnant_rounds"] == 1
    assert evaluate(initial_state("fresh", "task")) is None


def test_r4_replayed_evidence_does_not_reset_the_two_round_window() -> None:
    state = policy_state()
    state["evidence"] = [fake_evidence("old")]
    state["progress"] = ProgressSignal(new_diagnostic_evidence=True)
    state.update(record_round(state))
    state["progress"] = ProgressSignal()
    for iteration in [2, 3]:
        state["iterations"] = iteration
        state["evidence"].append(state["evidence"][0].model_copy(deep=True))
        trigger = evaluate(state)
        assert (trigger is not None and trigger.rule == "R4") is (iteration == 3)
        state.update(record_round(state))


@pytest.mark.parametrize("verdict", [Verdict.CONTINUE, Verdict.FINISH, Verdict.GIVE_UP])
def test_r5_only_explicit_replan_matches_and_model_cannot_end_run(verdict: Verdict) -> None:
    state = policy_state()
    state["last_observation"] = Observation(summary="suggestion", verdict=verdict)
    before = copy.deepcopy(state)
    assert evaluate(state) is None
    assert state == before and not state["finished"]


@pytest.mark.parametrize(
    "history", [[], ["A", "B"], ["A", "A", "A"], ["A", "B", "C"], ["", "B", ""]]
)
def test_r6_requires_a_real_three_snapshot_return(history: list[str]) -> None:
    state = positive("R6")
    state["digest_history"] = history
    assert evaluate(state) is None


def test_r6_requires_precomputed_no_improvement_signal_and_respects_progress() -> None:
    state = positive("R6")
    state["progress"] = ProgressSignal()
    assert evaluate(state) is None
    state["progress"] = ProgressSignal(oscillating_changes=True, newly_passing_tests=1)
    assert evaluate(state) is None


def test_r6_rotating_the_same_two_content_cycle_keeps_the_suppression_key() -> None:
    first, second = positive("R6"), positive("R6")
    second["digest_history"] = ["b" * 64, "a" * 64, "b" * 64]
    assert evaluate(first).trigger_key == evaluate(second).trigger_key
    second["replan_reasons"] = [evaluate(first).trigger_key] * 2
    assert evaluate(second) is None


@pytest.mark.parametrize("rule", ["R1", "R2", "R3", "R4", "R5", "R6"])
def test_same_trigger_key_can_fire_twice_then_is_suppressed_without_termination(rule: str) -> None:
    state = positive(rule)
    trigger = evaluate(state)
    assert trigger is not None
    for count in [0, 1]:
        state["replan_reasons"] = [trigger.trigger_key] * count
        assert evaluate(state) == trigger
        assert suppressed_trigger(state) is None
    state["replan_reasons"] = [trigger.trigger_key] * 2
    before = copy.deepcopy(state)
    assert evaluate(state) is None
    assert suppressed_trigger(state) == trigger
    assert state == before and not state["finished"]
    assert state["recovery_decision"] is None


def test_priority_and_suppression_do_not_fall_through_to_a_lower_rule() -> None:
    state = positive("R3")
    state["progress"] = ProgressSignal(oscillating_changes=True)
    state["digest_history"] = ["A", "B", "A"]
    state["failure_streaks"] = positive("R1")["failure_streaks"]
    assert evaluate(state).rule == "R3"  # R3 与 R6 同级，稳定选 R3。
    state["last_observation"] = Observation(summary="revise", verdict=Verdict.REPLAN)
    assert evaluate(state).rule == "R5"
    state["replan_reasons"] = [evaluate(state).trigger_key] * 2
    assert evaluate(state) is None
    assert suppressed_trigger(state).rule == "R5"


def test_r6_outranks_r1_and_r1_outranks_r2_and_r4() -> None:
    state = positive("R2")
    state["failure_streaks"] = positive("R1")["failure_streaks"]
    assert evaluate(state).rule == "R1"
    state["progress"] = ProgressSignal(oscillating_changes=True)
    state["digest_history"] = ["A", "B", "A"]
    assert evaluate(state).rule == "R6"


def test_round_updates_are_pure_idempotent_and_serializable_with_independent_defaults() -> None:
    state = policy_state()
    before = copy.deepcopy(state)
    updates = record_round(state)
    assert state == before
    state.update(updates)
    assert record_round(state) == updates
    assert evaluate(state) == evaluate(copy.deepcopy(state))
    exported = json.loads(json.dumps(as_dict(state)))
    assert exported["replan_snapshot"]["iteration"] == 1
    exported["replan_snapshot"]["stagnant_rounds"] = 100
    assert state["replan_snapshot"]["stagnant_rounds"] == 1
    assert initial_state("another", "task")["replan_snapshot"] is None


def test_snapshot_survives_langgraph_without_changing_routing_or_finishing() -> None:
    graph = StateGraph(AgentState)
    graph.add_node("snapshot", record_round)
    graph.set_entry_point("snapshot")
    graph.set_finish_point("snapshot")
    output = graph.compile().invoke(policy_state())
    assert output["replan_snapshot"]["stagnant_rounds"] == 1
    assert not output["finished"]


def test_finished_run_and_foreign_suppression_keys_do_not_corrupt_policy() -> None:
    state = positive("R1")
    state["replan_reasons"] = ["R1:another-key"] * 20
    assert evaluate(state).rule == "R1"
    state["finished"] = True
    assert evaluate(state) is suppressed_trigger(state) is None


@pytest.mark.parametrize("rule", ["R1", "R3", "R4", "R6"])
def test_runtime_rules_do_not_require_a_plan(rule):
    state = positive(rule)
    del state["plan"]
    assert evaluate(state).rule == rule
