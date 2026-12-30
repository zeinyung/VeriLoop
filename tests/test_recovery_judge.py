"""P2-2 裁决、程序终止与真实图/trace 接线；纯状态用例明确使用构造输入。"""

from __future__ import annotations

import copy
import json
import sys
import time

import pytest

from agent.errors import StructuredOutputError
from agent.graph.builder import build_graph
from agent.graph.nodes import Deps
from agent.graph.nodes.recovery import (
    RecoveryJudge,
    record_terminal_round,
    record_tool_batch,
    terminal_by_program,
    terminal_reason,
)
from agent.graph.replan_policy import ReplanTrigger
from agent.graph.state import AgentState, as_dict, initial_state
from agent.graph.verification import (
    CheckSpec,
    CompletionDecision,
    ProgressSignal,
    RecoveryDecision,
)
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus, EventType
from agent.observability.metrics import RunMetrics
from agent.observability.tracing import TraceWriter, read_trace, redact
from agent.tools import registry
from agent.types import Observation, Plan, RunStatus, Step, StepStatus, ToolCall, ToolResult, Usage


def state_for_judge() -> AgentState:
    state = initial_state("recovery", "repair the implementation")
    state["plan"] = Plan(goal=state["task"], steps=[Step(id="step-1", description="repair")])
    state["recovery_trigger"] = ReplanTrigger("R5", 1, "R5:step-1", "premise contradicted")
    return state


def response(decision: str, reason: str = "Use the new approach.", **kwargs) -> LLMResponse:
    return LLMResponse(text=json.dumps({"decision": decision, "reason": reason}), **kwargs)


def dependencies(ctx, settings, queue=()) -> Deps:
    bus = EventBus("recovery")
    ctx.events = bus
    return Deps(
        settings=settings,
        ctx=ctx,
        llm=ScriptedClient(queue=list(queue)),
        registry=registry,
        bus=bus,
        tool_names=["list_dir", "edit_file", "write_file", "submit_result"],
    )


@pytest.mark.parametrize("action", ["continue", "retry", "adjust", "replan"])
def test_model_action_is_an_enum_and_feedback_reaches_actor(ctx, settings, action):
    deps = dependencies(ctx, settings, [response(action)])
    state = state_for_judge()
    before = copy.deepcopy(state)
    update = RecoveryJudge(deps)(state)
    assert update["recovery_decision"] is RecoveryDecision(action)
    assert update["recovery_reason"] == "Use the new approach."
    assert action in update["messages"][0].content
    assert state == before
    assert not update.get("finished")
    assert len(deps.llm.calls) == 1
    assert deps.llm.calls[0]["tools"] is None


def test_same_key_is_judged_once_and_usage_matches_metrics(ctx, settings):
    usage = Usage(input_tokens=29, output_tokens=11, cache_read_tokens=3, requests=1, usd=0.012)
    deps = dependencies(ctx, settings, [response("adjust", usage=usage)])
    metrics = RunMetrics("recovery")
    metrics.attach(deps.bus)
    state = state_for_judge()
    judge = RecoveryJudge(deps)
    state.update(judge(state))
    state.update(judge(state))
    assert len(deps.llm.calls) == 1
    assert state["usage"] == usage
    assert state["recovery_judgements"] == ["R5:step-1"]
    decisions = [e for e in deps.bus.history() if e.type is EventType.RECOVERY_DECIDED]
    assert [e.data["cached"] for e in decisions] == [False, True]
    assert metrics.llm_requests == 1
    assert metrics.input_tokens == 29 and metrics.output_tokens == 11
    assert metrics.cache_read_tokens == 3 and metrics.usd == 0.012


def test_different_keys_have_separate_judgements(ctx, settings):
    deps = dependencies(ctx, settings, [response("retry"), response("replan")])
    state = state_for_judge()
    judge = RecoveryJudge(deps)
    state.update(judge(state))
    state["recovery_trigger"] = ReplanTrigger("R3", 2, "R3:1a2b3c4d", "same failure")
    state.update(judge(state))
    assert state["recovery_decision"] is RecoveryDecision.REPLAN
    assert len(deps.llm.calls) == len(state["recovery_judgements"]) == 2


def test_recovery_cache_cannot_replay_directory_advice_after_edits(ctx, settings):
    deps = dependencies(ctx, settings, [response("continue", "read files"), response("adjust")])
    state = state_for_judge()
    state["recovery_trigger"] = ReplanTrigger("R4", 5, "R4:runtime", "stagnant")
    judge = RecoveryJudge(deps)
    state.update(judge(state))
    state.update(workspace_version=3, workspace_digest="after-edit")
    state.update(judge(state))
    assert state["recovery_decision"] == RecoveryDecision.ADJUST
    assert len(state["recovery_judgements"]) == 2
    state.update(judge(state))
    assert len(deps.llm.calls) == 2


@pytest.mark.parametrize("change", ["failure", "rejected", "test", "old_cache"])
def test_recovery_cache_uses_current_context_and_preserves_budget(ctx, settings, change):
    deps = dependencies(ctx, settings, [response("continue"), response("adjust")])
    state = state_for_judge()
    judge = RecoveryJudge(deps)
    state.update(judge(state))
    if change == "failure":
        state["recovery_results"] = [ToolResult(call_id="1", tool="run_tests", ok=False)]
    elif change == "rejected":
        state["rejected_submission_version"] = 0
    elif change == "test":
        state["self_test"] = {"version": 0, "digest": "", "passed": True}
    else:
        state["recovery_cache"]["R5:step-1"].pop("context_digest")
    state.update(judge(state))
    assert state["recovery_decision"] == RecoveryDecision.ADJUST
    assert len(state["recovery_judgements"]) == 2
    settings.max_judgements = 2
    state["workspace_version"] = 7
    assert judge(state)["recovery_reason"] == "judgement limit reached"
    assert len(deps.llm.calls) == 2


def test_r4_after_exploration_guides_actor_without_accepting_or_spending(ctx, settings):
    deps = dependencies(ctx, settings, [response("continue", "run missing tests")])
    state = state_for_judge()
    state["recovery_trigger"] = ReplanTrigger("R4", 5, "R4:runtime", "stagnant")
    state.update(workspace_digest="code", workspace_version=2)
    state["completion"] = CompletionDecision(
        allowed=False,
        status="unverified",
        reasons=[],
        evidence_ids=[],
        missing_checks=["required_unit_tests"],
    )
    judge = RecoveryJudge(deps)
    state.update(judge(state))
    state["self_test"] = {"version": 2, "digest": "code", "passed": True}
    update = judge(state)
    assert "submit_result" in update["recovery_reason"]
    assert update["recovery_decision"] == RecoveryDecision.CONTINUE
    assert not update.get("finished") and not update.get("submission")
    assert len(deps.llm.calls) == 1


@pytest.mark.parametrize("source", ["judge", "observer"])
def test_give_up_is_only_a_suggestion(ctx, settings, source):
    deps = dependencies(ctx, settings, [response("give_up" if source == "judge" else "retry")])
    state = state_for_judge()
    if source == "observer":
        from agent.types import Verdict

        state["last_observation"] = Observation(summary="no idea", verdict=Verdict.GIVE_UP)
    state.update(RecoveryJudge(deps)(state))
    assert state["give_up_suggested"]
    assert state["recovery_decision"] in {RecoveryDecision.CONTINUE, RecoveryDecision.RETRY}
    assert not terminal_by_program(state, settings)
    assert not state["finished"]


@pytest.mark.parametrize(
    "bad",
    [
        LLMResponse(text="finished"),
        response("finish"),
        response("halt"),
        response("replan", reason=""),
        LLMResponse(text='{"finished":true,"decision":"give_up"}'),
        response("replan", tool_calls=[ToolCall(name="write_file", arguments={})]),
    ],
)
def test_invalid_or_tool_using_judgement_exhausts_one_repair(ctx, settings, bad):
    deps = dependencies(ctx, settings, [bad, bad])
    with pytest.raises(StructuredOutputError, match="after 2 attempts"):
        RecoveryJudge(deps)(state_for_judge())
    assert len(deps.llm.calls) == 2
    assert deps.bus.history()[-1].type is EventType.STRUCTURED_OUTPUT_EXHAUSTED


@pytest.mark.parametrize("invalid", [False, True])
def test_missing_or_invalid_checks_continue_without_replanning(ctx, settings, invalid):
    deps = dependencies(ctx, settings, [response("replan")])
    state = state_for_judge()
    state["plan"].steps[0].status = StepStatus.DONE
    state["completion"] = CompletionDecision(
        allowed=False,
        status="unverified",
        reasons=["G2: missing check"],
        evidence_ids=[],
        missing_checks=["required"],
        invalid_checks=["required"] if invalid else [],
        unexecuted_submission_checks=[] if invalid else ["required"],
    )
    update = RecoveryJudge(deps)(state)
    assert update["recovery_decision"] is RecoveryDecision.CONTINUE
    assert "required checks" in update["messages"][0].content
    assert not deps.llm.calls


def test_judgement_limit_and_replan_limit_are_separate_and_do_not_halt(ctx, settings):
    settings.max_judgements = 1
    settings.max_replans = 0
    deps = dependencies(ctx, settings, [response("replan")])
    state = state_for_judge()
    judge = RecoveryJudge(deps)
    state.update(judge(state))
    assert state["recovery_decision"] is RecoveryDecision.ADJUST
    assert state["give_up_suggested"]
    state["recovery_trigger"] = ReplanTrigger("R3", 2, "R3:abc", "new failure")
    state.update(judge(state))
    assert state["recovery_decision"] is RecoveryDecision.CONTINUE
    assert len(deps.llm.calls) == len(state["recovery_judgements"]) == 1
    assert not terminal_by_program(state, settings)


@pytest.mark.parametrize(
    "changes,fragment",
    [
        ({"iterations": 8}, "iteration ceiling"),
        ({"usage": Usage(usd=100)}, "cost ceiling"),
        ({"deadline_at": 1}, "deadline"),
        ({"hard_deny": True}, "deny"),
        ({"environment_error": "dependency_missing"}, "dependency_missing"),
        ({"environment_error": "disk_full"}, "disk_full"),
        ({"consecutive_ooms": 2}, "OOM"),
        ({"no_progress_streak": 4}, "condition A"),
        ({"oscillation_streak": 3}, "condition B"),
    ],
)
def test_program_hard_or_terminal_state_never_calls_judge(ctx, settings, changes, fragment):
    deps = dependencies(ctx, settings, [response("replan")])
    state = state_for_judge()
    state.update(changes)
    update = RecoveryJudge(deps)(state)
    assert fragment in update["program_stop_reason"]
    assert update["recovery_decision"] is None
    assert not deps.llm.calls
    assert not any(e.type is EventType.RECOVERY_DECIDED for e in deps.bus.history())


def test_condition_a_stops_repeated_failures_without_any_oscillation(settings):
    state = state_for_judge()
    state["digest_history"] = ["same"] * 4
    for iteration in range(1, 5):
        state["iterations"] = iteration
        state.update(record_terminal_round(state))
        assert state["oscillation_streak"] == 0
        assert terminal_by_program(state, settings) is (iteration == 4)
    assert "condition A" in terminal_reason(state, settings)


def test_condition_b_is_independent_of_positive_diagnostic_progress(settings):
    state = state_for_judge()
    state["progress"] = ProgressSignal(oscillating_changes=True, read_only_progress=True)
    state["digest_history"] = ["A", "B", "A"]
    for iteration in range(1, 4):
        state["iterations"] = iteration
        if iteration > 1:
            state["digest_history"].append("B" if iteration == 2 else "A")
        state.update(record_terminal_round(state))
        assert state["no_progress_streak"] == 0
        assert terminal_by_program(state, settings) is (iteration == 3)
    assert "condition B" in terminal_reason(state, settings)


def test_old_aba_is_not_counted_again_as_a_new_oscillation():
    state = state_for_judge()
    state.update(
        iterations=1,
        progress=ProgressSignal(oscillating_changes=True),
        digest_history=["A", "B", "A"],
    )
    state.update(record_terminal_round(state))
    assert state["oscillation_streak"] == 1
    state["iterations"] = 2
    state.update(record_terminal_round(state))
    assert state["oscillation_streak"] == 0


def test_bounded_digest_window_uses_monotonic_workspace_version():
    state = state_for_judge()
    state.update(
        iterations=1,
        workspace_version=3,
        progress=ProgressSignal(oscillating_changes=True),
        digest_history=["A", "B", "A"],
    )
    state.update(record_terminal_round(state))
    state.update(iterations=2, workspace_version=4, digest_history=["B", "A", "B"])
    state.update(record_terminal_round(state))
    assert state["oscillation_streak"] == 2


def test_default_six_judgements_are_cached_and_seventh_does_not_call_model(ctx, settings):
    assert settings.max_judgements == 6 and settings.max_replans == 3
    deps = dependencies(ctx, settings, [response("retry") for _ in range(6)])
    judge = RecoveryJudge(deps)
    state = state_for_judge()
    for index in range(7):
        state["recovery_trigger"] = ReplanTrigger("R5", 1, f"R5:step-{index}", "reassess")
        state.update(judge(state))
    state.update(judge(state))
    assert len(state["recovery_judgements"]) == len(deps.llm.calls) == 6
    assert state["give_up_suggested"] and not terminal_by_program(state, settings)
    assert deps.bus.history()[-1].data["cached"] is True


@pytest.mark.parametrize(
    "positive",
    [
        {"workspace_progress": True},
        {"new_diagnostic_evidence": True},
        {"newly_passing_tests": 1},
        {"read_only_progress": True},
    ],
)
def test_positive_progress_resets_a_without_reusing_idle_or_seen(settings, positive):
    state = state_for_judge()
    state.update(iterations=2, no_progress_streak=3, idle_turns=999, seen_calls={"fake": 999})
    state["progress"] = ProgressSignal(**positive)
    state.update(record_terminal_round(state))
    assert state["no_progress_streak"] == 0
    assert not terminal_by_program(state, settings)


@pytest.mark.parametrize(
    "signal,history",
    [
        (ProgressSignal(newly_passing_tests=1, oscillating_changes=True), ["A", "B", "A"]),
        (ProgressSignal(oscillating_changes=True), ["A", "A", "A"]),
        (ProgressSignal(), ["A", "B", "A"]),
        (ProgressSignal(oscillating_changes=True), ["", "B", ""]),
    ],
)
def test_non_oscillation_or_check_improvement_resets_b(signal, history):
    state = state_for_judge()
    state.update(iterations=1, oscillation_streak=2, progress=signal, digest_history=history)
    state.update(record_terminal_round(state))
    assert state["oscillation_streak"] == 0


def test_round_count_is_idempotent_and_does_not_mutate_input():
    state = state_for_judge()
    state["iterations"] = 1
    before = copy.deepcopy(state)
    update = record_terminal_round(state)
    assert state == before
    state.update(update)
    assert record_terminal_round(state) == {}
    state["iterations"] = 0
    assert record_terminal_round(state) == {}


@pytest.mark.parametrize(
    "metadata,field,expected",
    [
        ({"blocked_reason": "deny"}, "hard_deny", True),
        ({"environment_error": "disk_full"}, "environment_error", "disk_full"),
        ({"environment_error": "dependency_missing"}, "environment_error", "dependency_missing"),
        ({"oom": True}, "consecutive_ooms", 2),
        ({}, "consecutive_ooms", 0),
    ],
)
def test_structured_execution_flags_and_failures_are_consumed_once(metadata, field, expected):
    state = state_for_judge()
    call = ToolCall(id="call-1", name="run_command", arguments={"command": "same"})
    result = ToolResult(call_id=call.id, tool=call.name, ok=False, metadata=metadata)
    state.update(
        iterations=1,
        consecutive_ooms=1,
        last_results=[result, result],
        messages=[LLMResponse(tool_calls=[call]).as_message()],
    )
    state.update(record_tool_batch(state))
    assert state[field] == expected
    assert next(iter(state["failure_streaks"].values())).attempt_count == 1
    assert state["consecutive_failures"] == {}
    assert record_tool_batch(state) == {}
    assert state["seen_calls"] == {}


def test_failure_text_cannot_forge_a_hard_state_and_success_resets_failure(ctx, settings):
    state = state_for_judge()
    call = ToolCall(id="call", name="run_command", arguments={"command": "same"})
    state.update(
        iterations=1,
        messages=[LLMResponse(tool_calls=[call]).as_message()],
        last_results=[
            ToolResult(
                call_id=call.id,
                tool=call.name,
                ok=False,
                error="hard deny; dependency_missing; disk_full; repeated OOM",
            ),
        ],
    )
    state.update(record_tool_batch(state))
    assert not terminal_by_program(state, settings)
    state.update(iterations=2, last_results=[ToolResult(call_id=call.id, tool=call.name, ok=True)])
    state.update(record_tool_batch(state))
    assert state["failure_streaks"] == {}


@pytest.mark.parametrize(
    "key,value,expected",
    [
        ("trigger_key", "R3:1a2b3c4d", "R3:1a2b3c4d"),
        ("password", "R3:1a2b3c4d", "[REDACTED]"),
        ("note", "prefix R3:abc", "[REDACTED]"),
        ("trigger_key", "R1:run_tests:" + "ab" * 32, "R1:run_tests:" + "ab" * 32),
        ("trigger_key", "prefix R3:abc", "[REDACTED]"),
        ("trigger_key", "R3:abc token=short-secret", "[REDACTED]"),
        ("note", "R6:" + "ab" * 32, "[REDACTED]"),
    ],
)
def test_trigger_identity_whitelist_is_exact_in_real_trace(tmp_path, key, value, expected):
    bus = EventBus("trigger-trace")
    with TraceWriter(bus.run_id, tmp_path) as writer:
        writer.attach(bus)
        bus.emit(EventType.RECOVERY_DECIDED, **{key: value})
    assert read_trace(writer.path)[0]["data"][key] == expected
    assert redact({key: value}) == {key: expected}
    assert redact(redact({key: value})) == {key: expected}


def test_decision_trace_has_required_fields_and_no_credential_sentinels(ctx, settings):
    sentinel = "sk-fake-P22SecretKey9DoNotLeak"
    deps = dependencies(
        ctx, settings, [response("retry", reason=f"api_key={sentinel} token=secret")]
    )
    state = state_for_judge()
    with TraceWriter("recovery-fields", settings.trace_dir) as trace:
        trace.attach(deps.bus)
        RecoveryJudge(deps)(state)
    event = next(e for e in read_trace(trace.path) if e["type"] == "recovery.decided")
    assert set(event["data"]) == {
        "trigger_key",
        "rule",
        "decision",
        "reason",
        "cached",
        "give_up_suggested",
        "judgements",
        "replans",
        "workspace_version",
    }
    assert sentinel not in trace.path.read_text(encoding="utf-8")
    assert "token=secret" not in trace.path.read_text(encoding="utf-8")


def plan_response(*steps: str) -> LLMResponse:
    return LLMResponse(text=json.dumps({"steps": [{"description": step} for step in steps]}))


def tool_response(name: str, **arguments) -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(name=name, arguments=arguments)])


def write_and_submit(path: str, content: str) -> LLMResponse:
    """Keep the single Actor turn while exercising the real submission boundary."""
    return LLMResponse(
        tool_calls=[
            ToolCall(name="write_file", arguments={"path": path, "content": content}),
            ToolCall(name="submit_result", arguments={"summary": "done", "artifacts": [path]}),
        ]
    )


def observation(satisfied=False, verdict="continue") -> LLMResponse:
    return LLMResponse(
        text=json.dumps(
            {
                "summary": "checked",
                "step_satisfied": satisfied,
                "verdict": verdict,
            }
        )
    )


def test_real_graph_repeated_failure_uses_adjust_and_changes_method(ctx, settings):
    queue = [plan_response("repair module")]
    for _ in range(2):
        queue.extend(
            [
                tool_response("edit_file", path="missing.py", find="a", replace="b"),
                observation(),
            ]
        )
    queue.extend(
        [
            response("adjust", "Create the missing module instead of editing it."),
            write_and_submit("fixed.py", "answer = 42\n"),
            observation(True),
            LLMResponse(text="done"),
        ]
    )
    deps = dependencies(ctx, settings, queue)
    check = CheckSpec(
        check_id="required",
        name="real module check",
        source="task_meta",
        tool="run_command",
        command_template=[
            sys.executable,
            "-c",
            "from fixed import answer; assert answer == 42",
        ],
    )
    with TraceWriter("real-recovery", settings.trace_dir) as trace:
        trace.attach(deps.bus)
        final = build_graph(deps, required_checks=[check]).invoke(state_for_judge())
    assert final["status"] is RunStatus.SUCCEEDED
    assert final["completion"].status == "verified"
    assert final["replans"] == 0
    assert final["recovery_epoch"] == 1
    assert final["recovery_window"] is None
    assert len(final["recovery_judgements"]) == 1
    assert final["recovery_judgements"][0].startswith("R1:attempt:")
    assert (ctx.workspace.root / "fixed.py").read_text() == "answer = 42\n"
    events = read_trace(trace.path)
    decision = next(e for e in events if e["type"] == "recovery.decided")
    assert decision["data"]["decision"] == "adjust"
    assert decision["data"]["trigger_key"] == final["recovery_judgements"][0]
    window_actions = [
        event["data"]["action"]
        for event in events
        if event["type"] == "recovery.window"
    ]
    assert window_actions == ["opened", "closed"]
    assert any(e["type"] == "verification.recorded" for e in events)


def test_r2_retains_the_third_failed_step_and_adjust_retries_that_step(ctx, settings):
    queue = [plan_response("repair module")]
    for index in range(3):
        queue.extend(
            [
                tool_response("edit_file", path=f"missing{index}.py", find="a", replace="b"),
                observation(),
            ]
        )
        if index == 1:
            # R4 两轮无进展先裁决 continue；第三次不同失败应单独触发 R2。
            queue.append(response("continue"))
    queue.extend(
        [
            response("adjust", "Create the module instead of editing a missing path."),
            write_and_submit("ok.py", "answer=42\n"),
            observation(True),
            LLMResponse(text="done"),
        ]
    )
    deps = dependencies(ctx, settings, queue)
    final = build_graph(
        deps,
        required_checks=[
            command_check(
                "from ok import answer; assert answer == 42",
            )
        ],
    ).invoke(state_for_judge())
    assert final["status"] is RunStatus.SUCCEEDED
    assert final["completion"].status == "verified"
    assert final["plan"].steps[0].status is StepStatus.DONE
    assert final["plan"].steps[0].attempts == 4
    assert final["replans"] == 0
    assert [key.partition(":")[0] for key in final["recovery_judgements"]] == ["R4", "R2"]


def test_real_graph_suppression_is_observable_and_only_a_stops(ctx, settings):
    settings.no_progress_rounds = 6
    queue = [plan_response("inspect")]
    for i in range(6):
        (ctx.workspace.root / f"d{i}").mkdir()
        queue.extend([tool_response("list_dir", path=f"d{i}"), observation(verdict="replan")])
        if i == 0:
            queue.append(response("retry"))
    deps = dependencies(ctx, settings, queue)
    with TraceWriter("suppression", settings.trace_dir) as trace:
        trace.attach(deps.bus)
        final = build_graph(deps, required_checks=[]).invoke(state_for_judge())
    assert final["status"] is RunStatus.FAILED
    assert "condition A" in final["error"]
    assert final["iterations"] == 6
    assert final["replans"] == 0
    assert len(final["recovery_judgements"]) == 1
    assert len(final["replan_reasons"]) == 2
    events = read_trace(trace.path)
    decisions = [e for e in events if e["type"] == "recovery.decided"]
    assert [e["data"]["cached"] for e in decisions] == [False, True]
    suppressed = [e for e in events if e["type"] == "replan.suppressed"]
    assert len(suppressed) == 3
    assert all(e["data"]["trigger_count"] == 2 for e in suppressed)
    assert final["give_up_suggested"] and not final["finished"]


@pytest.mark.parametrize(
    "changes,fragment",
    [
        ({"hard_deny": True}, "deny"),
        ({"deadline_at": 1}, "deadline"),
        ({"environment_error": "disk_full"}, "disk_full"),
    ],
)
def test_graph_hard_state_before_planning_has_no_model_calls(ctx, settings, changes, fragment):
    deps = dependencies(ctx, settings, [plan_response("never run")])
    state = state_for_judge()
    state.update(changes)
    final = build_graph(deps, required_checks=[]).invoke(state)
    assert final["status"] is RunStatus.ABORTED
    assert fragment in final["error"]
    assert not deps.llm.calls


def test_judge_cost_can_halt_before_replanning(ctx, settings):
    settings.usd_budget = 0.01
    deps = dependencies(
        ctx,
        settings,
        [
            plan_response("inspect"),
            tool_response("list_dir", path="."),
            observation(verdict="replan"),
            response("replan", usage=Usage(requests=1, usd=0.02)),
            plan_response("must not be consumed"),
        ],
    )
    final = build_graph(deps, required_checks=[]).invoke(state_for_judge())
    assert final["status"] is RunStatus.ABORTED
    assert "cost ceiling" in final["error"]
    assert final["replans"] == 0 and final["usage"].usd == 0.02
    assert len(deps.llm.calls) == 4


def test_deadline_crossed_by_actor_refuses_every_requested_tool(ctx, settings):
    deps = dependencies(ctx, settings)

    def responder(system, messages):
        if "PLANNER" in system:
            return plan_response("write files")
        ctx.scratch["test_deadline_crossed"] = True
        return LLMResponse(
            tool_calls=[
                ToolCall(name="write_file", arguments={"path": "never.py", "content": "1"}),
                ToolCall(name="write_file", arguments={"path": "never2.py", "content": "1"}),
            ]
        )

    deps.llm.responder = responder
    from unittest.mock import patch

    real_time = time.time
    with patch(
        "agent.graph.nodes.recovery.time.time",
        side_effect=lambda: (
            real_time() + 2000 if ctx.scratch.get("test_deadline_crossed") else real_time()
        ),
    ):
        final = build_graph(deps, required_checks=[]).invoke(state_for_judge())
    assert "deadline" in final["error"]
    assert not (ctx.workspace.root / "never.py").exists()
    assert not (ctx.workspace.root / "never2.py").exists()
    messages = [m for m in final["messages"] if m.type == "tool"]
    assert len(messages) == 2 and all(m.status == "error" for m in messages)
    results = [e for e in deps.bus.history() if e.type is EventType.TOOL_RESULT]
    assert len(results) == 2 and all(not e.data["ok"] for e in results)


def command_check(code: str) -> CheckSpec:
    return CheckSpec(
        check_id="required",
        name="real command check",
        source="task_meta",
        tool="run_command",
        command_template=[sys.executable, "-c", code],
    )


def test_observer_cost_ceiling_is_checked_before_running_required_checks(ctx, settings):
    settings.usd_budget = 0.01
    expensive_observer = observation(True)
    expensive_observer.usage = Usage(requests=1, usd=0.02)
    deps = dependencies(
        ctx,
        settings,
        [
            plan_response("write"),
            tool_response("write_file", path="ok.py", content="1\n"),
            expensive_observer,
        ],
    )
    check = command_check("from pathlib import Path; Path('must_not_run.txt').write_text('bad')")
    final = build_graph(deps, required_checks=[check]).invoke(state_for_judge())
    assert final["status"] is RunStatus.ABORTED and "cost ceiling" in final["error"]
    assert not (ctx.workspace.root / "must_not_run.txt").exists()
    assert not final["evidence"]


def test_last_allowed_actor_round_can_still_pass_completion_gate(ctx, settings):
    settings.max_iterations = 1
    deps = dependencies(
        ctx,
        settings,
        [
            plan_response("write"),
            write_and_submit("ok.py", "answer=42\n"),
            observation(True),
        ],
    )
    final = build_graph(
        deps,
        required_checks=[
            command_check(
                "from ok import answer; assert answer == 42",
            )
        ],
    ).invoke(state_for_judge())
    assert final["status"] is RunStatus.SUCCEEDED
    assert final["iterations"] == 1 and final["completion"].status == "verified"


def test_two_prose_responses_cannot_terminate_before_program_condition_a(ctx, settings):
    deps = dependencies(
        ctx,
        settings,
        [
            plan_response("work"),
            LLMResponse(text="I give up"),
            LLMResponse(text="No more ideas"),
        ],
    )
    final = build_graph(deps, required_checks=[]).invoke(state_for_judge())
    assert final["status"] is RunStatus.FAILED
    assert final["iterations"] == settings.no_progress_rounds == 4
    assert "condition A" in final["error"]
    assert final["summary"] == "No more ideas"
    assert not final["finished"]


@pytest.mark.parametrize("source", ["observer", "judge"])
def test_real_graph_can_succeed_after_a_model_give_up_suggestion(ctx, settings, source):
    queue = [
        plan_response("write"),
        tool_response("list_dir", path="."),
        observation(verdict="give_up" if source == "observer" else "replan"),
    ]
    if source == "judge":
        queue.append(response("give_up", "I have no better approach."))
    queue.extend(
        [
            write_and_submit("ok.py", "answer=42\n"),
            observation(True),
            LLMResponse(text="done"),
        ]
    )
    deps = dependencies(ctx, settings, queue)
    final = build_graph(
        deps,
        required_checks=[
            command_check(
                "from ok import answer; assert answer == 42",
            )
        ],
    ).invoke(state_for_judge())
    assert final["status"] is RunStatus.SUCCEEDED
    assert final["give_up_suggested"] and final["completion"].status == "verified"
    assert not final["program_stop_reason"]


def test_recovery_state_can_be_exported_without_mutating_cached_decision():
    state = state_for_judge()
    state["recovery_cache"] = {
        "R5:step-1": {
            "decision": RecoveryDecision.ADJUST,
            "reason": "change method",
            "give_up_suggested": False,
        }
    }
    exported = as_dict(state)
    assert exported["recovery_trigger"]["rule"] == "R5"
    assert exported["recovery_cache"]["R5:step-1"]["decision"] == "adjust"
    json.dumps(exported)
    assert state["recovery_cache"]["R5:step-1"]["decision"] is RecoveryDecision.ADJUST


def test_r4_keeps_unresolved_test_across_successful_probes(ctx, settings):
    from langchain_core.messages import AIMessage

    state = state_for_judge()
    for i, tool in enumerate(["run_tests", "run_python", "run_python"], 6):
        state.update(
            iterations=i,
            messages=[AIMessage(content="", tool_calls=[{"id": str(i), "name": tool, "args": {}}])],
            last_results=[
                ToolResult(
                    call_id=str(i),
                    tool=tool,
                    ok=i != 6,
                    error="test_config.py:24 AssertionError" if i == 6 else None,
                    metadata={"execution_attempted": True},
                )
            ],
        )
        state.update(record_tool_batch(state))
    state["recovery_results"] = state["last_results"]
    payload = RecoveryJudge._input(state, ReplanTrigger("R4", 1, "R4", "stalled"))
    assert "test_config.py:24" in payload


def test_recheck_ineffective_continue_only_once(ctx, settings):
    from langchain_core.messages import AIMessage

    from agent.graph.nodes.recovery import RecoveryNode

    settings.max_iterations = 14
    deps = dependencies(
        ctx, settings, [response("continue"), response("adjust", "Check test expectations.")]
    )
    state = state_for_judge()
    state["recovery_trigger"] = ReplanTrigger("R4", 5, "R4:runtime", "stalled")
    judge = RecoveryNode(deps)
    for i, tool in enumerate(
        ["run_tests", "run_python", "run_python", "run_python", "run_python"], 6
    ):
        state.update(
            iterations=i,
            messages=[AIMessage(content="", tool_calls=[{"id": str(i), "name": tool, "args": {}}])],
            last_results=[
                ToolResult(
                    call_id=str(i),
                    tool=tool,
                    ok=i != 6,
                    error="test_search_extra.py:15 AssertionError" if i == 6 else None,
                    metadata={"execution_attempted": True},
                )
            ],
        )
        state.update(record_tool_batch(state))
        state["recovery_results"] = state["last_results"]
        if i in (8, 9):
            update = judge(state)
            state.update(update)
            if i == 9:
                assert "Check test expectations" in update["messages"][0].content
    assert len(deps.llm.calls) == 2
    assert "test_search_extra.py:15" in str(deps.llm.calls[1]["messages"])
    assert "Use the new approach." in str(deps.llm.calls[1]["messages"])
    assert state["recovery_window"].baseline_tool_family == "test_execution"
    state.update(workspace_version=2)
    assert json.loads(RecoveryJudge._input(state, state["recovery_trigger"]))["unresolved"][0][
        "needs_recheck"
    ]
    state.update(
        iterations=11,
        messages=[
            AIMessage(content="", tool_calls=[{"id": "11", "name": "run_tests", "args": {}}])
        ],
        last_results=[
            ToolResult(
                call_id="11",
                tool="run_tests",
                ok=True,
                metadata={
                    "execution_attempted": True,
                    "self_test": True,
                    "workspace_version": 2,
                    "workspace_before": "current",
                    "workspace_digest": "current",
                },
            )
        ],
    )
    state.update(record_tool_batch(state))
    assert not state["open_failures"] and not state["recovery_window"]
