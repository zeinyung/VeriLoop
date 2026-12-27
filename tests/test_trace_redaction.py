"""P1-6 四路脱敏、真实验证/完成事件及观测不影响执行的验收。"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.approval import approval, prepare_approvals
from agent.graph.nodes.common import ModelNode
from agent.graph.state import initial_state
from agent.graph.verification import CheckSpec, CompletionGate, run_check
from agent.llm.scripted import ScriptedClient
from agent.observability.events import Event, EventBus, EventType
from agent.observability.metrics import RunMetrics
from agent.observability.tracing import MAX_TRACE_VALUE, Tracer, TraceWriter, read_trace, redact
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.tools.shell import _execute_result
from agent.types import Plan, RunStatus, Step, StepStatus, ToolCall

API_KEY = "sk-fake-P16SecretKey9DoNotLeak"
TOKEN = "ghp_FakeP16AccessToken9DoNotLeak"
BEARER = "FakeP16BearerCredential9DoNotLeak"


@pytest.mark.parametrize(
    "payload",
    [
        {"arguments": {"api_key": API_KEY, "nested": [{"token": TOKEN}]}},
        {"command": f"python -c \"print('{API_KEY}')\""},
        {"stdout": TOKEN, "stderr": f"Authorization: Bearer {BEARER}"},
        {"error": f"request failed: {API_KEY}, Bearer {BEARER}"},
    ],
    ids=["arguments", "command", "stdout-stderr", "error"],
)
def test_four_output_paths_have_no_sentinels_in_history_subscribers_or_trace(
    tmp_path: Path,
    payload: dict[str, object],
) -> None:
    bus = EventBus("redaction")
    received: list[Event] = []
    bus.subscribe(received.append)
    original = copy.deepcopy(payload)
    with TraceWriter(bus.run_id, tmp_path) as trace:
        trace.attach(bus)
        event = bus.emit(EventType.WARNING, **payload)
    observed = json.dumps([item.model_dump(mode="json") for item in received])
    observed += json.dumps([item.model_dump(mode="json") for item in bus.history()])
    observed += trace.path.read_text(encoding="utf-8") + event.line()
    assert all(secret not in observed for secret in (API_KEY, TOKEN, BEARER))
    assert "[REDACTED]" in observed
    assert payload == original
    assert received == bus.history() == [event]


@pytest.mark.parametrize(
    "key", ["api_key", "apiKey", "access_token", "client_secret", "password", "Authorization"]
)
def test_sensitive_keys_hide_even_unrecognizable_short_values(key: str) -> None:
    assert redact({key: "short-private-value"}) == {key: "[REDACTED]"}


@pytest.mark.parametrize(
    "value",
    [
        API_KEY,
        TOKEN,
        "AKIA0123456789ABCDEF",
        f"Bearer {BEARER}",
        "aZ7bY6cX5dW4eV3fU2gT1hS0iR9jQ8kP7lO6mN5",
        "0123456789abcdef" * 4,
        'password="two private words"',
        "token=short-private-value",
    ],
)
def test_value_patterns_are_redacted_and_idempotent(value: str) -> None:
    output = redact(value)
    assert "[REDACTED]" in output
    assert value not in output
    assert redact(output) == output


def test_trace_metadata_digests_metrics_and_long_value_length_remain_useful() -> None:
    digest = "0123456789abcdef" * 4
    payload = {
        "output_digest": digest,
        "files_digest": digest,
        "workspace_digest": digest,
        "snapshot_digest": digest,
        "input_tokens": 51,
        "output_tokens": 9,
        "cache_read_tokens": 4,
        "exit_code": 1,
        "text": "x" * (MAX_TRACE_VALUE + 500),
    }
    output = redact(payload)
    assert all(output[name] == digest for name in payload if name.endswith("digest"))
    assert output["input_tokens"] == 51
    assert output["output_tokens"] == 9
    assert output["cache_read_tokens"] == 4
    assert output["exit_code"] == 1
    assert len(output["text"]) <= MAX_TRACE_VALUE
    assert f"length={MAX_TRACE_VALUE + 500}" in output["text"]
    assert redact(output) == output


def test_direct_event_serialization_and_trace_writer_cannot_bypass_redaction(
    tmp_path: Path,
) -> None:
    event = Event(type=EventType.WARNING, run_id="direct", data={"error": TOKEN})
    with TraceWriter("direct", tmp_path) as trace:
        trace.write(event)
    assert TOKEN not in event.line()
    assert TOKEN not in trace.path.read_text(encoding="utf-8")
    assert event.data["error"] == TOKEN  # 只改观测副本，不覆盖调用方持有的对象。


def test_span_attributes_and_errors_use_the_same_redactor() -> None:
    tracer = Tracer("span")
    with (
        pytest.raises(RuntimeError, match="request failed"),
        tracer.span("operation", password="short-private-value"),
    ):
        raise RuntimeError(f"request failed: {TOKEN}")
    text = json.dumps(tracer.timeline())
    assert TOKEN not in text and "short-private-value" not in text
    assert tracer.slowest()[0]["status"] == "error"


def test_bus_redaction_keeps_metric_numbers_and_replay_working() -> None:
    bus = EventBus("metrics")
    metrics = RunMetrics("metrics")
    metrics.attach(bus)
    bus.emit(EventType.LLM_CALL, input_tokens=51, output_tokens=9, cache_read_tokens=4)
    replay: list[Event] = []
    unsubscribe = bus.subscribe(replay.append, replay=True)
    unsubscribe()
    assert len(replay) == 1
    assert (metrics.input_tokens, metrics.output_tokens, metrics.cache_read_tokens) == (51, 9, 4)


def test_tool_execution_keeps_original_arguments_while_trace_is_redacted(ctx: ToolContext) -> None:
    bus = EventBus(ctx.run_id)
    # fake LLM 不参与实际工具执行；工具仍经标准 ToolNode 写真实工作区文件。
    nodes = Nodes(
        Deps(
            settings=ctx.settings,
            llm=ScriptedClient.demo(),
            registry=registry,
            ctx=ctx,
            bus=bus,
            tool_names=["write_file"],
        )
    )
    state = initial_state(ctx.run_id, "write payload")
    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "write-secret",
                    "name": "write_file",
                    "args": {"path": "payload.txt", "content": API_KEY},
                }
            ],
        )
    ]
    with TraceWriter(ctx.run_id, ctx.settings.trace_dir) as trace:
        trace.attach(bus)
        result = nodes.tools(state)
    assert result["last_results"][0].ok
    assert ctx.workspace.read("payload.txt") == API_KEY
    assert state["messages"][-1].tool_calls[0]["args"]["content"] == API_KEY
    assert API_KEY not in trace.path.read_text(encoding="utf-8")
    record = next(event.data for event in bus.history() if event.type is EventType.TOOL_RESULT)
    assert record["tool_call_id"] == record["call_id"] == "write-secret"
    assert record["exit_code"] is None and record["evidence_id"] is None


def test_real_failing_pytest_emits_one_complete_verification_event_without_raw_output(
    ctx: ToolContext,
) -> None:
    ctx.events = EventBus(ctx.run_id)
    ctx.workspace.write("test_failure.py", f"def test_failure():\n    assert False, {API_KEY!r}\n")
    spec = CheckSpec(
        check_id="required_tests",
        name="Failure trace",
        tool="run_tests",
        source="repo_config",
        command_template=[sys.executable, "-m", "pytest", "-q", "test_failure.py"],
    )
    with TraceWriter(ctx.run_id, ctx.settings.trace_dir) as trace:
        trace.attach(ctx.events)
        result = run_check(spec, ctx, workspace_version=3, files_digest="a" * 64)
    events = ctx.events.history()
    assert [event.type for event in events] == [
        EventType.SANDBOX_EXEC, EventType.VERIFICATION_RECORDED,
    ]
    assert events[0].data["exit_code"] == 1
    assert events[0].data["backend"] == "local"
    data = events[1].data
    required = {
        "check_id",
        "status",
        "exit_code",
        "failure_signature",
        "output_digest",
        "files_digest",
        "isolation",
        "workspace_version",
        "duration_ms",
        "agent_initiated",
    }
    assert required <= data.keys()
    assert data["exit_code"] == result.exit_code == 1
    assert data["status"] == "failed"
    assert data["failed_tests"] == ["test_failure.py::test_failure"]
    assert data["evidence_id"] == result.id
    assert data["workspace_version"] == 3 and data["files_digest"] == "a" * 64
    assert data["output_digest"] == result.output_digest and len(data["output_digest"]) == 64
    assert data["agent_initiated"] is False
    assert "stdout" not in data and "stderr" not in data
    assert API_KEY in ctx.scratch["check_outputs"][result.id].stdout
    assert API_KEY not in trace.path.read_text(encoding="utf-8")


@pytest.mark.parametrize("status", ["verified", "executed_only", "unverified"])
@pytest.mark.parametrize("submitted", [False, True])
def test_real_gate_emits_each_completion_level_with_submission_rules(
    ctx: ToolContext,
    status: str,
    submitted: bool,
) -> None:
    ctx.events = EventBus(ctx.run_id)
    checks = [
        CheckSpec(
            check_id=f"check_{index}",
            name=f"Check {index}",
            source="task_meta",
            tool="run_command",
            command_template=[sys.executable, "-c", f"raise SystemExit({code})"],
        )
        for index, code in enumerate(
            [0] if status == "verified" else [0, 1] if status == "executed_only" else [1]
        )
    ]
    gate = CompletionGate(ctx, checks)
    state = initial_state(ctx.run_id, "check completion")
    if submitted:
        request = ToolCall(name="submit_result", arguments={"summary": "check completion"})
        assert registry.invoke(request, ctx).ok
    state["plan"] = Plan(goal="check", steps=[Step(description="check", status=StepStatus.DONE)])
    with TraceWriter(ctx.run_id, ctx.settings.trace_dir) as trace:
        trace.attach(ctx.events)
        output = gate.evaluate(state, execute=True, final=True)
    events = ctx.events.history()
    completions = [event for event in events if event.type is EventType.COMPLETION_DECIDED]
    assert len(completions) == 1
    data = completions[0].data
    assert {
        "status",
        "allowed",
        "rules",
        "missing_checks",
        "invalid_checks",
        "planner_only_checks",
        "evidence_ids",
        "workspace_version",
    } <= data.keys()
    expected = "unverified" if status == "verified" and not submitted else status
    assert data["status"] == output["completion"].status == expected
    assert data["allowed"] is (submitted and status == "verified")
    rules = [] if status == "verified" else ["G2", "G4", "G5"]
    assert data["rules"] == (rules if submitted else [*rules, "G6"])
    assert data["missing_checks"] == output["completion"].missing_checks
    assert data["evidence_ids"] == output["completion"].evidence_ids
    assert data["workspace_version"] == output["workspace_version"]
    assert output["status"] is (RunStatus.SUCCEEDED if expected == "verified" else RunStatus.FAILED)
    assert not any(event.type is EventType.OBSERVATION for event in events)
    assert read_trace(trace.path)[-1]["type"] == "completion.decided"


def test_completion_trace_shows_stale_evidence_after_real_workspace_change(
    ctx: ToolContext,
) -> None:
    ctx.events = EventBus(ctx.run_id)
    spec = CheckSpec(
        check_id="required",
        name="Required",
        source="task_meta",
        tool="run_command",
        command_template=[sys.executable, "-c", "pass"],
    )
    gate = CompletionGate(ctx, [spec])
    state = initial_state(ctx.run_id, "freshness")
    state["plan"] = Plan(goal="check", steps=[Step(description="check", status=StepStatus.DONE)])
    first = gate.evaluate(state, execute=True)
    state.update(first)
    original_version = first["workspace_version"]
    ctx.workspace.write("changed.py", "value = 1\n")
    second = gate.evaluate(state, final=True)
    record = [
        event.data for event in ctx.events.history() if event.type is EventType.COMPLETION_DECIDED
    ][-1]
    assert record["workspace_version"] > original_version
    assert record["allowed"] is False
    assert record["missing_checks"] == ["required"]
    assert len(record["stale_evidence"]) == 1
    assert record["stale_evidence"][0]["check_id"] == "required"
    assert record["stale_evidence"][0]["evidence_id"] == first["evidence"][0].id
    assert second["completion"].status == "unverified"


def test_fake_approval_trace_records_risk_request_and_resolution(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus = EventBus(ctx.run_id)
    deps = Deps(
        settings=ctx.settings, llm=ScriptedClient.demo(), registry=registry,
        ctx=ctx, bus=bus,
    )
    state = initial_state(ctx.run_id, "approval audit")
    state["messages"] = [AIMessage(content="", tool_calls=[{
        "id": "audit-approval", "name": "write_file",
        "args": {"path": "requirements.txt", "content": API_KEY},
    }])]
    state["approval_deadline_at"] = 2_000_000_000.0
    requests: list[dict[str, object]] = []

    def fake_interrupt(payload: dict[str, object]) -> dict[str, object]:
        requests.append(payload)
        return {"approved": False, "reason": "reviewer denied"}

    monkeypatch.setattr("agent.graph.nodes.approval.interrupt", fake_interrupt)
    with TraceWriter(ctx.run_id, ctx.settings.trace_dir) as trace:
        trace.attach(bus)
        state["approval_batch"] = prepare_approvals(
            state["messages"][-1], deps, state["approval_deadline_at"]
        )
        outcome = approval(state, deps)
    records = read_trace(trace.path)
    assert [record["type"] for record in records] == [
        "risk.decision", "approval.requested", "approval.resolved",
    ]
    assert all(record["data"]["call_id"] == "audit-approval" for record in records)
    assert records[0]["data"]["level"] == "approve"
    assert records[2]["data"]["decision"] == "denied"
    assert outcome["approval_refusals"] == {"audit-approval": "reviewer denied"}
    assert requests[0]["args"]["content"] == API_KEY
    assert API_KEY not in trace.path.read_text(encoding="utf-8")
    assert not ctx.workspace.exists("requirements.txt")


def test_real_sandbox_execution_and_fake_model_budget_events(
    ctx: ToolContext,
) -> None:
    bus = EventBus(ctx.run_id)
    ctx.events = bus
    deps = Deps(
        settings=ctx.settings, llm=ScriptedClient(), registry=registry,
        ctx=ctx, bus=bus,
    )
    with TraceWriter(ctx.run_id, ctx.settings.trace_dir) as trace:
        trace.attach(bus)
        execution = _execute_result([sys.executable, "-c", "raise SystemExit(7)"], ctx, 10)
        ModelNode(deps)._call(system="short system", user="short input", label="audit")
    records = read_trace(trace.path)
    assert [record["type"] for record in records] == [
        "sandbox.exec", "context.budget", "llm.call",
    ]
    assert records[0]["data"]["exit_code"] == execution.exit_code == 7
    assert records[0]["data"]["timed_out"] is False
    assert records[0]["data"]["oom"] is False
    assert records[0]["data"]["duration_ms"] >= 0
    assert records[1]["data"]["phase"] == "audit"
    assert records[1]["data"]["used"] <= records[1]["data"]["available"]


def test_failed_run_trace_reconstructs_step_check_risk_and_approval(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx.workspace.write("test_audit.py", "def test_audit():\n    assert False\n")
    bus = EventBus(ctx.run_id)
    ctx.events = bus
    deps = Deps(
        settings=ctx.settings, llm=ScriptedClient(), registry=registry,
        ctx=ctx, bus=bus,
    )
    approval_state = initial_state(ctx.run_id, "trace failed run")
    approval_state["messages"] = [AIMessage(content="", tool_calls=[{
        "id": "approval-1", "name": "write_file",
        "args": {"path": "requirements.txt", "content": API_KEY},
    }])]
    monkeypatch.setattr(
        "agent.graph.nodes.approval.interrupt",
        lambda payload: {"approved": False, "reason": "reviewer denied"},
    )  # fake reviewer; the check below runs real pytest.
    gate_state = initial_state(ctx.run_id, "trace failed run")
    gate_state["plan"] = Plan(
        goal="audit", steps=[Step(description="run check", status=StepStatus.DONE)],
    )
    spec = CheckSpec(
        check_id="required", name="Required", source="task_meta", tool="run_tests",
        command_template=[sys.executable, "-m", "pytest", "-q", "test_audit.py"],
    )
    with TraceWriter(ctx.run_id, ctx.settings.trace_dir) as trace:
        trace.attach(bus)
        bus.emit(EventType.STEP_STARTED, step_id="step-1", description="run check")
        approval_state["approval_batch"] = prepare_approvals(
            approval_state["messages"][-1], deps, 2_000_000_000.0
        )
        approval(approval_state, deps)
        outcome = CompletionGate(ctx, [spec]).evaluate(gate_state, execute=True, final=True)
    events = read_trace(trace.path)
    event_types = [event["type"] for event in events]
    assert event_types[:4] == [
        "step.started", "risk.decision", "approval.requested", "approval.resolved",
    ]
    assert event_types[4:-2] and set(event_types[4:-2]) == {"sandbox.exec"}
    assert event_types[-2:] == ["verification.recorded", "completion.decided"]
    assert events[0]["data"]["step_id"] == "step-1"
    assert events[3]["data"]["decision"] == "denied"
    assert any(event["data"]["exit_code"] == 1 for event in events[4:-2])
    failed_tests = events[-2]["data"]["failed_tests"]
    assert len(failed_tests) == 1
    assert failed_tests[0].rsplit("/", 1)[-1] == "test_audit.py::test_audit"
    assert events[-1]["data"]["status"] == outcome["completion"].status == "unverified"
    assert events[-1]["data"]["stale_evidence"] == []
    assert API_KEY not in trace.path.read_text(encoding="utf-8")
