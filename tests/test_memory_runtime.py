"""MEM-WRITE-007：运行事件、pending 与完成门生命周期接线。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent.config import Settings
from agent.graph.state import initial_state
from agent.graph.verification import CompletionDecision, CompletionGate
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.memory.backend import MemoryBackend
from agent.memory.governance import MemoryGovernance
from agent.memory.runtime import MemoryRuntime
from agent.observability.events import EventBus, EventType
from agent.tools.registry import ToolContext
from agent.types import RunStatus, Usage


def _candidate_output(
    *,
    evidence_id: str = "tool:call-1",
    kind: str = "lesson",
    **fields: object,
) -> str:
    candidate = {
        "kind": kind,
        "statement": "Use PYTHONPATH when pytest cannot import the local package.",
        "problem_signature": "pytest-import-error",
        "action": "set PYTHONPATH",
        "outcome": "test collection succeeds",
        "environment": {"platform": "windows"},
        "evidence_event_ids": [evidence_id],
        **fields,
    }
    return json.dumps({"candidates": [candidate]})


def _runtime(
    ctx: ToolContext,
    responses: list[LLMResponse],
) -> tuple[MemoryRuntime, ScriptedClient, EventBus]:
    bus = EventBus(ctx.run_id)
    ctx.events = bus
    ctx.memory_project = "project-a"
    client = ScriptedClient(queue=responses)
    runtime = MemoryRuntime(client, MemoryGovernance(_backend(ctx)), ctx, bus)
    return runtime, client, bus


def _backend(ctx: ToolContext) -> MemoryBackend:
    assert ctx.memory is not None
    return ctx.memory


def _tool_event(bus: EventBus, *, call_id: str = "call-1", ok: bool = True) -> None:
    bus.emit(
        EventType.TOOL_RESULT,
        call_id=call_id,
        tool_call_id=call_id,
        tool="run_command",
        ok=ok,
        exit_code=0 if ok else 1,
        evidence_id="evidence-1",
        preview="pytest collection succeeded" if ok else "package import failed",
    )


class _MemoryAwareDemoClient:
    """既保留 demo 主循环，又按实际事件内容返回一次记忆候选。"""

    def __init__(self) -> None:
        self.delegate = ScriptedClient.demo()

    def complete(self, **kwargs: Any) -> LLMResponse:
        return self.delegate.complete(**kwargs)

    def complete_structured(self, **kwargs: Any) -> LLMResponse:
        if kwargs["schema_name"] != "memory_extraction_v1":
            return self.delegate.complete_structured(**kwargs)
        payload = json.loads(kwargs["messages"][0].content)
        event = next(
            (
                item
                for item in payload["events"]
                if item["payload"].get("tool") == "run_python"
            ),
            None,
        )
        if event is None:
            return LLMResponse(text='{"candidates":[]}')
        return LLMResponse(
            text=_candidate_output(evidence_id=event["event_id"]),
            usage=Usage(requests=1),
        )


def test_runtime_writes_pending_and_checkpoint_cursor_skips_replay(
    ctx: ToolContext,
) -> None:
    runtime, client, bus = _runtime(
        ctx,
        [LLMResponse(text=_candidate_output(), usage=Usage(requests=1, input_tokens=9))],
    )
    _tool_event(bus)

    first = runtime.process([])
    replay = runtime.process(list(first.processed_event_ids))

    assert first.batch_id
    assert first.usage.input_tokens == 9
    assert first.writes[0].gate.decision == "admit"
    assert replay.writes == ()
    assert len(client.calls) == 1
    pending = MemoryGovernance(_backend(ctx)).pending_for_run(
        run_id=ctx.run_id,
        scope={"project": "project-a"},
    )
    assert [record.id for record in pending] == [first.writes[0].memory_id]
    assert pending[0].metadata["evidence_event_ids"] == ["tool:call-1"]
    assert MemoryGovernance(_backend(ctx)).recall(
        "PYTHONPATH pytest import",
        scope={"project": "project-a"},
    ) == []


def test_runtime_backend_idempotency_recovers_when_checkpoint_missed(
    ctx: ToolContext,
) -> None:
    first, _, bus = _runtime(ctx, [LLMResponse(text=_candidate_output())])
    _tool_event(bus)
    initial = first.process([])
    recovered = MemoryRuntime(
        ScriptedClient(queue=[LLMResponse(text=_candidate_output())]),
        MemoryGovernance(_backend(ctx)),
        ctx,
        bus,
    ).process([])

    assert recovered.writes[0].gate.decision == "duplicate"
    assert recovered.writes[0].memory_id == initial.writes[0].memory_id
    assert _backend(ctx).stats()["count"] == 1


def test_runtime_unknown_evidence_is_rejected_without_persistence(
    ctx: ToolContext,
) -> None:
    runtime, _, bus = _runtime(
        ctx,
        [LLMResponse(text=_candidate_output(evidence_id="invented-event"))],
    )
    _tool_event(bus)

    result = runtime.process([])

    assert result.writes[0].gate.decision == "reject"
    assert result.writes[0].gate.reasons == ("unknown_evidence_id",)
    assert _backend(ctx).stats()["count"] == 0
    decided = [e for e in bus.history() if e.type is EventType.MEMORY_GATE_DECIDED]
    assert decided[-1].data["decision"] == "reject"


def test_runtime_review_is_audited_but_not_recalled(ctx: ToolContext) -> None:
    runtime, _, bus = _runtime(
        ctx,
        [
            LLMResponse(
                text=_candidate_output(
                    kind="decision",
                    statement="Use PostgreSQL as the primary database.",
                )
            )
        ],
    )
    _tool_event(bus)

    result = runtime.process([])

    assert result.writes[0].gate.decision == "review"
    assert _backend(ctx).stats()["count"] == 0
    reviews = [e for e in bus.history() if e.type is EventType.MEMORY_REVIEW_REQUIRED]
    assert reviews[-1].data["reasons"] == ["key_required"]


def test_extraction_exhaustion_consumes_batch_without_changing_task_state(
    ctx: ToolContext,
) -> None:
    runtime, client, bus = _runtime(
        ctx,
        [LLMResponse(text="not-json"), LLMResponse(text='{"candidates":"bad"}')],
    )
    _tool_event(bus)

    result = runtime.process([])

    assert result.exhausted
    assert result.writes == ()
    assert result.processed_event_ids == ("tool:call-1",)
    assert len(client.calls) == 2
    assert _backend(ctx).stats()["count"] == 0


@pytest.mark.parametrize(
    ("allowed", "expected_status"),
    [(True, "active"), (False, "rejected")],
)
def test_completion_gate_settles_automatic_candidates(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    allowed: bool,
    expected_status: str,
) -> None:
    runtime, _, bus = _runtime(ctx, [LLMResponse(text=_candidate_output())])
    _tool_event(bus)
    gate = CompletionGate(ctx, [], memory_runtime=runtime)
    decision = CompletionDecision(
        allowed=allowed,
        status="verified" if allowed else "unverified",
        reasons=[] if allowed else ["G1: verification failed"],
        evidence_ids=["trusted-check"] if allowed else [],
    )
    monkeypatch.setattr(gate, "decide", lambda _state: decision)

    update = gate.evaluate(initial_state(ctx.run_id, "task"), final=not allowed)

    records = _backend(ctx).list(
        scope={"project": "project-a"},
        statuses=[expected_status],
    )
    assert len(records) == 1
    assert records[0].metadata["status"] == expected_status
    assert update["memory_event_ids"]
    if allowed:
        assert update["status"] is RunStatus.SUCCEEDED
        assert records[0].metadata["evidence_ids"] == ["trusted-check"]
    else:
        assert update["status"] is RunStatus.FAILED


def test_pending_candidate_survives_pause_and_replay_then_activates_once(
    ctx: ToolContext,
) -> None:
    runtime, _, bus = _runtime(ctx, [LLMResponse(text=_candidate_output())])
    _tool_event(bus)
    paused = runtime.process([])
    governed = MemoryGovernance(_backend(ctx))
    memory_id = paused.writes[0].memory_id
    assert memory_id is not None
    assert [record.id for record in governed.pending_for_run(
        run_id=ctx.run_id,
        scope={"project": "project-a"},
    )] == [memory_id]

    resumed = MemoryRuntime(
        ScriptedClient(queue=[LLMResponse(text=_candidate_output())]),
        governed,
        ctx,
        bus,
    ).process([])
    assert resumed.writes[0].memory_id == memory_id
    assert governed.activate(memory_id, evidence_ids=["trusted-check"])
    assert _backend(ctx).stats()["count"] == 1
    assert _backend(ctx).list(statuses=["active"])[0].id == memory_id


def test_keyed_candidate_activation_supersedes_previous_value(ctx: ToolContext) -> None:
    governed = MemoryGovernance(_backend(ctx))
    previous_id = governed.add(
        "Keep test output concise by default.",
        kind="preference",
        scope={"project": "project-a"},
        source="user",
        subject="preference.testing.output_verbosity",
    )
    runtime, _, bus = _runtime(
        ctx,
        [
            LLMResponse(
                text=_candidate_output(
                    kind="preference",
                    statement="Show verbose test output while diagnosing failures.",
                    target="testing",
                    attribute="output_verbosity",
                    value="verbose",
                )
            )
        ],
    )
    _tool_event(bus)

    result = runtime.process([])
    candidate_id = result.writes[0].memory_id

    assert candidate_id is not None
    assert result.writes[0].gate.decision == "supersede_pending"
    assert governed.activate(candidate_id, evidence_ids=["trusted-check"])
    assert [
        record.id
        for record in _backend(ctx).list(
            scope={"project": "project-a"},
            statuses=["active"],
        )
    ] == [candidate_id]
    assert [
        record.id
        for record in _backend(ctx).list(
            scope={"project": "project-a"},
            statuses=["superseded"],
        )
    ] == [previous_id]


def test_agent_graph_extracts_and_activates_candidate_without_remember_tool(
    settings: Settings,
    memory: MemoryBackend,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "test_required.py").write_text(
        "def test_fizzbuzz():\n"
        "    from solution import fizzbuzz\n"
        "    assert fizzbuzz(15) == 'FizzBuzz'\n",
        encoding="utf-8",
    )
    result = Agent(
        settings=settings.model_copy(update={"max_iterations": 12}),
        llm=_MemoryAwareDemoClient(),
        memory=memory,
        trace=False,
    ).run(
        "create and verify a fizzbuzz helper",
        run_id="runtime-integration",
        workspace=workspace,
        project="project-a",
    )

    assert result.status is RunStatus.SUCCEEDED
    active = memory.list(scope={"project": "project-a"}, statuses=["active"])
    assert len(active) == 1
    assert active[0].metadata["run_id"] == "runtime-integration"
    assert memory.list(scope={"project": "project-a"}, statuses=["pending"]) == []
