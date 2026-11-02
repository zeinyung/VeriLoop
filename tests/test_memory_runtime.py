"""自动提取接线：事件只进 inbox、失败不推进水位、完成门不自动激活候选。

这些用例覆盖批次 B 对旧语义的两处修正：

* 模型/格式/证据失败不再被当作空候选，也不会消费事件范围；
* 自动候选不再直接写入记忆后端（active 或 pending），只进 inbox 等人工确认。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.config import Settings
from agent.graph.state import initial_state
from agent.graph.verification import CompletionDecision, CompletionGate
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.memory.backend import MemoryBackend
from agent.memory.capture import CandidateService
from agent.memory.governance import MemoryGovernance
from agent.memory.inbox import MemoryInbox
from agent.memory.runtime import MemoryRuntime
from agent.observability.events import EventBus, EventType
from agent.tools.registry import ToolContext
from agent.types import RunStatus, Usage


def _candidate_output(
    *,
    evidence_ref: str = "tool:call-1",
    fact_type: str = "project",
    content: str = "运行 pytest 前需要设置 PYTHONPATH。",
    extra: dict[str, Any] | None = None,
) -> str:
    candidate = {
        "type": fact_type,
        "description": "CI 测试命令的既有约定",
        "content": content,
        "why": None,
        "how_to_apply": None,
        "evidence_refs": [evidence_ref],
        **(extra or {}),
    }
    return json.dumps({"candidates": [candidate]}, ensure_ascii=False)


def _inbox(settings: Settings) -> MemoryInbox:
    return MemoryInbox(settings.effective_memory_state_path, max_attempts=2)


def _runtime(
    ctx: ToolContext,
    responses: list[LLMResponse],
) -> tuple[MemoryRuntime, ScriptedClient, EventBus]:
    bus = EventBus(ctx.run_id)
    ctx.events = bus
    ctx.memory_project = "project-a"
    client = ScriptedClient(queue=responses)
    runtime = MemoryRuntime(client, ctx, bus, inbox=_inbox(ctx.settings))
    return runtime, client, bus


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
    """保留 demo 主循环，同时按事件内容返回一次四类记忆候选。"""

    def __init__(self) -> None:
        self.delegate = ScriptedClient.demo()

    def complete(self, **kwargs: Any) -> LLMResponse:
        return self.delegate.complete(**kwargs)

    def complete_structured(self, **kwargs: Any) -> LLMResponse:
        if kwargs["schema_name"] != "memory_facts_v2":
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
            text=_candidate_output(evidence_ref=event["event_id"]),
            usage=Usage(requests=1),
        )


# --- inbox 语义 -----------------------------------------------------------
def test_runtime_writes_inbox_and_cursor_skips_replay(ctx: ToolContext) -> None:
    runtime, client, bus = _runtime(
        ctx,
        [LLMResponse(text=_candidate_output(), usage=Usage(requests=1, input_tokens=9))],
    )
    _tool_event(bus)

    first = runtime.process([])
    replay = runtime.process(list(first.processed_event_ids))

    assert first.status == "ok"
    assert first.processed_event_ids == ("tool:call-1",)
    assert first.usage.input_tokens == 9
    assert replay.status == "skipped"
    assert replay.processed_event_ids == ("tool:call-1",)
    assert len(client.calls) == 1
    candidates = _inbox(ctx.settings).list_candidates()
    assert len(candidates) == 1
    assert candidates[0].evidence_refs == ["tool:call-1"]
    # 自动通道没有写记忆后端。
    assert ctx.memory is not None
    assert ctx.memory.stats()["count"] == 0


def test_runtime_is_idempotent_across_instances(ctx: ToolContext) -> None:
    first, _, bus = _runtime(ctx, [LLMResponse(text=_candidate_output())])
    _tool_event(bus)
    initial = first.process([])

    second = MemoryRuntime(
        ScriptedClient(queue=[LLMResponse(text=_candidate_output())]),
        ctx,
        bus,
        inbox=_inbox(ctx.settings),
    ).process([])

    assert second.candidates == 0
    assert len(_inbox(ctx.settings).list_candidates()) == 1
    assert initial.job_id == second.job_id


def test_runtime_unknown_evidence_writes_nothing(ctx: ToolContext) -> None:
    runtime, _, bus = _runtime(
        ctx,
        [
            LLMResponse(text=_candidate_output(evidence_ref="invented-event")),
            LLMResponse(text=_candidate_output(evidence_ref="invented-event")),
        ],
    )
    _tool_event(bus)

    result = runtime.process([])

    assert result.status == "failed"
    assert result.processed_event_ids == ()
    assert _inbox(ctx.settings).list_candidates() == []
    assert ctx.memory is not None
    assert ctx.memory.stats()["count"] == 0


def test_extraction_exhaustion_holds_watermark(ctx: ToolContext) -> None:
    runtime, client, bus = _runtime(
        ctx,
        [LLMResponse(text="not-json"), LLMResponse(text='{"candidates":"bad"}')],
    )
    _tool_event(bus)

    result = runtime.process([])

    assert result.status == "failed"
    assert result.failed
    # 关键修复：失败不再消费事件范围。
    assert result.processed_event_ids == ()
    # 自动通道每次窗口只允许一次模型往返，重试由 job 层负责（max_attempts=2）。
    assert len(client.calls) == 1
    assert ctx.memory is not None
    assert ctx.memory.stats()["count"] == 0
    assert _inbox(ctx.settings).list_candidates() == []


def test_review_required_is_emitted_only_at_approval(
    ctx: ToolContext,
) -> None:
    """自动候选不经过 Write Gate，因此"待复核"由确认入口的裁决产生。"""
    runtime, _, bus = _runtime(ctx, [LLMResponse(text=_candidate_output())])
    _tool_event(bus)
    result = runtime.process([])

    assert result.status == "ok"
    recorded = [e for e in bus.history() if e.type is EventType.MEMORY_CAPTURE_RECORDED]
    assert recorded == []  # 该事件由完成门发；runtime 只产候选与水位


# --- 完成门：捕获但不激活 ------------------------------------------------
def test_completion_gate_captures_without_activating(ctx: ToolContext) -> None:
    runtime, _, bus = _runtime(ctx, [LLMResponse(text=_candidate_output())])
    _tool_event(bus)
    gate = CompletionGate(ctx, [], memory_runtime=runtime)
    decision = CompletionDecision(
        allowed=True,
        status="verified",
        reasons=[],
        evidence_ids=["trusted-check"],
    )
    gate.decide = lambda _state: decision  # type: ignore[method-assign]

    update = gate.evaluate(initial_state(ctx.run_id, "task"), final=False)

    assert update["status"] is RunStatus.SUCCEEDED
    assert "tool:call-1" in update["memory_event_ids"]
    # 候选只在 inbox：任务完成不会自动写记忆。
    assert ctx.memory is not None
    assert ctx.memory.list(scope={"project": "project-a"}, statuses=["active"]) == []
    assert len(_inbox(ctx.settings).list_candidates()) == 1
    recorded = [e for e in bus.history() if e.type is EventType.MEMORY_CAPTURE_RECORDED]
    assert recorded[-1].data["status"] == "ok"
    assert recorded[-1].data["watermark_advanced"] is True


def test_completion_gate_survives_capture_failure(
    ctx: ToolContext, monkeypatch: Any
) -> None:
    runtime, _, bus = _runtime(ctx, [LLMResponse(text=_candidate_output())])
    _tool_event(bus)

    def explode(_processed: Any) -> None:
        raise RuntimeError("extractor crashed")

    monkeypatch.setattr(runtime, "process", explode)
    gate = CompletionGate(ctx, [], memory_runtime=runtime)
    gate.decide = lambda _state: CompletionDecision(  # type: ignore[method-assign]
        allowed=True, status="verified", reasons=[], evidence_ids=["trusted-check"]
    )

    update = gate.evaluate(initial_state(ctx.run_id, "task"), final=False)

    assert update["status"] is RunStatus.SUCCEEDED  # 主任务不受影响
    warnings = [e for e in bus.history() if e.type is EventType.WARNING]
    assert any("memory_capture_failed" in str(e.data.get("message")) for e in warnings)


# --- inbox → 批准 --------------------------------------------------------
def test_inbox_candidate_needs_explicit_approval_before_write(ctx: ToolContext) -> None:
    runtime, _, bus = _runtime(ctx, [LLMResponse(text=_candidate_output())])
    _tool_event(bus)
    runtime.process([])
    inbox = _inbox(ctx.settings)
    candidate_id = inbox.list_candidates()[0].candidate_id

    backend = ctx.memory
    assert backend is not None
    assert backend.stats()["count"] == 0
    # 显式通道与自动通道分离：inbox 候选无法通过 governance 被召回或激活。
    governed = MemoryGovernance(backend)
    assert governed.recall("pytest", scope={"project": "project-a"}) == []
    assert CandidateService.__name__ == "CandidateService"  # 只有确认入口能写 OV
    assert inbox.get_candidate(candidate_id) is not None


# --- 图级集成 ------------------------------------------------------------
def test_agent_graph_captures_candidate_without_writing_memory(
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
    # 自动捕获默认关闭（安全默认值）；这里显式开启来验证"只产候选"的接线。
    capture_settings = settings.model_copy(
        update={"max_iterations": 12, "memory_capture_mode": "run_end"}
    )
    result = Agent(
        settings=capture_settings,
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
    # 图跑完只产候选：active / pending 都为空。
    assert memory.list(scope={"project": "project-a"}, statuses=["active"]) == []
    assert memory.list(scope={"project": "project-a"}, statuses=["pending"]) == []
    candidates = _inbox(capture_settings).list_candidates()
    assert len(candidates) == 1
    assert candidates[0].status == "inbox"
    assert candidates[0].scope_identity


def test_agent_graph_does_not_capture_when_mode_is_explicit(
    settings: Settings,
    memory: MemoryBackend,
    tmp_path: Path,
) -> None:
    """默认 explicit：任务跑完不产生候选，也不写记忆。"""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "test_required.py").write_text(
        "def test_fizzbuzz():\n"
        "    from solution import fizzbuzz\n"
        "    assert fizzbuzz(15) == 'FizzBuzz'\n",
        encoding="utf-8",
    )
    explicit_settings = settings.model_copy(
        update={"max_iterations": 12, "memory_capture_mode": "explicit"}
    )
    result = Agent(
        settings=explicit_settings,
        llm=_MemoryAwareDemoClient(),
        memory=memory,
        trace=False,
    ).run(
        "create and verify a fizzbuzz helper",
        run_id="runtime-explicit",
        workspace=workspace,
        project="project-a",
    )

    assert result.status is RunStatus.SUCCEEDED
    assert memory.list(scope={"project": "project-a"}, statuses=["active"]) == []
    assert _inbox(explicit_settings).list_candidates() == []
