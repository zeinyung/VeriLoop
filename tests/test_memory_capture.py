"""批次 B 验收：自动事件只产候选、批准后才写 OpenViking、冲突待复核、失败不推进水位。

用 mock OpenViking（`ov_fakes`）验证应用侧契约；真实服务可用性由
`tests/test_memory_openviking_integration.py` 覆盖。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from ov_fakes import FakeOpenViking, make_settings, make_store, run_concurrently

from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.memory import manual
from agent.memory.capture import CandidateService, CapturePipeline
from agent.memory.inbox import MemoryInbox
from agent.memory.openviking_backend import OpenVikingMemoryBackend
from agent.memory.runtime import MemoryRuntime
from agent.memory.trace import MemoryTrace
from agent.observability.events import EventBus, EventType
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace

PROJECT = "aca-test-project"


def _ctx(tmp_path: Path, store: OpenVikingMemoryBackend) -> ToolContext:
    settings = store.settings
    bus = EventBus("run_1")
    return ToolContext(
        workspace=Workspace(tmp_path / "ws"),
        settings=settings,
        run_id="run_1",
        memory=store,
        memory_project=PROJECT,
        events=bus,
    )


def _tool_event(bus: EventBus, *, call_id: str = "call-1") -> None:
    bus.emit(
        EventType.TOOL_RESULT,
        call_id=call_id,
        tool="run_command",
        ok=True,
        exit_code=0,
        preview="pytest passed",
    )


def _candidate_json(
    *,
    content: str = "本项目统一使用 pytest -q 运行单元测试。",
    evidence: str = "tool:call-1",
    fact_type: str = "project",
    description: str = "项目测试命令",
) -> str:
    return json.dumps(
        {
            "candidates": [
                {
                    "type": fact_type,
                    "description": description,
                    "content": content,
                    "why": None,
                    "how_to_apply": None,
                    "evidence_refs": [evidence],
                }
            ]
        },
        ensure_ascii=False,
    )


def _pipeline(
    ctx: ToolContext, responses: list[LLMResponse], inbox: MemoryInbox
) -> CapturePipeline:
    return CapturePipeline(
        ScriptedClient(queue=responses),
        ctx,
        ctx.events,  # type: ignore[arg-type]
        inbox,
        trace=MemoryTrace(ctx.settings.trace_dir, trace_id=ctx.run_id),
    )


@pytest.fixture
def fake() -> FakeOpenViking:
    return FakeOpenViking()


@pytest.fixture
def store(tmp_path: Path, fake: FakeOpenViking) -> OpenVikingMemoryBackend:
    return make_store(make_settings(tmp_path), fake)


@pytest.fixture
def ctx(tmp_path: Path, store: OpenVikingMemoryBackend) -> ToolContext:
    return _ctx(tmp_path, store)


@pytest.fixture
def inbox(store: OpenVikingMemoryBackend) -> MemoryInbox:
    return MemoryInbox(store.settings.effective_memory_state_path, max_attempts=2)


# --- 自动通道只产候选 -----------------------------------------------------
def test_capture_writes_inbox_and_never_touches_openviking(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox, fake
) -> None:
    pipeline = _pipeline(ctx, [LLMResponse(text=_candidate_json())], inbox)
    _tool_event(ctx.events)  # type: ignore[arg-type]

    result = pipeline.capture([])

    assert result.status == "ok"
    assert result.candidates == 1
    candidates = inbox.list_candidates()
    assert len(candidates) == 1
    assert candidates[0].status == "inbox"
    assert candidates[0].evidence_refs == ["tool:call-1"]
    # 自动通道没有写任何 OpenViking 正文。
    assert not [uri for uri in fake.files if "/facts/" in uri]
    assert store.list_facts(scope=store.scope_for({"project": PROJECT})) == []


def test_candidates_are_not_recallable_before_approval(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox
) -> None:
    pipeline = _pipeline(ctx, [LLMResponse(text=_candidate_json())], inbox)
    _tool_event(ctx.events)  # type: ignore[arg-type]
    pipeline.capture([])

    outcome = store.recall_facts(
        "pytest 运行单元测试", scope=store.scope_for({"project": PROJECT}), k=4
    )

    assert outcome.facts == []


def test_legal_empty_candidates_advance_watermark(
    ctx: ToolContext, inbox: MemoryInbox
) -> None:
    pipeline = _pipeline(ctx, [LLMResponse(text='{"candidates": []}')], inbox)
    _tool_event(ctx.events)  # type: ignore[arg-type]

    result = pipeline.capture([])

    assert result.status == "empty"
    assert result.consumed_event_ids == ("tool:call-1",)
    assert inbox.list_candidates() == []


# --- 失败不推进水位 -------------------------------------------------------
def test_format_failure_does_not_advance_watermark(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox
) -> None:
    runtime = MemoryRuntime(
        ScriptedClient(queue=[LLMResponse(text="not-json"), LLMResponse(text="still-bad")]),
        ctx,
        ctx.events,  # type: ignore[arg-type]
        inbox=inbox,
    )
    _tool_event(ctx.events)  # type: ignore[arg-type]

    result = runtime.process([])

    assert result.status == "failed"
    assert result.processed_event_ids == ()  # 原水位，未被消费
    assert result.failed
    job = inbox.jobs()[0]
    assert job.status == "failed"
    assert job.processed_until is None


def test_retry_after_failure_succeeds_and_advances(
    ctx: ToolContext, inbox: MemoryInbox
) -> None:
    failing = MemoryRuntime(
        ScriptedClient(queue=[LLMResponse(text="not-json"), LLMResponse(text="bad")]),
        ctx,
        ctx.events,  # type: ignore[arg-type]
        inbox=inbox,
    )
    _tool_event(ctx.events)  # type: ignore[arg-type]
    assert failing.process([]).status == "failed"

    retrying = MemoryRuntime(
        ScriptedClient(queue=[LLMResponse(text=_candidate_json())]),
        ctx,
        ctx.events,  # type: ignore[arg-type]
        inbox=inbox,
    )
    result = retrying.process([])

    assert result.status == "ok"
    assert result.processed_event_ids == ("tool:call-1",)
    assert len(inbox.list_candidates()) == 1


def test_unknown_evidence_ref_is_a_failure_not_an_empty_batch(
    ctx: ToolContext, inbox: MemoryInbox
) -> None:
    pipeline = _pipeline(
        ctx,
        [
            LLMResponse(text=_candidate_json(evidence="invented-event")),
            LLMResponse(text=_candidate_json(evidence="invented-event")),
        ],
        inbox,
    )
    _tool_event(ctx.events)  # type: ignore[arg-type]

    result = pipeline.capture([])

    assert result.status == "failed"
    assert result.consumed_event_ids == ()
    assert inbox.list_candidates() == []


def test_replay_of_same_events_creates_no_duplicate(
    ctx: ToolContext, inbox: MemoryInbox
) -> None:
    first = _pipeline(ctx, [LLMResponse(text=_candidate_json())], inbox)
    _tool_event(ctx.events)  # type: ignore[arg-type]
    first.capture([])

    replay = _pipeline(ctx, [LLMResponse(text=_candidate_json())], inbox)
    result = replay.capture([])

    assert result.candidates == 0  # (job_id, candidate_index) 唯一，不新增
    assert result.status in {"ok", "empty"}
    assert len(inbox.list_candidates()) == 1


# --- 批准后才写 OpenViking ------------------------------------------------
def _approved_candidate(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox, **kwargs: Any
) -> str:
    pipeline = _pipeline(ctx, [LLMResponse(text=_candidate_json(**kwargs))], inbox)
    _tool_event(ctx.events)  # type: ignore[arg-type]
    pipeline.capture([])
    return inbox.list_candidates()[0].candidate_id


def test_approval_writes_fact_and_becomes_recallable(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox
) -> None:
    candidate_id = _approved_candidate(ctx, store, inbox)
    service = CandidateService(
        store, inbox, trace=MemoryTrace(ctx.settings.trace_dir, trace_id=ctx.run_id)
    )

    result = service.approve(
        candidate_id, scope=store.scope_for({"project": PROJECT})
    )

    assert result.status == "done"
    assert result.decision == "ADD"
    assert result.memory_id
    record = inbox.get_candidate(candidate_id)
    assert record is not None
    assert record.status == "approved"
    assert record.memory_id == result.memory_id

    outcome = store.recall_facts(
        "pytest 运行单元测试", scope=store.scope_for({"project": PROJECT}), k=4
    )
    assert [fact.id for fact in outcome.facts] == [result.memory_id]


def test_approval_is_idempotent(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox
) -> None:
    candidate_id = _approved_candidate(ctx, store, inbox)
    service = CandidateService(store, inbox)
    scope = store.scope_for({"project": PROJECT})

    first = service.approve(candidate_id, scope=scope)
    second = service.approve(candidate_id, scope=scope)

    assert first.status == "done"
    assert second.status == "noop"
    assert second.reason_code == "already_settled"
    facts = store.list_facts(scope=scope, statuses=["active"], limit=10)
    assert len(facts) == 1


def test_scope_mismatch_cannot_be_approved(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox
) -> None:
    candidate_id = _approved_candidate(ctx, store, inbox)
    other = store.scope_for({"project": "another-project"})

    result = CandidateService(store, inbox).approve(candidate_id, scope=other)

    assert result.status == "rejected"
    assert result.reason_code == "scope_mismatch"
    record = inbox.get_candidate(candidate_id)
    assert record is not None
    assert record.status == "rejected"
    assert store.list_facts(scope=store.scope_for({"project": PROJECT})) == []


def test_conflicting_candidate_defers_and_keeps_existing_fact(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox
) -> None:
    scope = store.scope_for({"project": PROJECT})
    existing = store.remember_fact(
        _proposal("CI 上用 pytest 跑测试。"), scope=scope, operation_id="op-existing"
    )
    assert existing.status == "done"

    candidate_id = _approved_candidate(
        ctx,
        store,
        inbox,
        content="CI 上用 unittest 跑测试。",
        description="CI 测试命令",
    )
    result = CandidateService(store, inbox).approve(candidate_id, scope=scope)

    assert result.status == "deferred"
    assert result.decision == "DEFER"
    assert result.relation == "CONFLICT"
    record = inbox.get_candidate(candidate_id)
    assert record is not None
    assert record.status == "deferred"
    # 旧事实没有被候选覆盖。
    facts = store.list_facts(scope=scope, statuses=["active"], limit=10)
    assert [fact.id for fact in facts] == [existing.memory_id]
    assert "pytest" in facts[0].content


def test_conditions_differ_so_both_facts_coexist(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox
) -> None:
    scope = store.scope_for({"project": PROJECT})
    store.remember_fact(
        _proposal("在 Windows 上运行 pytest 需要 MSVC 工具链。"),
        scope=scope,
        operation_id="op-win",
    )
    candidate_id = _approved_candidate(
        ctx,
        store,
        inbox,
        content="在 Linux 上运行 pytest 需要 gcc 工具链。",
        description="Linux 构建环境",
    )

    result = CandidateService(store, inbox).approve(candidate_id, scope=scope)

    assert result.status == "done"
    assert result.decision == "ADD"
    assert result.relation == "COEXIST"
    assert len(store.list_facts(scope=scope, statuses=["active"], limit=10)) == 2


def test_reject_keeps_candidate_out_of_openviking(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox
) -> None:
    candidate_id = _approved_candidate(ctx, store, inbox)

    assert CandidateService(store, inbox).reject(candidate_id)
    assert store.list_facts(scope=store.scope_for({"project": PROJECT})) == []
    record = inbox.get_candidate(candidate_id)
    assert record is not None
    assert record.status == "rejected"


# --- 删除清理 -------------------------------------------------------------
def test_forget_clears_candidates_and_trace(
    tmp_path: Path, ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox
) -> None:
    candidate_id = _approved_candidate(ctx, store, inbox)
    service = CandidateService(
        store, inbox, trace=MemoryTrace(ctx.settings.trace_dir, trace_id=ctx.run_id)
    )
    approved = service.approve(candidate_id, scope=store.scope_for({"project": PROJECT}))
    assert approved.memory_id
    trace = MemoryTrace(ctx.settings.trace_dir)
    assert [entry for entry in trace.entries() if entry.get("memory_id") == approved.memory_id]

    result = manual.forget_project_fact(
        store, store.settings, approved.memory_id, project=PROJECT
    )

    assert result.status == "done"
    assert inbox.get_candidate(candidate_id) is None
    assert not [
        entry for entry in trace.entries() if entry.get("memory_id") == approved.memory_id
    ]


def _proposal(content: str) -> Any:
    from agent.memory.openviking_backend import FactProposal

    return FactProposal(
        description="既有事实",
        content=content,
        fact_type="project",
        source_kind="user_message",
        source_ref="run_1/tool:call-0",
    )


# --- R1：候选并发确认与 job 重试上限 --------------------------------------
def test_concurrent_approval_of_same_candidate_writes_one_fact(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox
) -> None:
    """并发批准同一 candidate：只生成一条 active 事实，只结算一次。"""
    candidate_id = _approved_candidate(ctx, store, inbox)
    scope = store.scope_for({"project": PROJECT})
    service = CandidateService(store, inbox)

    results = run_concurrently(
        [lambda: service.approve(candidate_id, scope=scope) for _ in range(2)]
    )

    assert sorted(result.status for result in results) == ["done", "noop"]
    facts = store.list_facts(scope=scope, statuses=["active"], limit=10)
    assert len(facts) == 1
    record = inbox.get_candidate(candidate_id)
    assert record is not None
    assert record.status == "approved"
    assert record.memory_id == facts[0].id


def test_blocked_job_stops_calling_the_model(
    ctx: ToolContext, inbox: MemoryInbox
) -> None:
    """blocked 是终态：达到上限后不再调用模型，也不推进水位。"""
    bad = '{"candidates": "not-a-list"}'
    client = ScriptedClient(queue=[LLMResponse(text=bad) for _ in range(4)])
    runtime = MemoryRuntime(client, ctx, ctx.events, inbox=inbox)  # type: ignore[arg-type]
    _tool_event(ctx.events)  # type: ignore[arg-type]

    first = runtime.process([])
    second = runtime.process([])
    calls_after_limit = len(client.calls)
    third = runtime.process([])

    assert first.status == "failed"
    assert second.status == "blocked"
    assert calls_after_limit <= 2  # max_attempts=2 表示模型最多调用两次
    assert third.status == "blocked"
    assert len(client.calls) == calls_after_limit  # 不再调用模型
    assert third.processed_event_ids == ()  # 水位不推进
    job = inbox.jobs()[0]
    assert job.status == "blocked"
    assert job.attempt == 2


def test_done_job_replay_does_not_call_model_or_duplicate(
    ctx: ToolContext, inbox: MemoryInbox
) -> None:
    """done 是终态：重放不调用模型、不新增候选，并恢复已推进的水位。"""
    pipeline = _pipeline(ctx, [LLMResponse(text=_candidate_json())], inbox)
    _tool_event(ctx.events)  # type: ignore[arg-type]
    first = pipeline.capture([])
    assert first.status == "ok"

    replay_client = ScriptedClient(queue=[])
    replay = MemoryRuntime(replay_client, ctx, ctx.events, inbox=inbox)  # type: ignore[arg-type]
    result = replay.process([])

    assert result.status in {"ok", "empty"}
    assert result.processed_event_ids == ("tool:call-1",)
    assert replay_client.calls == []  # 没有再次调用模型
    assert len(inbox.list_candidates()) == 1

# --- R1-B01：候选 approve/reject 竞态 --------------------------------------
def _fact_uris(fake: FakeOpenViking) -> list[str]:
    return [call["uri"] for call in fake.write_calls if "/facts/" in str(call["uri"])]


def _active_fact_count(store: OpenVikingMemoryBackend, project: str) -> int:
    scope = store.scope_for({"project": project})
    return len(store.list_facts(scope=scope, statuses=["active"], limit=50))


def test_approve_wins_race_then_reject_is_noop(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox, fake
) -> None:
    """approve 已持锁并停在写入途中，reject 到达：最终必须仍是 approved + 1 条事实。"""
    candidate_id = _approved_candidate(ctx, store, inbox)
    scope = store.scope_for({"project": PROJECT})
    service = CandidateService(store, inbox)
    gate = threading.Event()
    fake.write_gate = gate
    fake.write_started.clear()

    approve_results: list[Any] = []
    reject_arrived = threading.Event()
    reject_results: list[bool] = []

    def do_approve() -> None:
        approve_results.append(service.approve(candidate_id, scope=scope))

    def do_reject() -> None:
        reject_arrived.set()
        reject_results.append(service.reject(candidate_id))

    approver = threading.Thread(target=do_approve, daemon=True)
    approver.start()
    assert fake.write_started.wait(timeout=10), "approve 没有走到写入"
    rejecter = threading.Thread(target=do_reject, daemon=True)
    rejecter.start()
    assert reject_arrived.wait(timeout=10), "reject 没有进入调用"
    gate.set()
    approver.join(timeout=20)
    rejecter.join(timeout=20)
    fake.write_gate = None

    record = inbox.get_candidate(candidate_id)
    assert record is not None
    assert record.status == "approved"
    assert _active_fact_count(store, PROJECT) == 1
    assert approve_results[0].status == "done"
    assert reject_results == [False]


def test_reject_wins_race_and_approve_never_writes(
    ctx: ToolContext, store: OpenVikingMemoryBackend, inbox: MemoryInbox, fake
) -> None:
    """reject 先完成：approve 到达时只能看到 rejected，且不得调用 Memory Store。"""
    candidate_id = _approved_candidate(ctx, store, inbox)
    scope = store.scope_for({"project": PROJECT})
    writes_before = len(_fact_uris(fake))
    assert CandidateService(store, inbox).reject(candidate_id) is True

    result = CandidateService(store, inbox).approve(candidate_id, scope=scope)

    record = inbox.get_candidate(candidate_id)
    assert record is not None
    assert record.status == "rejected"
    assert _active_fact_count(store, PROJECT) == 0
    assert len(_fact_uris(fake)) == writes_before  # 没有新的事实写入
    assert result.status == "noop"
    assert result.reason_code == "already_settled"


def test_approve_reject_race_across_service_instances(
    tmp_path, fake
) -> None:
    """两个 service / inbox / backend 实例共享同一 state：不变量仍成立。"""
    settings = make_settings(tmp_path)
    store_a = make_store(settings, fake)
    store_b = make_store(settings, fake)
    scope = store_a.scope_for({"project": PROJECT})
    bus = EventBus("run_1")
    ctx = ToolContext(
        workspace=Workspace(tmp_path / "ws"),
        settings=settings,
        run_id="run_1",
        memory=store_a,
        memory_project=PROJECT,
        events=bus,
    )
    _tool_event(bus)
    inbox_a = MemoryInbox(settings.effective_memory_state_path, max_attempts=2)
    inbox_b = MemoryInbox(settings.effective_memory_state_path, max_attempts=2)
    candidate_id = _approved_candidate(ctx, store_a, inbox_a)
    service_a = CandidateService(store_a, inbox_a)
    service_b = CandidateService(store_b, inbox_b)

    gate = threading.Event()
    fake.write_gate = gate
    fake.write_started.clear()
    approve_results: list[Any] = []
    reject_arrived = threading.Event()
    reject_results: list[bool] = []

    def do_approve() -> None:
        approve_results.append(service_a.approve(candidate_id, scope=scope))

    def do_reject() -> None:
        reject_arrived.set()
        reject_results.append(service_b.reject(candidate_id))

    approver = threading.Thread(target=do_approve, daemon=True)
    approver.start()
    assert fake.write_started.wait(timeout=10)
    rejecter = threading.Thread(target=do_reject, daemon=True)
    rejecter.start()
    assert reject_arrived.wait(timeout=10)
    gate.set()
    approver.join(timeout=20)
    rejecter.join(timeout=20)
    fake.write_gate = None

    final = inbox_a.get_candidate(candidate_id)
    assert final is not None
    active = _active_fact_count(store_a, PROJECT)
    # 关键不变量：拒绝与"存在 active 事实"不能同时成立。
    if final.status == "rejected":
        assert active == 0
        assert reject_results == [True]
    else:
        assert final.status == "approved"
        assert active == 1
        assert reject_results == [False]


def test_candidate_lock_path_uses_digest_not_raw_id(tmp_path) -> None:
    """锁文件名只能是 ID 的摘要：原始 candidate_id 不得进入路径。"""
    import hashlib

    inbox = MemoryInbox(tmp_path / "state.sqlite3")
    candidate_id = "cand_../../etc/passwd_please_do_not_leak"

    with inbox.candidate_lock(candidate_id):
        files = list((tmp_path / "state.sqlite3.locks" / "candidate").glob("*.lock"))

    assert len(files) == 1
    expected = hashlib.sha256(candidate_id.encode()).hexdigest()[:32]
    assert files[0].name == f"{expected}.lock"
    assert "passwd" not in files[0].name
    assert str(tmp_path) in str(files[0])  # 落在 state 文件旁边

# --- R1-B03：job 单飞与晚到结果 -------------------------------------------
def _job_records(inbox: MemoryInbox) -> list[Any]:
    return inbox.jobs()


def test_concurrent_same_job_calls_model_once_on_success(
    ctx: ToolContext, inbox: MemoryInbox
) -> None:
    """两个 pipeline 并发处理同一 job：首次成功，模型只调用一次，attempt 保持 1。"""
    client = ScriptedClient(queue=[LLMResponse(text=_candidate_json())])
    _tool_event(ctx.events)  # type: ignore[arg-type]
    pipelines = [
        CapturePipeline(
            client, ctx, ctx.events, inbox,  # type: ignore[arg-type]
            trace=MemoryTrace(ctx.settings.trace_dir, trace_id=ctx.run_id),
        )
        for _ in range(2)
    ]

    results = run_concurrently([lambda p=p: p.capture([]) for p in pipelines])

    jobs = _job_records(inbox)
    assert len(jobs) == 1
    job = jobs[0]
    assert job.status == "done"
    assert job.attempt == 1
    assert job.processed_until == "tool:call-1"
    assert len(client.calls) == 1  # 模型只被调用一次
    assert len(inbox.list_candidates()) == 1  # 候选不重复
    assert [r.status for r in results].count("ok") == 1


def test_concurrent_same_job_retries_only_after_first_failure(
    ctx: ToolContext, inbox: MemoryInbox
) -> None:
    """首次失败后第二个调用才能进入 attempt 2：模型调用必须严格串行，总数不超过 2。"""
    call_started = threading.Event()
    release_first = threading.Event()
    inflight = {"now": 0, "max": 0}
    inflight_lock = threading.Lock()
    indexes: list[int] = []

    def responder(_system: str, _messages: list[Any]) -> LLMResponse:
        with inflight_lock:
            index = len(indexes)
            indexes.append(index)
            inflight["now"] += 1
            inflight["max"] = max(inflight["max"], inflight["now"])
        try:
            if index == 0:
                call_started.set()
                # 把第一次调用挂住：若第二个调用并发进入 extractor，就会同时 in-flight。
                release_first.wait(timeout=10)
                return LLMResponse(text="not-json")
            return LLMResponse(text=_candidate_json())
        finally:
            with inflight_lock:
                inflight["now"] -= 1

    client = ScriptedClient(responder=responder)
    _tool_event(ctx.events)  # type: ignore[arg-type]
    pipelines = [
        CapturePipeline(
            client, ctx, ctx.events, inbox,  # type: ignore[arg-type]
            trace=MemoryTrace(ctx.settings.trace_dir, trace_id=ctx.run_id),
        )
        for _ in range(2)
    ]

    results: list[Any] = []
    first = threading.Thread(
        target=lambda: results.append(pipelines[0].capture([])), daemon=True
    )
    first.start()
    assert call_started.wait(timeout=10), "第一次提取没有开始"
    second = threading.Thread(
        target=lambda: results.append(pipelines[1].capture([])), daemon=True
    )
    second.start()
    release_first.set()
    first.join(timeout=20)
    second.join(timeout=20)

    jobs = _job_records(inbox)
    assert len(jobs) == 1
    job = jobs[0]
    assert len(indexes) <= 2
    assert inflight["max"] == 1, "同一 job 同时进入了两个模型调用"
    assert job.attempt == 2
    assert job.status == "done"
    assert job.processed_until == "tool:call-1"
    assert len(inbox.list_candidates()) == 1


def test_concurrent_same_job_across_inbox_instances_is_single_flight(
    tmp_path, fake
) -> None:
    """两个 inbox 实例指向同一 state 文件时也必须单飞。"""
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)
    bus = EventBus("run_1")
    ctx = ToolContext(
        workspace=Workspace(tmp_path / "ws"),
        settings=settings,
        run_id="run_1",
        memory=store,
        memory_project=PROJECT,
        events=bus,
    )
    _tool_event(bus)
    client = ScriptedClient(queue=[LLMResponse(text=_candidate_json())])
    inboxes = [
        MemoryInbox(settings.effective_memory_state_path, max_attempts=2)
        for _ in range(2)
    ]
    pipelines = [
        CapturePipeline(
            client, ctx, bus, inbox,
            trace=MemoryTrace(settings.trace_dir, trace_id="run_1"),
        )
        for inbox in inboxes
    ]

    run_concurrently([lambda p=p: p.capture([]) for p in pipelines])

    jobs = inboxes[0].jobs()
    assert len(jobs) == 1
    assert jobs[0].status == "done"
    assert jobs[0].attempt == 1
    assert len(client.calls) == 1
    assert len(inboxes[1].list_candidates()) == 1