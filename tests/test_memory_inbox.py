"""inbox 契约：job 幂等、水位推进条件、候选幂等与结算、按记忆 ID 清理。"""

from __future__ import annotations

from typing import Any

import pytest

from agent.memory.inbox import CandidateRecord, MemoryInbox


def _candidate(index: int = 0, **fields: Any) -> CandidateRecord:
    base = {
        "candidate_id": f"cand_{index:032x}",
        "job_id": "job_1",
        "candidate_index": index,
        "scope_id": "proj_" + "a" * 26,
        "scope_identity": "project-a",
        "fact_type": "project",
        "source_kind": "tool_observation",
        "description": "项目测试约定",
        "content": "本项目统一使用 pytest 运行单元测试。",
        "why": None,
        "how_to_apply": None,
        "evidence_refs": ["tool:call-1"],
        "status": "inbox",
        "relation": None,
        "decision": None,
        "reason_code": None,
        "target_memory_id": None,
        "memory_id": None,
        "created_at": "2026-11-01T00:00:00Z",
        "updated_at": "2026-11-01T00:00:00Z",
    }
    base.update(fields)
    return CandidateRecord(**base)


@pytest.fixture
def inbox(tmp_path: Any) -> MemoryInbox:
    return MemoryInbox(tmp_path / "state.sqlite3", max_attempts=2)


def _job(inbox: MemoryInbox, **overrides: Any):
    params = {
        "job_id": "job_1",
        "run_id": "run_1",
        "scope_id": "proj_" + "a" * 26,
        "scope_identity": "project-a",
        "first_event_id": "tool:call-1",
        "last_event_id": "tool:call-2",
        "extractor_schema": "memory_facts_v2",
    }
    params.update(overrides)
    return inbox.begin_job(**params)


def test_begin_job_is_idempotent_for_same_job_id(inbox: MemoryInbox) -> None:
    """同一 job_id 重复 begin 不会重复建行；终态与水位保持不变。"""
    first = _job(inbox)
    inbox.finish_job("job_1", processed_until="tool:call-2", expected_attempt=1)
    second = _job(inbox)

    assert first.status == "running"
    assert first.attempt == 1
    assert second.job_id == "job_1"
    assert second.status == "done"
    assert second.attempt == 1
    # 重新进入不会清掉已记录的水位。
    assert second.processed_until == "tool:call-2"


def test_watermark_only_advances_on_finish(inbox: MemoryInbox) -> None:
    _job(inbox)
    assert inbox.get_job("job_1").processed_until is None  # type: ignore[union-attr]

    inbox.finish_job("job_1", processed_until="tool:call-2", expected_attempt=1)

    job = inbox.get_job("job_1")
    assert job is not None
    assert job.status == "done"
    assert job.processed_until == "tool:call-2"


def test_fail_job_blocks_at_attempt_limit(inbox: MemoryInbox) -> None:
    """`max_attempts=2` 表示模型最多调用两次：第二次失败立即 blocked。"""
    first = _job(inbox)  # attempt 1
    assert inbox.fail_job(
        "job_1", error_code="extraction_failed", expected_attempt=first.attempt
    ) == "failed"

    second = _job(inbox)  # attempt 2
    assert inbox.fail_job(
        "job_1", error_code="extraction_failed", expected_attempt=second.attempt
    ) == "blocked"

    job = inbox.get_job("job_1")
    assert job is not None
    assert job.status == "blocked"
    assert job.attempt == 2
    assert job.processed_until is None  # 失败永远不推进水位


def test_blocked_job_never_restarts(inbox: MemoryInbox) -> None:
    """blocked 是终态：再次 begin 不得改回 running，attempt 也不增长。"""
    first = _job(inbox)
    inbox.fail_job("job_1", error_code="extraction_failed", expected_attempt=first.attempt)
    second = _job(inbox)
    inbox.fail_job("job_1", error_code="extraction_failed", expected_attempt=second.attempt)

    record = _job(inbox)
    assert record.status == "blocked"
    assert record.attempt == 2


def test_done_job_never_restarts(inbox: MemoryInbox) -> None:
    """done 是终态：再次 begin 不得重新进入 running，水位保持。"""
    _job(inbox)
    inbox.finish_job("job_1", processed_until="tool:call-2", expected_attempt=1)

    record = _job(inbox)
    assert record.status == "done"
    assert record.attempt == 1
    assert record.processed_until == "tool:call-2"


def test_failed_job_with_remaining_budget_resumes(inbox: MemoryInbox) -> None:
    """failed 且仍有额度时才允许回到 running(attempt+1)。"""
    _job(inbox)
    assert inbox.fail_job("job_1", error_code="extraction_failed", expected_attempt=1) == "failed"

    record = _job(inbox)
    assert record.status == "running"
    assert record.attempt == 2


def test_terminal_states_survive_restart(tmp_path: Any) -> None:
    """重启（新实例）后 blocked/done 语义不变。"""
    first = MemoryInbox(tmp_path / "state.sqlite3", max_attempts=2)
    first.begin_job(
        job_id="job_blocked",
        run_id="run_1",
        scope_id="proj_" + "b" * 26,
        scope_identity="project-b",
        first_event_id="tool:call-1",
        last_event_id="tool:call-2",
        extractor_schema="memory_facts_v2",
    )
    first.fail_job("job_blocked", error_code="extraction_failed", expected_attempt=1)
    first.begin_job(
        job_id="job_blocked",
        run_id="run_1",
        scope_id="proj_" + "b" * 26,
        scope_identity="project-b",
        first_event_id="tool:call-1",
        last_event_id="tool:call-2",
        extractor_schema="memory_facts_v2",
    )
    first.fail_job("job_blocked", error_code="extraction_failed", expected_attempt=2)

    reopened = MemoryInbox(tmp_path / "state.sqlite3", max_attempts=2)
    record = reopened.begin_job(
        job_id="job_blocked",
        run_id="run_1",
        scope_id="proj_" + "b" * 26,
        scope_identity="project-b",
        first_event_id="tool:call-1",
        last_event_id="tool:call-2",
        extractor_schema="memory_facts_v2",
    )

    assert record.status == "blocked"
    assert record.attempt == 2


def test_add_candidates_is_idempotent(inbox: MemoryInbox) -> None:
    assert inbox.add_candidates([_candidate(0), _candidate(1)]) == 2
    assert inbox.add_candidates([_candidate(0), _candidate(1)]) == 0

    assert len(inbox.list_candidates()) == 2


def test_settle_only_applies_to_inbox_candidates(inbox: MemoryInbox) -> None:
    inbox.add_candidates([_candidate(0)])

    assert inbox.settle(
        "cand_" + f"{0:032x}", status="approved", decision="ADD", memory_id="mem_1"
    )
    assert not inbox.settle(
        "cand_" + f"{0:032x}", status="rejected", decision="DEFER"
    )

    record = inbox.get_candidate("cand_" + f"{0:032x}")
    assert record is not None
    assert record.status == "approved"
    assert record.memory_id == "mem_1"


def test_purge_memory_removes_candidate_copies(inbox: MemoryInbox) -> None:
    inbox.add_candidates([_candidate(0, memory_id="mem_x"), _candidate(1)])
    inbox.settle(
        "cand_" + f"{0:032x}", status="approved", decision="ADD", memory_id="mem_x"
    )

    assert inbox.purge_memory("mem_x") == 1
    assert [record.candidate_index for record in inbox.list_candidates()] == [1]


def test_stats_reports_candidates_and_jobs(inbox: MemoryInbox) -> None:
    _job(inbox)
    inbox.add_candidates([_candidate(0)])

    stats = inbox.stats()
    assert stats["candidates"] == {"inbox": 1}
    assert stats["jobs"] == {"running": 1}


def test_inbox_never_stores_authoritative_body(inbox: MemoryInbox) -> None:
    """候选正文只用于待确认展示；SQLite 不承担 active 事实的权威副本。"""
    inbox.add_candidates([_candidate(0)])
    record = inbox.get_candidate("cand_" + f"{0:032x}")

    assert record is not None
    assert record.status == "inbox"
    # 结算前不可能被当成 active 事实读取：inbox 没有 active 状态。
    assert {item.status for item in inbox.list_candidates()} == {"inbox"}


# --- R1-B03：晚到结果与陈旧 attempt --------------------------------------
def test_late_failure_cannot_overwrite_done_job(inbox: MemoryInbox) -> None:
    """done 之后到达的 fail 不得把状态改回 blocked/failed，也不得清掉水位。"""
    _job(inbox)
    assert inbox.finish_job(
        "job_1", processed_until="tool:call-2", expected_attempt=1
    ) is True

    status = inbox.fail_job(
        "job_1", error_code="late_failure", expected_attempt=1
    )

    job = inbox.get_job("job_1")
    assert status == "done"
    assert job is not None
    assert job.status == "done"
    assert job.processed_until == "tool:call-2"
    assert job.error_code is None


def test_stale_attempt_cannot_finish_newer_attempt(inbox: MemoryInbox) -> None:
    """attempt=1 的晚到 finish/fail 不能修改正在进行的 attempt=2。"""
    _job(inbox)  # attempt 1
    assert inbox.fail_job(
        "job_1", error_code="extraction_failed", expected_attempt=1
    ) == "failed"
    _job(inbox)  # attempt 2 running

    assert inbox.finish_job(
        "job_1", processed_until="stale", expected_attempt=1
    ) is False
    job = inbox.get_job("job_1")
    assert job is not None
    assert job.status == "running"
    assert job.attempt == 2
    assert job.processed_until is None

    assert inbox.fail_job(
        "job_1", error_code="stale_failure", expected_attempt=1
    ) == "running"
    job = inbox.get_job("job_1")
    assert job is not None
    assert job.status == "running"
    assert job.attempt == 2


def test_finish_job_requires_running_state(inbox: MemoryInbox) -> None:
    """非 running（例如已 blocked）时 finish 返回 False，不推进水位。"""
    _job(inbox)
    inbox.fail_job("job_1", error_code="extraction_failed", expected_attempt=1)
    _job(inbox)
    inbox.fail_job("job_1", error_code="extraction_failed", expected_attempt=2)

    assert inbox.finish_job(
        "job_1", processed_until="tool:call-2", expected_attempt=2
    ) is False
    job = inbox.get_job("job_1")
    assert job is not None
    assert job.status == "blocked"
    assert job.processed_until is None


def test_job_lock_path_uses_digest_not_raw_id(tmp_path: Any) -> None:
    """job 锁文件名只能是摘要；原始 job_id 不得进入路径。"""
    import hashlib

    inbox = MemoryInbox(tmp_path / "state.sqlite3")
    job_id = "job_../../secret/path"

    with inbox.job_lock(job_id):
        files = list((tmp_path / "state.sqlite3.locks" / "job").glob("*.lock"))

    assert len(files) == 1
    expected = hashlib.sha256(job_id.encode()).hexdigest()[:32]
    assert files[0].name == f"{expected}.lock"
    assert "secret" not in files[0].name
