"""M11 Trace：白名单脱敏、轮转、保留期与按 memory_id 清理。"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from agent.memory.trace import TRACE_PREFIX, MemoryTrace


@pytest.fixture
def trace(tmp_path: Path) -> MemoryTrace:
    return MemoryTrace(tmp_path / "traces", trace_id="run_1", retention_days=30)


def test_emit_keeps_whitelisted_fields_only(trace: MemoryTrace) -> None:
    record = trace.emit(
        "memory_store.add",
        status="done",
        decision="ADD",
        reason_code="no_shared_entity",
        memory_id="mem_" + "a" * 32,
        operation_id="op_1",
        version=2,
        duration_ms=35,
    )

    assert record["memory_id"] == "mem_" + "a" * 32
    assert record["version"] == 2
    assert record["duration_ms"] == 35
    # 正文类字段连参数都不接受：写入入口就挡住了。
    with pytest.raises(TypeError):
        trace.emit(
            "memory_store.add",
            status="done",
            content="本项目统一使用 pytest 运行单元测试。",  # type: ignore[call-arg]
        )
    with pytest.raises(TypeError):
        trace.emit(
            "memory_store.add",
            status="done",
            prompt="full prompt text",  # type: ignore[call-arg]
        )

    stored = trace.entries()
    assert len(stored) == 1
    assert "pytest 运行单元测试" not in json.dumps(stored, ensure_ascii=False)


def test_secrets_are_redacted(trace: MemoryTrace) -> None:
    record = trace.emit(
        "capture.failed",
        status="failed",
        reason_code="api_key=sk-live-abcdef0123456789",  # 恶意内容
    )

    assert "sk-live-abcdef0123456789" not in json.dumps(record, ensure_ascii=False)


def test_long_values_are_truncated(trace: MemoryTrace) -> None:
    record = trace.emit("capture.inbox", status="ok", reason_code="x" * 400)

    assert str(record["reason_code"]).endswith("…[truncated]")
    assert len(str(record["reason_code"])) <= 140


def test_rotation_creates_suffixed_file(tmp_path: Path) -> None:
    trace = MemoryTrace(tmp_path / "traces", max_file_bytes=1024)
    for index in range(80):
        trace.emit("capture.inbox", status="ok", candidate_id=f"cand_{index}")

    files = sorted((tmp_path / "traces").glob(f"{TRACE_PREFIX}-*.jsonl*"))
    assert len(files) >= 2
    assert any(path.name.endswith(".1") for path in files)


def test_prune_expired_removes_only_old_files(tmp_path: Path) -> None:
    directory = tmp_path / "traces"
    trace = MemoryTrace(directory, retention_days=7)
    trace.emit("capture.inbox", status="ok")

    old = directory / f"{TRACE_PREFIX}-2020-01.jsonl"
    old.write_text("{}\n", encoding="utf-8")
    past = time.time() - 60 * 60 * 24 * 30
    os.utime(old, (past, past))

    removed = trace.prune_expired()

    assert removed == 1
    assert not old.exists()
    assert trace.entries()  # 新文件保留


def test_purge_memory_removes_matching_entries_only(tmp_path: Path) -> None:
    trace = MemoryTrace(tmp_path / "traces")
    keep = "mem_" + "b" * 32
    drop = "mem_" + "c" * 32
    trace.emit("memory_store.add", status="done", memory_id=keep)
    trace.emit("memory_store.delete", status="done", memory_id=drop)

    removed = trace.purge_memory(drop)

    assert removed == 1
    remaining = trace.entries()
    assert [entry["memory_id"] for entry in remaining] == [keep]
    # 原子替换后回读确实没有残留。
    for path in (tmp_path / "traces").glob(f"{TRACE_PREFIX}-*.jsonl*"):
        assert drop not in path.read_text(encoding="utf-8")


def test_purge_memory_is_noop_when_absent(trace: MemoryTrace) -> None:
    trace.emit("memory_store.add", status="done", memory_id="mem_" + "d" * 32)

    assert trace.purge_memory("mem_" + "e" * 32) == 0
    assert len(trace.entries()) == 1


def test_trace_never_records_conversation_fields() -> None:
    """Trace 结构本身不允许正文类字段，避免"顺手多记一个字段"变成第二份记忆库。"""
    from agent.memory.trace import _sanitize

    record: dict[str, Any] = {
        "stage": "memory_store.add",
        "status": "done",
        "transcript": "user: 记住我的偏好",
        "body": "记忆正文",
        "raw": {"messages": []},
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    clean = _sanitize(record)

    assert set(clean) == {"stage", "status", "timestamp"}


def test_retention_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        MemoryTrace(tmp_path / "traces", retention_days=0)


def test_expired_threshold_uses_days(tmp_path: Path) -> None:
    directory = tmp_path / "traces"
    trace = MemoryTrace(directory, retention_days=3)
    trace.emit("capture.inbox", status="ok")
    old = directory / f"{TRACE_PREFIX}-2020-01.jsonl"
    old.write_text("{}\n", encoding="utf-8")
    stamp = (datetime.now(UTC) - timedelta(days=4)).timestamp()
    os.utime(old, (stamp, stamp))

    assert trace.prune_expired() == 1
