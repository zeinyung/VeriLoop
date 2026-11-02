"""M11：记忆阶段的脱敏结构化 Trace。

只回答"哪个阶段、做了什么决策、结果如何"，**不记录**原始对话、密钥、完整 Prompt、
完整模型回复或记忆正文。因此这里只接受白名单字段：ID、枚举、数字与短原因码；任何
自由文本超过上限即截断并标记，字符串仍过一次 `redact()`。

功能范围：轮转（按月 + 按大小）、保留期清理、按 `memory_id` 清理（重写后原子替换并
核验）。这里**不做**数据集、检索质量测评或指标平台——那属于第 9 节的工程验收。
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from filelock import FileLock

from agent.observability.tracing import redact

TRACE_PREFIX = "memory-trace"
MAX_FIELD_CHARS = 120
MAX_FILE_BYTES = 2_000_000
DEFAULT_RETENTION_DAYS = 30

_FORBIDDEN_KEYS = frozenset(
    {
        "content",
        "text",
        "body",
        "prompt",
        "response",
        "message",
        "messages",
        "raw",
        "payload",
        "conversation",
        "transcript",
    }
)
_NUMERIC_KEYS = frozenset({"version", "duration_ms", "model_tokens", "attempt"})


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """一条 Trace；字段与 M11 详情的结构一致，缺省字段不写。"""

    stage: str
    status: str
    trace_id: str = ""
    job_id: str | None = None
    candidate_id: str | None = None
    operation_id: str | None = None
    memory_id: str | None = None
    decision: str | None = None
    reason_code: str | None = None
    version: int | None = None
    model: str | None = None
    prompt_version: str | None = None
    duration_ms: int | None = None
    error_code: str | None = None
    scope_id: str | None = None
    timestamp: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            spec.name: getattr(self, spec.name)
            for spec in fields(self)
            if getattr(self, spec.name) is not None
        }


class MemoryTrace:
    """按目录写入 JSONL Trace；每次写入都过白名单与脱敏。"""

    def __init__(
        self,
        directory: str | Path,
        *,
        trace_id: str = "",
        retention_days: int = DEFAULT_RETENTION_DAYS,
        max_file_bytes: int = MAX_FILE_BYTES,
    ) -> None:
        if retention_days < 1:
            raise ValueError("retention_days must be >= 1")
        if max_file_bytes < 1024:
            raise ValueError("max_file_bytes must be >= 1024")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.trace_id = trace_id
        self.retention_days = retention_days
        self.max_file_bytes = max_file_bytes

    # --- 写入 ---------------------------------------------------------
    def emit(
        self,
        stage: str,
        *,
        status: str,
        decision: str | None = None,
        reason_code: str | None = None,
        job_id: str | None = None,
        candidate_id: str | None = None,
        operation_id: str | None = None,
        memory_id: str | None = None,
        version: int | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
        duration_ms: int | None = None,
        error_code: str | None = None,
        scope_id: str | None = None,
    ) -> dict[str, Any]:
        event = TraceEvent(
            stage=_clean(stage) or "memory",
            status=_clean(status) or "unknown",
            trace_id=_clean(self.trace_id) or "",
            job_id=_clean(job_id),
            candidate_id=_clean(candidate_id),
            operation_id=_clean(operation_id),
            memory_id=_clean(memory_id),
            decision=_clean(decision),
            reason_code=_clean(reason_code),
            version=version if isinstance(version, int) else None,
            model=_clean(model),
            prompt_version=_clean(prompt_version),
            duration_ms=duration_ms if isinstance(duration_ms, int) else None,
            error_code=_clean(error_code),
            scope_id=_clean(scope_id),
            timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        record = _sanitize(event.as_dict())
        self._append(record)
        return record

    def _append(self, record: dict[str, Any]) -> None:
        path = self._current_path()
        with FileLock(f"{path}.lock"), path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        self._rotate_if_needed(path)

    def _current_path(self) -> Path:
        month = datetime.now(UTC).strftime("%Y-%m")
        return self.directory / f"{TRACE_PREFIX}-{month}.jsonl"

    def _rotate_if_needed(self, path: Path) -> None:
        if not path.is_file() or path.stat().st_size <= self.max_file_bytes:
            return
        suffix = 1
        while (target := path.with_name(f"{path.name}.{suffix}")).exists():
            suffix += 1
        os.replace(path, target)

    # --- 读取 ---------------------------------------------------------
    def entries(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        collected: list[dict[str, Any]] = []
        for path in self._files():
            try:
                with path.open("r", encoding="utf-8") as stream:
                    for line in stream:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            value = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(value, dict):
                            collected.append(value)
            except OSError:
                continue
        collected.sort(key=lambda item: str(item.get("timestamp") or ""), reverse=True)
        return collected[:limit]

    # --- 清理 ---------------------------------------------------------
    def purge_memory(self, memory_id: str) -> int:
        """按 memory_id 清理可控日志：重写文件 → 原子替换 → 回读核验。"""
        if not memory_id:
            raise ValueError("memory_id must not be blank")
        removed = 0
        for path in self._files():
            kept: list[str] = []
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    kept.append(line)
                    continue
                if isinstance(value, dict) and value.get("memory_id") == memory_id:
                    removed += 1
                    continue
                kept.append(line)
            if removed:
                self._rewrite(path, kept)
        if removed:
            self._verify_absent(memory_id)
        return removed

    def _rewrite(self, path: Path, lines: list[str]) -> None:
        temporary = path.with_name(f"{path.name}.rewrite")
        payload = "\n".join(lines)
        if payload:
            payload += "\n"
        with FileLock(f"{path}.lock"):
            temporary.write_text(payload, encoding="utf-8")
            os.replace(temporary, path)

    def _verify_absent(self, memory_id: str) -> None:
        for path in self._files():
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            for line in text.splitlines():
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict) and value.get("memory_id") == memory_id:
                    raise RuntimeError(
                        f"memory trace purge did not take effect in {path}"
                    )

    def prune_expired(self, *, now: datetime | None = None) -> int:
        """删除超过保留期的轮转文件；返回删除数量。"""
        moment = now or datetime.now(UTC)
        cutoff = moment - timedelta(days=self.retention_days)
        removed = 0
        for path in self._files():
            try:
                modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
            except OSError:
                continue
            if modified < cutoff:
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    continue
        return removed

    def _files(self) -> Iterator[Path]:
        yield from sorted(self.directory.glob(f"{TRACE_PREFIX}-*.jsonl*"))


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    redacted = redact(text)
    text = redacted if isinstance(redacted, str) else "[REDACTED]"
    if len(text) > MAX_FIELD_CHARS:
        return text[:MAX_FIELD_CHARS] + "…[truncated]"
    return text


def _sanitize(record: dict[str, Any]) -> dict[str, Any]:
    """白名单 + 脱敏：永远不接受正文类字段，也不接受未声明的键。"""
    allowed = set(TraceEvent.__dataclass_fields__)
    clean: dict[str, Any] = {}
    for key, value in record.items():
        if key in _FORBIDDEN_KEYS or key not in allowed:
            continue
        if value is None:
            continue
        if key in _NUMERIC_KEYS:
            if isinstance(value, int):
                clean[key] = value
            continue
        redacted = redact(value, key=key)
        if (
            isinstance(redacted, str)
            and redacted != "[REDACTED]"
            and len(redacted) > MAX_FIELD_CHARS
        ):
            redacted = redacted[:MAX_FIELD_CHARS] + "…[truncated]"
        clean[key] = redacted
    return clean
