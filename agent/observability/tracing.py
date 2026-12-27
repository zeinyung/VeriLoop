"""追踪文件。

每次运行都会在追踪目录下写入一个以换行分隔的 JSON 文件。文件只追加内容，并在每次
写入后立即刷新，因此运行卡住时可以持续查看文件，准确定位停在哪个工具调用中。

Span 通过简单栈结构实现嵌套。这不是 OpenTelemetry，而是其中对调试模型决策最有用
的少量功能。
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.observability.events import Event, EventBus

log = logging.getLogger(__name__)

MAX_TRACE_VALUE = 2000
_SENSITIVE_KEY = re.compile(r"api[_-]?key|secret|password|authorization|token(?!s\b)", re.I)
_ASSIGNMENT = re.compile(
    r"""(\b(?:api[_-]?key|token|secret|password|authorization)\b["']?\s*[:=]\s*)"""
    r"""(?:"[^"]*"|'[^']*'|Bearer\s+[^\s,;]+|[^\s,;]+)""",
    re.I,
)
_BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]+=*", re.I)
_CREDENTIAL = re.compile(r"\b(?:sk-[A-Za-z0-9_-]+|ghp_[A-Za-z0-9]+|AKIA[A-Z0-9]{12,})")
_RANDOM = re.compile(
    r"(?<![A-Za-z0-9_])(?:[a-fA-F0-9]{32,}|"
    r"(?=[A-Za-z0-9_+/=-]{32,}(?![A-Za-z0-9_+/=-]))"
    r"(?=[A-Za-z0-9_+/=-]*[a-z])(?=[A-Za-z0-9_+/=-]*[A-Z])"
    r"(?=[A-Za-z0-9_+/=-]*[0-9])[A-Za-z0-9_+/=-]{32,})(?![A-Za-z0-9_])"
)
_DIGEST_KEYS = frozenset(
    {
        "attempt_digest",
        "failure_digest",
        "output_digest",
        "files_digest",
        "workspace_digest",
        "snapshot_digest",
        "request_digest",
        "source_digest",
        "view_digest",
    }
)


def redact_text(value: str) -> str:
    """Redact credentials without the trace-specific length limit."""
    value = _ASSIGNMENT.sub(r"\1[REDACTED]", value)
    value = _BEARER.sub("Bearer [REDACTED]", value)
    value = _CREDENTIAL.sub("[REDACTED]", value)
    return _RANDOM.sub("[REDACTED]", value)


def redact(value: Any, *, key: str = "") -> Any:
    """复制并清理观测数据；保留数字计数与具名 SHA-256，不接触执行参数原件。"""
    if _SENSITIVE_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {redact(str(name)): redact(item, key=str(name)) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if not isinstance(value, str):
        return value
    if key in _DIGEST_KEYS and re.fullmatch(r"[a-fA-F0-9]{64}", value):
        return value
    if key == "trigger_key" and re.fullmatch(r"R[1-6]:[A-Za-z0-9_\-:.]+", value):
        return value
    # Trigger-looking text outside the exact field/format is not a trusted identifier.
    if re.search(r"\bR[1-6]:[A-Za-z0-9_\-:.]+", value):
        return "[REDACTED]"
    original_length = len(value)
    value = redact_text(value)
    if len(value) > MAX_TRACE_VALUE:
        suffix = f"...[truncated,length={original_length}]"
        value = value[: MAX_TRACE_VALUE - len(suffix)] + suffix
    return value


class TraceWriter:
    """将总线上的每个事件持久化到 `<trace_dir>/<run_id>.jsonl`。"""

    def __init__(self, run_id: str, trace_dir: str | Path) -> None:
        self.run_id = run_id
        self.dir = Path(trace_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{run_id}.jsonl"
        self._fh = self.path.open("a", encoding="utf-8")

    def attach(self, bus: EventBus) -> Callable[[], None]:
        return bus.subscribe(self.write)

    def write(self, event: Event) -> None:
        self._fh.write(event.line() + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("skipping malformed trace line in %s", path)
    return out


class Tracer:
    """使用实际经过时间计时的嵌套 Span。"""

    def __init__(self, run_id: str, bus: EventBus | None = None) -> None:
        self.run_id = run_id
        self.bus = bus
        self.spans: list[dict[str, Any]] = []
        self._stack: list[str] = []

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[dict[str, Any]]:
        span_id = uuid.uuid4().hex[:8]
        record: dict[str, Any] = {
            "id": span_id,
            "name": name,
            "parent": self._stack[-1] if self._stack else None,
            "start": time.time(),
            "attrs": redact(attrs),
            "status": "ok",
        }
        self.spans.append(record)
        self._stack.append(span_id)
        try:
            yield record
        except Exception as exc:
            record["status"] = "error"
            record["error"] = redact(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self._stack.pop()
            record["end"] = time.time()
            record["duration_ms"] = int((record["end"] - record["start"]) * 1000)

    def timeline(self) -> list[dict[str, Any]]:
        return sorted(self.spans, key=lambda s: s["start"])

    def slowest(self, n: int = 5) -> list[dict[str, Any]]:
        finished = [s for s in self.spans if "duration_ms" in s]
        return sorted(finished, key=lambda s: s["duration_ms"], reverse=True)[:n]
