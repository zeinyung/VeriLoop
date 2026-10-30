"""Read and append the minimal audit trail for governed memory operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from filelock import FileLock
from pydantic import BaseModel, ConfigDict, Field

from agent.observability.events import Event, EventType
from agent.observability.tracing import read_trace

MEMORY_AUDIT_TYPES = frozenset(
    event.value for event in EventType if event.value.startswith("memory.")
)


class MemoryAuditEntry(BaseModel):
    """A redacted memory event exposed by the administrative query surface."""

    model_config = ConfigDict(extra="forbid", strict=True)

    type: str
    run_id: str
    ts: float
    seq: int = 0
    data: dict[str, Any] = Field(default_factory=dict)


def append_memory_audit(
    trace_dir: str | Path,
    event_type: EventType,
    *,
    run_id: str = "manual",
    **data: Any,
) -> MemoryAuditEntry:
    """Append one redacted manual-operation event to the shared audit trace."""
    if event_type.value not in MEMORY_AUDIT_TYPES:
        raise ValueError(f"not a memory audit event: {event_type.value}")
    directory = Path(trace_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "memory-audit.jsonl"
    event = Event(type=event_type, run_id=run_id, data=data)
    with FileLock(f"{path}.lock"), path.open("a", encoding="utf-8") as stream:
        stream.write(event.line() + "\n")
    return MemoryAuditEntry.model_validate_json(event.line())


def read_memory_audit(
    trace_dir: str | Path,
    *,
    project: str | None = None,
    run_id: str | None = None,
    review_only: bool = False,
    limit: int = 100,
) -> list[MemoryAuditEntry]:
    """Return newest memory events from run traces and the manual audit trace."""
    if limit < 1 or limit > 500:
        raise ValueError("limit must be between 1 and 500")
    directory = Path(trace_dir)
    if not directory.is_dir():
        return []

    entries: list[MemoryAuditEntry] = []
    for path in directory.glob("*.jsonl"):
        for raw in read_trace(path):
            event_type = str(raw.get("type") or "")
            if event_type not in MEMORY_AUDIT_TYPES:
                continue
            if review_only and event_type != EventType.MEMORY_REVIEW_REQUIRED.value:
                continue
            data = raw.get("data")
            if not isinstance(data, dict):
                continue
            data = dict(data)
            if event_type == EventType.MEMORY_WRITE.value:
                data.pop("text", None)
            event_run_id = str(raw.get("run_id") or "")
            if run_id is not None and event_run_id != run_id:
                continue
            if project is not None and data.get("project") != project:
                continue
            try:
                entries.append(
                    MemoryAuditEntry(
                        type=event_type,
                        run_id=event_run_id,
                        ts=float(raw.get("ts") or 0.0),
                        seq=int(raw.get("seq") or 0),
                        data=data,
                    )
                )
            except (TypeError, ValueError):
                continue
    entries.sort(key=lambda entry: (entry.ts, entry.seq), reverse=True)
    return entries[:limit]
