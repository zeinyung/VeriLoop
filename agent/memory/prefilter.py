"""长期记忆提取前的确定性事件预筛。"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, get_args

from pydantic import BaseModel, ConfigDict, Field

from agent.observability.tracing import redact

MemoryEventType: TypeAlias = Literal[
    "user.preference_explicit",
    "project.config_observed",
    "decision.accepted",
    "tool.completed",
    "tool.failed",
    "verification.recorded",
    "recovery.succeeded",
    "completion.decided",
]
DropReason: TypeAlias = Literal[
    "unknown_event_type",
    "unsafe_path",
    "non_json_payload",
    "noise_only",
    "missing_result",
    "duplicate_event",
]

ALLOWED_MEMORY_EVENT_TYPES = frozenset(get_args(MemoryEventType))

_NOISE_KEYS = frozenset(
    {
        "attempt_id",
        "elapsed_ms",
        "ended_at",
        "heartbeat",
        "percent",
        "progress",
        "request_id",
        "session_id",
        "span_id",
        "started_at",
        "timestamp",
        "trace_id",
        "ts",
    }
)
_RESULT_KEYS = frozenset(
    {"error", "evidence_id", "exit_code", "outcome", "result", "status", "summary"}
)
_SECONDARY_SENSITIVE_KEY = re.compile(
    r"credential|cookie|private[_-]?key|request[_-]?(?:body|headers?)|session[_-]?token",
    re.I,
)
_PATH_KEY = re.compile(r"(?:^|_)(?:file|filename|path)$", re.I)
_SENSITIVE_PATH = re.compile(
    r"(?:^|/)(?:\.env(?:\.[^/]*)?|credentials(?:\.json)?|id_(?:rsa|ed25519)|[^/]+\.(?:key|p12|pem|pfx))$",
    re.I,
)
_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.I)
_ENV_ASSIGNMENT_LINE = re.compile(r"(?m)^[A-Za-z_][A-Za-z0-9_]*\s*=")
_WINDOWS_ABSOLUTE = re.compile(r"^[a-z]:/", re.I)


class MemoryContract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class MemoryEvent(MemoryContract):
    """程序注入作用域和来源的原始记忆事件。"""

    event_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    project: str = Field(min_length=1)
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    event_type: str = Field(min_length=1)
    payload: dict[str, Any]
    verification_id: str | None = None
    source_path: str | None = None
    source_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class PrefilteredMemoryEvent(MemoryEvent):
    """已脱敏、去噪并限制大小的提取器输入事件。"""

    payload_truncated: bool = False


@dataclass(frozen=True, slots=True)
class DroppedMemoryEvent:
    event_id: str
    reason: DropReason


@dataclass(frozen=True, slots=True)
class PrefilteredMemoryBatch:
    run_id: str | None
    project: str | None
    events: tuple[PrefilteredMemoryEvent, ...]
    dropped: tuple[DroppedMemoryEvent, ...]
    idempotency_key: str | None


class MemoryEventPrefilter:
    """把同一 run/project 的事件批次转换为安全的结构化模型输入。"""

    def __init__(self, *, max_payload_chars: int = 6_000) -> None:
        if max_payload_chars < 128:
            raise ValueError("max_payload_chars must be at least 128")
        self.max_payload_chars = max_payload_chars

    def prepare(
        self,
        events: list[MemoryEvent],
        *,
        extractor_schema_version: str,
    ) -> PrefilteredMemoryBatch:
        if not extractor_schema_version:
            raise ValueError("extractor_schema_version is required")
        if not events:
            return PrefilteredMemoryBatch(None, None, (), (), None)

        run_id = events[0].run_id
        project = events[0].project
        if any(event.run_id != run_id or event.project != project for event in events):
            raise ValueError("memory event batches must contain one run and project")

        kept: list[PrefilteredMemoryEvent] = []
        dropped: list[DroppedMemoryEvent] = []
        fingerprints: set[str] = set()
        for event in sorted(events, key=lambda item: (item.timestamp, item.event_id)):
            result = self._prepare_event(event)
            if isinstance(result, str):
                dropped.append(DroppedMemoryEvent(event.event_id, result))
                continue
            prepared = result
            fingerprint = _event_fingerprint(prepared)
            if fingerprint in fingerprints:
                dropped.append(DroppedMemoryEvent(event.event_id, "duplicate_event"))
                continue
            fingerprints.add(fingerprint)
            kept.append(prepared)

        event_ids = sorted(event.event_id for event in kept)
        key_input = "\0".join((run_id, ",".join(event_ids), extractor_schema_version))
        idempotency_key = hashlib.sha256(key_input.encode("utf-8")).hexdigest()
        return PrefilteredMemoryBatch(
            run_id,
            project,
            tuple(kept),
            tuple(dropped),
            idempotency_key,
        )

    def _prepare_event(self, event: MemoryEvent) -> PrefilteredMemoryEvent | DropReason:
        if event.event_type not in ALLOWED_MEMORY_EVENT_TYPES:
            return "unknown_event_type"
        if _event_has_unsafe_path(event):
            return "unsafe_path"
        try:
            json.dumps(event.payload, ensure_ascii=False)
        except (TypeError, ValueError):
            return "non_json_payload"

        payload = _remove_noise(event.payload)
        if not payload:
            return "noise_only"
        if event.event_type in {"tool.completed", "tool.failed"} and not (
            _RESULT_KEYS & payload.keys()
        ):
            return "missing_result"

        redacted = redact(payload)
        if not isinstance(redacted, dict):
            return "non_json_payload"
        safe_payload = _secondary_redact(redacted)
        limited_payload, truncated = _limit_payload(safe_payload, self.max_payload_chars)
        prepared = PrefilteredMemoryEvent.model_validate(
            {
                **event.model_dump(),
                "payload": limited_payload,
                "payload_truncated": truncated,
            }
        )
        return prepared


def _remove_noise(value: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, item in value.items():
        if key.lower() in _NOISE_KEYS:
            continue
        if isinstance(item, dict):
            nested = _remove_noise(item)
            if nested:
                cleaned[key] = nested
        else:
            cleaned[key] = item
    return cleaned


def _secondary_redact(value: Any, *, key: str = "") -> Any:
    if _SECONDARY_SENSITIVE_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(name): _secondary_redact(item, key=str(name)) for name, item in value.items()}
    if isinstance(value, list):
        return [_secondary_redact(item) for item in value]
    if isinstance(value, str) and (
        _PRIVATE_KEY.search(value) or len(_ENV_ASSIGNMENT_LINE.findall(value)) >= 2
    ):
        return "[REDACTED]"
    return value


def _limit_payload(payload: dict[str, Any], limit: int) -> tuple[dict[str, Any], bool]:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if len(text) <= limit:
        return payload, False
    marker = f"...[truncated,length={len(text)}]"
    preview_chars = limit - len(marker)
    while True:
        limited = {"payload_preview": text[:preview_chars] + marker}
        encoded = json.dumps(limited, ensure_ascii=False, separators=(",", ":"))
        excess = len(encoded) - limit
        if excess <= 0:
            return limited, True
        preview_chars = max(0, preview_chars - excess)


def _event_has_unsafe_path(event: MemoryEvent) -> bool:
    if event.source_path is not None and _is_unsafe_path(event.source_path):
        return True
    return _payload_has_unsafe_path(event.payload)


def _payload_has_unsafe_path(value: Any, *, key: str = "") -> bool:
    if isinstance(value, dict):
        return any(
            _payload_has_unsafe_path(item, key=str(name)) for name, item in value.items()
        )
    if isinstance(value, list):
        return any(_payload_has_unsafe_path(item, key=key) for item in value)
    return isinstance(value, str) and bool(_PATH_KEY.search(key)) and _is_unsafe_path(value)


def _is_unsafe_path(value: str) -> bool:
    path = value.strip().replace("\\", "/")
    parts = path.split("/")
    return (
        path.startswith("/")
        or bool(_WINDOWS_ABSOLUTE.match(path))
        or ".." in parts
        or bool(_SENSITIVE_PATH.search(path))
    )


def _event_fingerprint(event: PrefilteredMemoryEvent) -> str:
    content = {
        "event_type": event.event_type,
        "payload": event.payload,
        "verification_id": event.verification_id,
        "source_path": event.source_path,
        "source_digest": event.source_digest,
    }
    encoded = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
