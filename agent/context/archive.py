"""Immutable text result archives; graph state carries only bounded previews and refs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent.config import Settings
from agent.context.budget import estimate_tokens
from agent.errors import ToolError
from agent.observability.tracing import redact_text
from agent.types import ToolResult


class OutputRef(BaseModel):
    version: int = 1
    source_id: str
    key: str
    sha256: str
    bytes: int = Field(ge=0)
    chars: int = Field(ge=0)
    representation: str = "redacted_json_text"


def sanitize_output(value: Any) -> Any:
    """Redact stored result data without the trace-specific length truncation."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {
            k: (
                v
                if k in {"call_id", "tool", "workspace_digest", "evidence_id", "failure_digest"}
                else "[REDACTED]"
                if re.search(r"api.?key|password|authorization|secret", k, re.I)
                else sanitize_output(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [sanitize_output(v) for v in value]
    return value


class OutputArchive:
    def __init__(
        self, settings: Settings, run_id: str, text_count: Callable[[str], int] = estimate_tokens
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
            raise ToolError("invalid archive run identity")
        self.settings = settings
        self.run_id = run_id
        self.text_count = text_count
        self.root = settings.trace_dir.resolve() / "context" / run_id / "outputs"

    def _path(self, ref: OutputRef) -> Path:
        if ref.version != 1 or not re.fullmatch(r"[a-f0-9]{64}\.txt", ref.key):
            raise ToolError("unknown or invalid context source format")
        identity = hashlib.sha256(f"{self.run_id}\0{ref.sha256}".encode()).hexdigest()
        if ref.source_id != "out_" + identity or ref.key != ref.sha256 + ".txt":
            raise ToolError("context source identity mismatch")
        base = self.root.resolve()
        trusted = self.settings.trace_dir.resolve()
        if base != self.root or not base.is_relative_to(trusted):
            raise ToolError("context archive escapes trusted storage")
        target = (base / ref.key).resolve()
        if target.parent != base:
            raise ToolError("context source escapes archive")
        return target

    def store(self, result: ToolResult) -> ToolResult:
        if result.tool == "read_context_source":
            return result  # A bounded page must not recursively become another source.
        if result.metadata.get("context_output"):
            self.read(OutputRef.model_validate(result.metadata["context_output"]))
            return result
        if not self.settings.context_archive_enabled:
            return result
        original = result.model_dump(mode="json")
        count = self.text_count(json.dumps(original, ensure_ascii=False, indent=2))
        if count <= self.settings.context_output_threshold:
            return result
        # Classify before redaction: a huge secret-like output may collapse to a
        # short representation, but must not slip back into checkpoint inline.
        raw = json.dumps(sanitize_output(original), ensure_ascii=False, indent=2)
        body = raw.encode("utf-8")
        if len(body) > self.settings.context_archive_file_bytes:
            raise ToolError(
                "context output exceeds single archive limit; execution must not replay"
            )
        digest = hashlib.sha256(body).hexdigest()
        ref = OutputRef(
            source_id="out_" + hashlib.sha256(f"{self.run_id}\0{digest}".encode()).hexdigest(),
            key=digest + ".txt",
            sha256=digest,
            bytes=len(body),
            chars=len(raw),
        )
        target = self._path(ref)
        self.root.mkdir(parents=True, exist_ok=True)
        used = sum(p.stat().st_size for p in self.root.glob("*.txt"))
        if not target.exists() and used + len(body) > self.settings.context_archive_run_bytes:
            raise ToolError("context run archive quota exhausted; execution must not replay")
        if not target.exists():
            descriptor, name = tempfile.mkstemp(prefix="publish-", suffix=".tmp", dir=self.root)
            temporary = Path(name)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(body)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        self.read(ref)
        preview_chars = max(16, (self.settings.context_output_preview_tokens - 64) // 4)

        def preview(text: str) -> str:
            text = redact_text(text)
            if len(text) <= preview_chars:
                return text
            return text[: preview_chars // 2] + "\n...[archived]...\n" + text[-preview_chars // 2 :]

        metadata = {
            key: value
            for key, value in result.metadata.items()
            if not isinstance(value, (str, dict, list))
            or (isinstance(value, str) and len(value) <= 256)
        }
        metadata["context_output"] = ref.model_dump()
        # Preserve a program-derived diagnostic signature before discarding text.
        from agent.graph.verification_progress import diagnostic_signature

        metadata["diagnostic_signature"] = diagnostic_signature(
            result.content if result.ok else result.error or ""
        )
        hint = f"\n[Archived source_id={ref.source_id}; use read_context_source for more text.]"
        return result.model_copy(
            update={
                "content": preview(result.content) + hint,
                "error": preview(result.error) + hint if result.error else None,
                "metadata": metadata,
            }
        )

    def read(self, ref: OutputRef) -> str:
        target = self._path(ref)
        if ref.bytes > self.settings.context_archive_file_bytes:
            raise ToolError("context source exceeds allowed read size")
        try:
            with target.open("rb") as stream:
                body = stream.read(self.settings.context_archive_file_bytes + 1)
        except OSError as exc:
            raise ToolError("context source unavailable") from exc
        if len(body) != ref.bytes or hashlib.sha256(body).hexdigest() != ref.sha256:
            raise ToolError("context source missing or corrupted")
        text = body.decode("utf-8")
        if len(text) != ref.chars:
            raise ToolError("context source character count mismatch")
        return text

    def hydrate(self, result: ToolResult) -> ToolResult:
        raw = result.metadata.get("context_output")
        if not raw:
            return result
        saved = ToolResult.model_validate_json(self.read(OutputRef.model_validate(raw)))
        if saved.call_id != result.call_id or saved.tool != result.tool or saved.ok != result.ok:
            raise ToolError("context source result identity mismatch")
        return saved
