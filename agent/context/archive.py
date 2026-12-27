"""Immutable text result archives; graph state carries only bounded previews and refs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from agent.config import Settings
from agent.context.budget import estimate_tokens
from agent.context.diagnostics import command_preview
from agent.errors import ToolError
from agent.redaction import sanitize_output
from agent.tool_failures import EXECUTION_TOOLS
from agent.types import ToolResult


class OutputRef(BaseModel):
    version: int = 1
    source_id: str
    key: str
    sha256: str
    bytes: int = Field(ge=0)
    chars: int = Field(ge=0)
    representation: str = "redacted_json_text"


def _safe_result(result: ToolResult) -> ToolResult:
    """Keep the pairing ID and verified archive reference intact, including on replay."""
    data = result.model_dump(mode="json")
    ref = data["metadata"].pop("context_output", None)
    safe = sanitize_output(data)
    safe["call_id"] = result.call_id
    if ref:
        safe["metadata"]["context_output"] = ref
    return ToolResult.model_validate(safe)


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

    def store(self, result: ToolResult, *, force: bool = False) -> ToolResult:
        if result.tool == "read_context_source" and result.ok:
            # The reader filters the whole source before paging. Re-filtering an
            # escaped JSON fragment could corrupt its source ID and offsets.
            return result
        if reference := result.metadata.get("context_output"):
            # A legacy preview may start halfway through a key block. Rebuild
            # excerpts from the full source, retaining replay flags and timing.
            ref = OutputRef.model_validate(reference)
            full = self.hydrate(result)
            raw = json.dumps(full.model_dump(mode="json"), ensure_ascii=False, indent=2)
            metadata = _safe_result(result).metadata
            metadata.pop("diagnostic_excerpt", None)
            full = full.model_copy(update={"metadata": metadata, "duration_ms": result.duration_ms})
            return self._preview(full, ref, raw)
        # Decide on the original size even when masking collapses a large secret.
        archive = self.settings.context_archive_enabled and (
            force
            or self.text_count(
                json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)
            )
            > self.settings.context_output_threshold
        )
        original = result
        result = _safe_result(original)
        if archive or original.content != result.content or original.error != result.error:
            from agent.graph.verification_progress import diagnostic_signature

            result.metadata.setdefault(
                "diagnostic_signature",
                diagnostic_signature(original.content if original.ok else original.error or ""),
            )
        if not archive:
            return result
        raw = json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)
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
        self._verified_text(ref)
        return self._preview(result, ref, raw)

    def _preview(self, result: ToolResult, ref: OutputRef, raw: str) -> ToolResult:
        preview_chars = max(16, (self.settings.context_output_preview_tokens - 64) // 4)

        def preview(text: str) -> str:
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
        hint = f"\n[Archived source_id={ref.source_id}; use read_context_source for more text.]"
        if result.tool in EXECUTION_TOOLS and (result.ok or result.error):
            field = "content" if result.ok else "error"
            prefix = f'\n  "{field}": "'
            text = result.content if result.ok else result.error or ""
            status = "success" if result.ok else "failed"
            code = metadata.get("exit_code")
            header = f"[{result.tool} {status} output_chars={len(text)}"
            if type(code) is int:
                header += f" exit_code={code}"
            visible, detail = command_preview(
                text,
                field_start=raw.index(prefix) + len(prefix),
                header=header + "]",
                hint=hint,
                count=self.text_count,
                budget=self.settings.context_output_preview_tokens,
            )
            if detail and not result.ok:
                metadata["diagnostic_excerpt"] = detail
            return result.model_copy(
                update={
                    "content": visible if result.ok else "",
                    "error": None if result.ok else visible,
                    "metadata": metadata,
                }
            )
        return result.model_copy(
            update={
                "content": preview(result.content) + hint,
                "error": preview(result.error) + hint if result.error else None,
                "metadata": metadata,
            }
        )

    def _verified_text(self, ref: OutputRef) -> str:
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

    def _filtered(self, ref: OutputRef) -> tuple[ToolResult, str | None]:
        # Older v1 archives may have missed credentials. Check the original bytes
        # first, then paginate the filtered view without rewriting the source.
        text = self._verified_text(ref)
        result = ToolResult.model_validate_json(text)
        safe = _safe_result(result)
        return safe, text if safe == result else None

    def read(self, ref: OutputRef) -> str:
        safe, text = self._filtered(ref)
        if text is not None:
            return text
        return json.dumps(safe.model_dump(mode="json"), ensure_ascii=False, indent=2)

    def read_body(self, ref: OutputRef) -> tuple[str, str]:
        """Return the same redacted field used for diagnostics, before JSON escaping."""
        safe, _ = self._filtered(ref)
        if safe.ok:
            return "content", safe.content
        return "error", safe.error or ""

    def hydrate(self, result: ToolResult) -> ToolResult:
        raw = result.metadata.get("context_output")
        if not raw:
            if result.tool == "read_context_source" and result.ok:
                return result
            return _safe_result(result)
        saved = ToolResult.model_validate_json(self._verified_text(OutputRef.model_validate(raw)))
        if saved.call_id != result.call_id or saved.tool != result.tool or saved.ok != result.ok:
            raise ToolError("context source result identity mismatch")
        return _safe_result(saved)
