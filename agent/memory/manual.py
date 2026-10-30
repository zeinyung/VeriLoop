"""Shared policy for memory entered by a person through CLI or HTTP."""

from __future__ import annotations

from pathlib import Path

from agent.config import Settings
from agent.memory.audit import append_memory_audit
from agent.memory.backend import VALID_KINDS, VALID_STATUSES, MemoryBackend
from agent.memory.governance import MemoryGovernance, memory_project
from agent.memory.models import MemoryCandidate
from agent.memory.store import source_digest
from agent.memory.subject import SubjectResolver
from agent.observability.events import EventType
from agent.types import MemoryRecord

_KEYED_KINDS = frozenset({"preference", "project_config", "decision"})


def _scope(settings: Settings, project: str | None) -> dict[str, str]:
    if project is not None and not project.strip():
        raise ValueError("project must not be blank")
    return {
        "project": memory_project(
            settings.workspace_root,
            explicit=project if project is not None else settings.memory_project,
        )
    }


def add_user_memory(
    backend: MemoryBackend,
    settings: Settings,
    text: str,
    *,
    kind: str = "fact",
    project: str | None = None,
    subject: str | None = None,
    stability: str | None = None,
    source_path: str | None = None,
    audit_dir: str | Path | None = None,
) -> str:
    """A manual fact needs an explicit stable claim or a verified source file."""
    if kind not in VALID_KINDS:
        raise ValueError(f"kind must be one of {sorted(VALID_KINDS)}")
    if not text.strip():
        raise ValueError("memory text must not be blank")
    scope = _scope(settings, project)
    if kind in _KEYED_KINDS:
        if not (subject or "").strip():
            raise ValueError(f"{kind} memories require subject")
        candidate = MemoryCandidate.model_validate(
            {
                "kind": kind,
                "statement": text,
                "evidence_event_ids": ["manual"],
            }
        )
        resolution = SubjectResolver().resolve(
            candidate,
            explicit_subject=subject,
        )
        if resolution.outcome != "resolved" or resolution.canonical_subject is None:
            raise ValueError(f"invalid {kind} subject: {resolution.reason}")
        subject = resolution.canonical_subject
    elif subject is not None:
        raise ValueError("subject applies to keyed memory kinds only")

    if kind == "fact":
        if stability == "stable":
            if source_path is not None:
                raise ValueError("stable facts cannot also bind a source file")
        elif stability in (None, "volatile") and source_path:
            root = Path(settings.workspace_root).expanduser().resolve()
            path = (root / source_path).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("source_path must be an existing file inside workspace_root")
            scope["source_path"] = path.relative_to(root).as_posix()
            scope["source_digest"] = source_digest(path)
            stability = "volatile"
        else:
            raise ValueError("facts require stability='stable' or an existing source_path")
    elif stability is not None or source_path is not None:
        raise ValueError("stability and source_path apply to facts only")

    memory_id = MemoryGovernance(backend).add(
        text.strip(),
        kind=kind,
        scope=scope,
        source="user",
        subject=subject.strip() if subject else None,
        stability=stability,
    )
    if audit_dir is not None:
        append_memory_audit(
            audit_dir,
            EventType.MEMORY_WRITE,
            memory_id=memory_id,
            project=scope["project"],
            kind=kind,
            source="user",
        )
    return memory_id


def forget_user_memory(
    backend: MemoryBackend,
    settings: Settings,
    memory_id: str,
    *,
    project: str | None = None,
    audit_dir: str | Path | None = None,
) -> bool:
    """Forget one record only when it belongs to the selected project."""
    scope = _scope(settings, project)
    record = next(
        (
            item
            for item in backend.list(scope=scope, limit=1000)
            if item.id == memory_id
        ),
        None,
    )
    if record is None or not backend.forget(memory_id):
        return False
    if audit_dir is not None:
        append_memory_audit(
            audit_dir,
            EventType.MEMORY_FORGOTTEN,
            memory_id=memory_id,
            project=scope["project"],
            kind=record.kind,
            source="user",
        )
    return True


def browse_user_memory(
    backend: MemoryBackend,
    settings: Settings,
    *,
    project: str | None = None,
    status: str = "active",
    query: str | None = None,
    limit: int = 20,
) -> list[MemoryRecord]:
    """Administrative browse, scoped to one project and one status."""
    if status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {sorted(VALID_STATUSES)}")
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")
    scope = _scope(settings, project)
    if query:
        return backend.search(
            query, k=limit, scope=scope, statuses=[status],
        )
    return backend.list(scope=scope, statuses=[status], limit=limit)
