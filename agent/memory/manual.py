"""Shared policy for memory entered by a person through CLI or HTTP."""

from __future__ import annotations

from pathlib import Path

from agent.config import Settings
from agent.memory.backend import VALID_KINDS, VALID_STATUSES, MemoryBackend
from agent.memory.governance import MemoryGovernance, memory_project
from agent.memory.store import source_digest
from agent.types import MemoryRecord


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
) -> str:
    """A manual fact needs an explicit stable claim or a verified source file."""
    if kind not in VALID_KINDS:
        raise ValueError(f"kind must be one of {sorted(VALID_KINDS)}")
    if not text.strip():
        raise ValueError("memory text must not be blank")
    scope = _scope(settings, project)
    if kind == "preference":
        if not (subject or "").strip():
            raise ValueError("preferences require subject")
    elif subject is not None:
        raise ValueError("subject applies to preferences only")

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

    return MemoryGovernance(backend).add(
        text.strip(),
        kind=kind,
        scope=scope,
        source="user",
        subject=subject.strip() if subject else None,
        stability=stability,
    )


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
