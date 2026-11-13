"""Trusted project-scope construction for long-term memory."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.tools.registry import ToolContext


def memory_project(project_root: str | Path, *, explicit: str = "") -> str:
    """Return a stable project identity without involving the language model."""
    chosen = explicit.strip()
    return chosen or os.path.normcase(str(Path(project_root).expanduser().resolve()))


def run_scope(ctx: ToolContext):
    """Build the fact scope carried by one agent run."""
    from agent.memory.openviking_backend import FactScope

    explicit = ctx.memory_project or ctx.settings.memory_project
    return FactScope.project(memory_project(ctx.workspace.root, explicit=explicit))
