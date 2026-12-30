"""OpenViking long-term-memory factory and shared file hashing."""

from __future__ import annotations

from typing import Any


def build_memory_store(settings: Any | None = None):
    """Build the only supported long-term-memory backend: OpenViking."""
    from agent.config import get_settings
    from agent.memory.openviking_backend import build_openviking_backend

    settings = settings or get_settings()
    return build_openviking_backend(settings)
