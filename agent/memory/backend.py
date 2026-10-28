"""记忆后端协议。

Mem0 与项目自带 pgvector 后端都要实现同一组方法，治理规则（去重、作用域、
生命周期）只依赖这份协议，不直接触达某个后端。协议方法一律显式携带作用域与
来源，避免调用方顺手写出一条没有归属的记忆。
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol, TypeAlias, runtime_checkable

from agent.types import MemoryRecord

MemoryRecordList: TypeAlias = list[MemoryRecord]

VALID_KINDS = {"lesson", "fact", "preference", "failure"}
VALID_STATUSES = {
    "pending",
    "active",
    "superseded",
    "rejected",
    "expired",
    "archived",
    "deleted",
}
VALID_SOURCES = {"user", "tool", "verified-task"}


def content_hash(text: str) -> str:
    """同一作用域内的内容指纹；用于 M2 去重，不依赖后端自带的 hash 字段。"""
    normalized = " ".join((text or "").split())
    return "sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@runtime_checkable
class MemoryBackend(Protocol):
    """记忆后端的公共契约：写入、列举、检索、更新、遗忘、统计。"""

    backend: str

    def add(
        self,
        text: str,
        *,
        kind: str = "lesson",
        scope: dict[str, Any] | None = None,
        source: str = "tool",
        subject: str | None = None,
        status: str = "active",
        metadata: dict[str, Any] | None = None,
        expires_at: datetime | None = None,
        supersedes_id: str | None = None,
    ) -> str: ...

    def list(
        self,
        *,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 20,
    ) -> MemoryRecordList: ...

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        kinds: Sequence[str] | None = None,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
    ) -> MemoryRecordList: ...

    def update(
        self,
        memory_id: str,
        *,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        text: str | None = None,
    ) -> bool: ...

    def forget(self, memory_id: str) -> bool: ...

    def stats(self) -> dict[str, Any]: ...
