"""Mem0Backend：默认记忆后端。

Mem0 的 pgvector provider 用独立库（`aca_mem0`）承载 `memories` 表，避免与项目自己的
`memories` 表同名冲突；治理字段放进 payload，项目隔离用原生 `user_id`，写入一律
`infer=False`（不调用 LLM 抽取）。Mem0 不可用时按设计失败，不回退到其它后端。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from agent.errors import StoreError
from agent.memory import db
from agent.memory.backend import VALID_KINDS, VALID_STATUSES, content_hash
from agent.memory.embeddings import Embedder
from agent.types import MemoryRecord

log = logging.getLogger(__name__)


class Mem0Backend:
    """基于 Mem0 `Memory` 的治理后端；add/list/search/update/forget/stats。"""

    backend = "mem0"

    def __init__(self, settings: Any, embedder: Embedder) -> None:
        self.settings = settings
        self.embedder = embedder
        self.collection = settings.mem0_collection
        # Mem0 的 search/get_all 要求 filters 至少含 user_id/agent_id/run_id 之一；
        # user_id 承载项目作用域，agent_id 作为跨项目列举的稳定键。
        self.agent_id = "aca"
        self._memory = self._build(settings, embedder)

    @staticmethod
    def _build(settings: Any, embedder: Embedder) -> Any:
        try:
            from mem0 import Memory
        except ImportError as exc:  # pragma: no cover - 依赖已在 requirements 声明
            raise StoreError(
                "mem0ai is not installed; run `pip install -r requirements.txt`"
            ) from exc

        db.ensure_database(settings.mem0_database_url)
        parts = urlsplit(settings.mem0_database_url)
        config = {
            "vector_store": {
                "provider": "pgvector",
                "config": {
                    "dbname": parts.path.lstrip("/"),
                    "collection_name": settings.mem0_collection,
                    "embedding_model_dims": embedder.dim,
                    "user": parts.username or "",
                    "password": parts.password or "",
                    "host": parts.hostname or "localhost",
                    "port": parts.port or 5432,
                    "diskann": False,
                    "hnsw": True,
                },
            },
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": settings.embedding_model,
                    "api_key": "tei",
                    "openai_base_url": settings.embedding_base_url,
                    "embedding_dims": embedder.dim,
                },
            },
            # infer=False 时不会调用 LLM；这里只满足 Mem0 的构造要求。
            "llm": {
                "provider": "openai",
                "config": {"model": settings.model, "api_key": "unused"},
            },
        }
        try:
            return Memory.from_config(config)
        except Exception as exc:  # noqa: BLE001 - Mem0 可能抛多种初始化异常
            raise StoreError(
                "cannot initialise the mem0 backend; check the separate database, "
                f"pgvector and the embedding service: {exc}"
            ) from exc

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
    ) -> str:
        project = (scope or {}).get("project")
        if not project:
            raise ValueError("memory writes require a scope.project")
        kind = kind if kind in VALID_KINDS else "lesson"
        status = status if status in VALID_STATUSES else "active"
        payload = {
            **(metadata or {}),
            "kind": kind,
            "status": status,
            "scope": dict(scope or {}),
            "source": source,
            "content_hash": content_hash(text),
            "subject": subject,
            "supersedes": supersedes_id,
        }
        options: dict[str, Any] = {
            "user_id": str(project),
            "agent_id": self.agent_id,
            "metadata": payload,
            "infer": False,
        }
        if payload.get("run_id"):
            options["run_id"] = str(payload["run_id"])
        if expires_at is not None:
            # Mem0 的 expiration_date 只接受 YYYY-MM-DD，ISO 时间戳会抛 ValueError。
            options["expiration_date"] = expires_at.astimezone(UTC).strftime("%Y-%m-%d")
        result = self._memory.add([{"role": "user", "content": text}], **options)
        rows = (result or {}).get("results") or []
        if not rows:
            raise StoreError("mem0 did not return an id for the new memory")
        return str(rows[0]["id"])

    def list(
        self,
        *,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        filters = self._filters(scope, statuses)
        result = self._memory.get_all(filters=filters or None, top_k=max(limit, 1))
        records = [self._record(row) for row in (result or {}).get("results", [])]
        if statuses and len(statuses) > 1:
            records = [
                record for record in records if record.metadata.get("status") in statuses
            ]
        return records[:limit]

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        kinds: Sequence[str] | None = None,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
    ) -> list[MemoryRecord]:
        active = tuple(statuses) if statuses else ("active",)
        filters = self._filters(scope, active)
        result = self._memory.search(
            query, filters=filters or None, top_k=max(k * 3, 1)
        )
        records = [self._record(row) for row in (result or {}).get("results", [])]
        records = [
            record for record in records if record.metadata.get("status") in active
        ]
        if kinds:
            records = [record for record in records if record.kind in kinds]
        records.sort(key=lambda record: record.score, reverse=True)
        top = records[:k]
        if top:
            self._touch(top)
        return top

    def update(
        self,
        memory_id: str,
        *,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        text: str | None = None,
    ) -> bool:
        payload = dict(metadata or {})
        if status is not None:
            payload["status"] = status
        if not payload and text is None:
            return False
        try:
            self._memory.update(memory_id, text=text, metadata=payload or None)
        except Exception as exc:  # noqa: BLE001 - 后端故障只让本次更新失败
            log.warning("mem0 update failed for %s: %s", memory_id, exc)
            return False
        return True

    def forget(self, memory_id: str) -> bool:
        try:
            self._memory.delete(memory_id)
        except Exception as exc:  # noqa: BLE001 - 后端故障只让本次遗忘失败
            log.warning("mem0 delete failed for %s: %s", memory_id, exc)
            return False
        return True

    # -- 兼容现有 MemoryStore 调用方（CLI/API/工具） ----------------------
    # 治理接口是 add/list/search/update/forget；P3-6 把调用方切到治理接口后，
    # 这两个薄封装可以删除。它们不引入新的检索语义，只是转发。

    def write(
        self,
        text: str,
        kind: str = "lesson",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        payload = dict(metadata or {})
        scope = payload.get("scope") or {
            "project": str(payload.get("project", "default"))
        }
        return self.add(
            text,
            kind=kind,
            scope=scope,
            source=str(payload.get("source", "tool")),
            metadata=payload,
        )

    def recent(self, limit: int = 20) -> list[MemoryRecord]:
        return self.list(limit=limit)

    def stats(self) -> dict[str, Any]:
        result = self._memory.get_all(
            filters={"agent_id": self.agent_id}, top_k=1000
        )
        rows = (result or {}).get("results", [])
        by_status: dict[str, int] = {}
        for row in rows:
            status = (row.get("metadata") or {}).get("status", "unknown")
            by_status[status] = by_status.get(status, 0) + 1
        return {
            "backend": self.backend,
            "count": len(rows),
            "by_status": by_status,
            "collection": self.collection,
        }

    def _touch(self, records: list[MemoryRecord]) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        for record in records:
            merged = {
                **record.metadata,
                "use_count": int(record.metadata.get("use_count", 0)) + 1,
                "last_used_at": now,
            }
            try:
                self._memory.update(record.id, metadata=merged)
            except Exception as exc:  # noqa: BLE001 - 命中统计失败不影响召回
                log.debug("mem0 touch failed for %s: %s", record.id, exc)

    def _filters(
        self, scope: dict[str, Any] | None, statuses: Sequence[str] | None
    ) -> dict[str, Any]:
        filters: dict[str, Any] = {"agent_id": self.agent_id}
        project = (scope or {}).get("project")
        if project:
            filters["user_id"] = str(project)
        if statuses and len(statuses) == 1:
            filters["status"] = statuses[0]
        return filters

    @staticmethod
    def _record(row: dict[str, Any]) -> MemoryRecord:
        metadata = dict(row.get("metadata") or {})
        if row.get("run_id") is not None:
            metadata["run_id"] = str(row["run_id"])
        return MemoryRecord(
            id=str(row.get("id", "")),
            kind=str(metadata.get("kind", "lesson")),
            text=str(row.get("memory", "")),
            score=float(row.get("score") or 0.0),
            created_at=_epoch(row.get("created_at")),
            metadata=metadata,
        )


def _epoch(value: Any) -> float:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
