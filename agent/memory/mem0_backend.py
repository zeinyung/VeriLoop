"""Mem0Backend：旧 mem0 后端（仅保留为只读导出与回滚对照）。

默认运行后端已经是 OpenViking；`mem0ai` 不再是默认依赖（`pip install -e ".[legacy-mem0]"`）。
本模块只用于批次 C 的"只读导出旧数据"与故障回滚对照，**不参与新写入路径**。

Mem0 的 pgvector provider 用独立库（`aca_mem0`）承载 `memories` 表，避免与项目自己的
`memories` 表同名冲突；治理字段放进 payload，项目隔离用原生 `user_id`，写入一律
`infer=False`（不调用 LLM 抽取）。Mem0 不可用时按设计失败，不回退到其它后端。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, TypeAlias
from urllib.parse import urlsplit

from agent.errors import StoreError
from agent.memory import db
from agent.memory.backend import IDEMPOTENCY_BLOCKING_STATUSES, prepare_memory_write
from agent.memory.embeddings import Embedder
from agent.types import MemoryRecord

log = logging.getLogger(__name__)

MemoryRecordList: TypeAlias = list[MemoryRecord]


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
        except ImportError as exc:  # pragma: no cover - 旧后端是可选依赖
            raise StoreError(
                "mem0ai is optional now (legacy read-only export only); install it with "
                '`pip install -e ".[legacy-mem0]"`, or use the OpenViking backend'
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
        write = prepare_memory_write(
            text,
            kind=kind,
            scope=scope,
            source=source,
            subject=subject,
            status=status,
            metadata=metadata,
            expires_at=expires_at,
            supersedes_id=supersedes_id,
        )
        existing = self._find_write_key(
            project=write.project,
            candidate_id=write.candidate_id,
            idempotency_key=write.idempotency_key,
        )
        if existing is not None:
            return existing
        payload = {**write.metadata, "kind": write.kind}
        options: dict[str, Any] = {
            "user_id": write.project,
            "agent_id": self.agent_id,
            "metadata": payload,
            "infer": False,
        }
        if payload.get("run_id"):
            options["run_id"] = str(payload["run_id"])
        if write.expires_at is not None:
            # Mem0 的 expiration_date 只接受 YYYY-MM-DD，ISO 时间戳会抛 ValueError。
            options["expiration_date"] = write.expires_at.astimezone(UTC).strftime(
                "%Y-%m-%d"
            )
        result = self._memory.add(
            [{"role": "user", "content": write.text}], **options
        )
        rows = (result or {}).get("results") or []
        if not rows:
            raise StoreError("mem0 did not return an id for the new memory")
        return str(rows[0]["id"])

    def _find_write_key(
        self,
        *,
        project: str,
        candidate_id: str | None,
        idempotency_key: str | None,
    ) -> str | None:
        """Mem0 无原子唯一约束；单实例写入前按同一项目检查幂等键。"""
        if candidate_id is None and idempotency_key is None:
            return None
        matches: set[str] = set()
        for status in IDEMPOTENCY_BLOCKING_STATUSES:
            for field, value in (
                ("candidate_id", candidate_id),
                ("idempotency_key", idempotency_key),
            ):
                result = self._memory.get_all(
                    filters={
                        "agent_id": self.agent_id,
                        "user_id": project,
                        "status": status,
                        field: value,
                    },
                    top_k=2,
                )
                matches.update(
                    str(row["id"]) for row in (result or {}).get("results", [])
                )
        if len(matches) > 1:
            raise StoreError(
                "candidate_id and idempotency_key identify different memories"
            )
        return next(iter(matches), None)

    def list(
        self,
        *,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 20,
    ) -> MemoryRecordList:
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
    ) -> MemoryRecordList:
        active = tuple(statuses) if statuses else ("active",)
        filters = self._filters(scope, active)
        result = self._memory.search(
            query, filters=filters or None, top_k=max(k * 3, 1)
        )
        records = [self._record(row) for row in (result or {}).get("results", [])]
        records = [
            record
            for record in records
            if record.metadata.get("status") in active
            and record.metadata.get("schema_version") is not None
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

    def activate_pending(
        self,
        memory_id: str,
        *,
        supersedes_id: str | None,
        evidence_ids: Sequence[str],
    ) -> bool:
        """Mem0 无跨记录事务；失败时恢复候选状态，不伪装原子性。"""
        if not self.update(
            memory_id,
            status="active",
            metadata={"evidence_ids": list(evidence_ids)},
        ):
            return False
        if supersedes_id is None or self.update(supersedes_id, status="superseded"):
            return True
        self.update(memory_id, status="pending")
        raise StoreError(f"cannot supersede active memory {supersedes_id}")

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

    def _touch(self, records: MemoryRecordList) -> None:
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
