"""PgMemoryBackend：回滚路径的记忆后端。

复用现有 pgvector 连接层与排序公式，把作用域、状态、来源、内容指纹等治理字段
写成独立列（而不是只塞进 JSONB），这样作用域过滤与状态过滤都能走索引，
Mem0 后端在 P3-2 里再把同样的契约映射到 payload。
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from agent.memory import db
from agent.memory.backend import (
    VALID_KINDS,
    VALID_STATUSES,
    content_hash,
)
from agent.memory.embeddings import Embedder
from agent.memory.store import rank_memory
from agent.types import MemoryRecord

log = logging.getLogger(__name__)

DEFAULT_STATUSES = ("active",)


class PgMemoryBackend:
    """基于治理列的 pgvector 后端；写入必须带作用域与来源。"""

    backend = "pg"

    def __init__(self, url: str, embedder: Embedder) -> None:
        self.url = url
        self.embedder = embedder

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
        if not (scope or {}).get("project"):
            raise ValueError("memory writes require a scope.project")
        kind = kind if kind in VALID_KINDS else "lesson"
        status = status if status in VALID_STATUSES else "active"
        memory_id = f"mem_{uuid.uuid4().hex[:12]}"
        digest = content_hash(text)
        payload = {
            **(metadata or {}),
            "scope": dict(scope or {}),
            "source": source,
            "content_hash": digest,
            "subject": subject,
            "status": status,
            "supersedes": supersedes_id,
        }
        vector = db.vector_literal(self.embedder.embed([text])[0])
        with db.connect(self.url) as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    id, kind, text, embedding, metadata, run_id, scope, status,
                    source, content_hash, subject, supersedes_id, expires_at
                ) VALUES (
                    %s, %s, %s, %s::vector, %s::jsonb, %s, %s::jsonb, %s,
                    %s, %s, %s, %s, %s
                )
                """,
                (
                    memory_id,
                    kind,
                    text,
                    vector,
                    json.dumps(payload),
                    payload.get("run_id"),
                    json.dumps(dict(scope or {})),
                    status,
                    source,
                    digest,
                    subject,
                    supersedes_id,
                    expires_at,
                ),
            )
        return memory_id

    def list(
        self,
        *,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        sql = (
            "SELECT id, kind, text, metadata, EXTRACT(EPOCH FROM created_at) "
            "FROM memories"
        )
        where, params = self._filters(scope, statuses)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at DESC LIMIT %s"
        params.append(limit)
        with db.connect(self.url) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            MemoryRecord(
                id=row[0],
                kind=row[1],
                text=row[2],
                metadata=row[3] or {},
                created_at=float(row[4]),
            )
            for row in rows
        ]

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        kinds: Sequence[str] | None = None,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
    ) -> list[MemoryRecord]:
        vector = db.vector_literal(self.embedder.embed([query])[0])
        where, params = self._filters(scope, statuses or DEFAULT_STATUSES)
        if kinds:
            where.append("kind = ANY(%s)")
            params.append(list(kinds))
        sql = (
            "SELECT id, kind, text, metadata, EXTRACT(EPOCH FROM created_at), "
            "use_count, 1 - (embedding <=> %s::vector) AS similarity FROM memories"
        )
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params = [vector, *params, vector, k * 3]
        with db.connect(self.url) as conn:
            rows = conn.execute(sql, params).fetchall()

        now = time.time()
        records = [
            MemoryRecord(
                id=row[0],
                kind=row[1],
                text=row[2],
                metadata=row[3] or {},
                created_at=float(row[4]),
                score=rank_memory(float(row[6]), now - float(row[4]), int(row[5])),
            )
            for row in rows
        ]
        records.sort(key=lambda record: record.score, reverse=True)
        top = records[:k]
        if top:
            self._touch([record.id for record in top])
        return top

    def update(
        self,
        memory_id: str,
        *,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        text: str | None = None,
    ) -> bool:
        assignments: list[str] = []
        params: list[Any] = []
        if status is not None:
            assignments.append("status = %s")
            params.append(status)
            # 列与 payload 同步，Mem0 后端将来按 payload 读同一字段。
            assignments.append("metadata = metadata || %s::jsonb")
            params.append(json.dumps({"status": status}))
        if metadata is not None:
            assignments.append("metadata = metadata || %s::jsonb")
            params.append(json.dumps(metadata))
        if text is not None:
            assignments.append("text = %s")
            params.append(text)
            assignments.append("embedding = %s::vector")
            params.append(db.vector_literal(self.embedder.embed([text])[0]))
            assignments.append("content_hash = %s")
            params.append(content_hash(text))
        if not assignments:
            return False
        params.append(memory_id)
        with db.connect(self.url) as conn:
            result = conn.execute(
                "UPDATE memories SET " + ", ".join(assignments) + " WHERE id = %s",
                params,
            )
        return bool(getattr(result, "rowcount", 0))

    def forget(self, memory_id: str) -> bool:
        with db.connect(self.url) as conn:
            result = conn.execute("DELETE FROM memories WHERE id = %s", (memory_id,))
        return bool(getattr(result, "rowcount", 0))

    # -- 兼容现有 MemoryStore 调用方（CLI/API/工具） ----------------------
    # 与 Mem0Backend 对称的薄封装；调用方切到治理接口后可以删除。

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
        with db.connect(self.url) as conn:
            rows = conn.execute(
                "SELECT status, count(*) FROM memories GROUP BY status"
            ).fetchall()
        by_status = {row[0]: int(row[1]) for row in rows}
        return {
            "backend": self.backend,
            "count": sum(by_status.values()),
            "by_status": by_status,
        }

    def _touch(self, ids: list[str]) -> None:
        with db.connect(self.url) as conn:
            conn.execute(
                "UPDATE memories SET use_count = use_count + 1, last_used_at = now() "
                "WHERE id = ANY(%s)",
                (ids,),
            )

    @staticmethod
    def _filters(
        scope: dict[str, Any] | None, statuses: Sequence[str] | None
    ) -> tuple[list[str], list[Any]]:
        where: list[str] = []
        params: list[Any] = []
        if statuses:
            where.append("status = ANY(%s)")
            params.append(list(statuses))
        if scope:
            where.append("scope @> %s::jsonb")
            params.append(json.dumps(dict(scope)))
        return where, params
