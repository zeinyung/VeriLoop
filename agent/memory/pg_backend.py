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
from typing import Any, TypeAlias

from agent.errors import StoreError
from agent.memory import db
from agent.memory.backend import (
    content_hash,
    prepare_memory_write,
)
from agent.memory.embeddings import Embedder
from agent.memory.store import rank_memory
from agent.types import MemoryRecord

log = logging.getLogger(__name__)

DEFAULT_STATUSES = ("active",)
MemoryRecordList: TypeAlias = list[MemoryRecord]
WhereClauses: TypeAlias = list[str]
QueryParameters: TypeAlias = list[Any]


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
        memory_id = f"mem_{uuid.uuid4().hex[:12]}"
        vector = db.vector_literal(self.embedder.embed([text])[0])
        with db.connect(self.url) as conn:
            result = conn.execute(
                """
                INSERT INTO memories (
                    id, kind, text, embedding, metadata, run_id, scope, status,
                    source, content_hash, subject, supersedes_id, expires_at,
                    schema_version, identity_mode, canonical_subject, candidate_id,
                    idempotency_key, evidence_event_ids, gate_decision, gate_reasons,
                    problem_signature, action, outcome, environment
                ) VALUES (
                    %s, %s, %s, %s::vector, %s::jsonb, %s, %s::jsonb, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s::jsonb, %s, %s::jsonb, %s, %s, %s, %s::jsonb
                )
                ON CONFLICT DO NOTHING
                RETURNING id
                """,
                (
                    memory_id,
                    write.kind,
                    write.text,
                    vector,
                    json.dumps(write.metadata),
                    write.metadata.get("run_id"),
                    json.dumps(write.scope),
                    write.status,
                    write.source,
                    write.metadata["content_hash"],
                    write.subject,
                    write.supersedes_id,
                    write.expires_at,
                    write.schema_version,
                    write.identity_mode,
                    write.canonical_subject,
                    write.candidate_id,
                    write.idempotency_key,
                    json.dumps(write.evidence_event_ids),
                    write.gate_decision,
                    json.dumps(write.gate_reasons),
                    write.problem_signature,
                    write.action,
                    write.outcome,
                    json.dumps(write.environment),
                ),
            ).fetchone()
            if result is not None:
                return str(result[0])
            existing = self._find_write_key(
                conn,
                project=write.project,
                candidate_id=write.candidate_id,
                idempotency_key=write.idempotency_key,
            )
        if existing is None:
            raise StoreError("memory insert conflicted without an idempotency match")
        return existing

    def list(
        self,
        *,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 20,
    ) -> MemoryRecordList:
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
    ) -> MemoryRecordList:
        vector = db.vector_literal(self.embedder.embed([query])[0])
        where, params = self._filters(scope, statuses or DEFAULT_STATUSES)
        # 迁移前记录没有 Write Gate 身份，仍可管理查询，但不进入默认召回。
        where.append("schema_version IS NOT NULL")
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

    def activate_pending(
        self,
        memory_id: str,
        *,
        supersedes_id: str | None,
        evidence_ids: Sequence[str],
    ) -> bool:
        """在一个 PostgreSQL 事务中激活候选并替换旧 keyed 记录。"""
        with db.connect(self.url) as conn:
            candidate = conn.execute(
                """
                SELECT status, supersedes_id, scope ->> 'project'
                FROM memories WHERE id = %s FOR UPDATE
                """,
                (memory_id,),
            ).fetchone()
            if (
                candidate is None
                or candidate[0] != "pending"
                or candidate[1] != supersedes_id
            ):
                return False
            if supersedes_id is not None:
                previous = conn.execute(
                    """
                    SELECT status, scope ->> 'project'
                    FROM memories WHERE id = %s FOR UPDATE
                    """,
                    (supersedes_id,),
                ).fetchone()
                if (
                    previous is None
                    or previous[0] != "active"
                    or previous[1] != candidate[2]
                ):
                    return False
                conn.execute(
                    """
                    UPDATE memories
                    SET status = 'superseded',
                        metadata = metadata || '{"status":"superseded"}'::jsonb
                    WHERE id = %s
                    """,
                    (supersedes_id,),
                )
            result = conn.execute(
                """
                UPDATE memories
                SET status = 'active', metadata = metadata || %s::jsonb
                WHERE id = %s
                """,
                (json.dumps({"status": "active", "evidence_ids": list(evidence_ids)}), memory_id),
            )
        return bool(getattr(result, "rowcount", 0))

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

    def _touch(self, ids: Sequence[str]) -> None:
        with db.connect(self.url) as conn:
            conn.execute(
                "UPDATE memories SET use_count = use_count + 1, last_used_at = now() "
                "WHERE id = ANY(%s)",
                (ids,),
            )

    @staticmethod
    def _find_write_key(
        conn: Any,
        *,
        project: str,
        candidate_id: str | None,
        idempotency_key: str | None,
    ) -> str | None:
        if candidate_id is None and idempotency_key is None:
            return None
        rows = conn.execute(
            """
            SELECT id FROM memories
            WHERE scope ->> 'project' = %s
              AND status IN ('pending', 'active', 'superseded')
              AND (candidate_id = %s OR idempotency_key = %s)
            """,
            (project, candidate_id, idempotency_key),
        ).fetchall()
        ids = {str(row[0]) for row in rows}
        if len(ids) > 1:
            raise StoreError(
                "candidate_id and idempotency_key identify different memories"
            )
        return next(iter(ids), None)

    @staticmethod
    def _filters(
        scope: dict[str, Any] | None, statuses: Sequence[str] | None
    ) -> tuple[WhereClauses, QueryParameters]:
        where: WhereClauses = []
        params: QueryParameters = []
        if statuses:
            where.append("status = ANY(%s)")
            params.append(list(statuses))
        if scope:
            where.append("scope @> %s::jsonb")
            params.append(json.dumps(dict(scope)))
        return where, params
