"""长期记忆。

Agent 可选择记住的内容被刻意限制为：经验教训、有关代码库的持久事实，以及不应重复的
失败。对话记录不属于记忆，而是保存在磁盘上的追踪数据。

召回分数以相似度为主，并加入少量时效性与实用性加成，因此持续证明有用的记忆会排在
只写入一次、此后从未使用的记忆之前。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import uuid
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, TypeAlias, runtime_checkable

from agent.memory import db
from agent.memory.backend import VALID_KINDS, MemoryBackend, content_hash
from agent.memory.embeddings import Embedder, cosine
from agent.types import MemoryRecord

log = logging.getLogger(__name__)

MemoryRecordList: TypeAlias = list[MemoryRecord]

HALF_LIFE_DAYS = 45.0


def _recency_weight(age_seconds: float) -> float:
    days = max(age_seconds, 0.0) / 86_400.0
    return 0.5 ** (days / HALF_LIFE_DAYS)


def rank_memory(similarity: float, age_seconds: float, use_count: int) -> float:
    """记忆排序：相似度为主，时效与实用性为辅；治理后端复用同一公式。"""
    recency = _recency_weight(age_seconds)
    usefulness = math.log1p(use_count) / 4.0
    return round(0.80 * similarity + 0.12 * recency + 0.08 * min(usefulness, 1.0), 6)


def source_digest(path: str | Path) -> str:
    """文件原始字节的 sha256；与索引侧同一口径，换行归一化不能替代。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@runtime_checkable
class MemoryStore(Protocol):
    def write(self, text: str, kind: str = "lesson",
              metadata: dict[str, Any] | None = None) -> str: ...

    def search(self, query: str, k: int = 5, kinds: list[str] | None = None
               ) -> list[MemoryRecord]: ...

    def recent(self, limit: int = 20) -> list[MemoryRecord]: ...

    def stats(self) -> dict[str, Any]: ...

    def forget(self, memory_id: str) -> bool: ...


class InMemoryStore:
    """进程内存储，用于测试以及 Postgres 不可用时的回退。"""

    backend = "in-memory"

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._rows: dict[str, dict[str, Any]] = {}

    def write(self, text: str, kind: str = "lesson",
              metadata: dict[str, Any] | None = None) -> str:
        kind = kind if kind in VALID_KINDS else "lesson"
        memory_id = f"mem_{uuid.uuid4().hex[:12]}"
        self._rows[memory_id] = {
            "id": memory_id,
            "kind": kind,
            "text": text,
            "embedding": self.embedder.embed([text])[0],
            "metadata": metadata or {},
            "created_at": time.time(),
            "use_count": 0,
        }
        return memory_id

    def add(
        self, text: str, *, kind: str = "lesson",
        scope: dict[str, Any] | None = None, source: str = "tool",
        subject: str | None = None, status: str = "active",
        metadata: dict[str, Any] | None = None,
        expires_at: datetime | None = None,
        supersedes_id: str | None = None,
    ) -> str:
        """Implement the governance backend contract for local runs and tests."""
        if not (scope or {}).get("project"):
            raise ValueError("memory writes require a scope.project")
        payload = {
            **(metadata or {}), "scope": dict(scope or {}), "source": source,
            "subject": subject, "status": status, "content_hash": content_hash(text),
            "supersedes": supersedes_id,
        }
        if expires_at is not None:
            payload["expires_at"] = expires_at.isoformat()
        return self.write(text, kind=kind, metadata=payload)

    def list(
        self, *, scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None, limit: int = 20,
    ) -> MemoryRecordList:
        rows = sorted(self._rows.values(), key=lambda row: row["created_at"], reverse=True)
        return [self._record(row) for row in rows if self._matches(row, scope, statuses)][:limit]

    def update(
        self, memory_id: str, *, status: str | None = None,
        metadata: dict[str, Any] | None = None, text: str | None = None,
    ) -> bool:
        row = self._rows.get(memory_id)
        if row is None:
            return False
        row["metadata"] = {**row["metadata"], **(metadata or {})}
        if status is not None:
            row["metadata"]["status"] = status
        if text is not None:
            row["text"] = text
            row["embedding"] = self.embedder.embed([text])[0]
            row["metadata"]["content_hash"] = content_hash(text)
        return True

    def activate_pending(
        self,
        memory_id: str,
        *,
        supersedes_id: str | None,
        evidence_ids: Sequence[str],
    ) -> bool:
        candidate = self._rows.get(memory_id)
        previous = self._rows.get(supersedes_id) if supersedes_id is not None else None
        if candidate is None or candidate["metadata"].get("status") != "pending":
            return False
        if supersedes_id is not None and (
            previous is None or previous["metadata"].get("status") != "active"
        ):
            return False
        candidate["metadata"] = {
            **candidate["metadata"],
            "status": "active",
            "evidence_ids": list(evidence_ids),
        }
        if previous is not None:
            previous["metadata"] = {**previous["metadata"], "status": "superseded"}
        return True

    @staticmethod
    def _matches(
        row: dict[str, Any], scope: dict[str, Any] | None,
        statuses: Sequence[str] | None,
    ) -> bool:
        metadata = row["metadata"]
        if scope and any(metadata.get("scope", {}).get(key) != value
                         for key, value in scope.items()):
            return False
        return not statuses or metadata.get("status", "active") in statuses

    @staticmethod
    def _record(row: dict[str, Any], score: float = 0.0) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"], kind=row["kind"], text=row["text"], score=score,
            created_at=row["created_at"], metadata=dict(row["metadata"]),
        )

    def search(self, query: str, k: int = 5,
               kinds: Sequence[str] | None = None, *,
               scope: dict[str, Any] | None = None,
               statuses: Sequence[str] | None = None) -> MemoryRecordList:
        if not self._rows:
            return []
        qvec = self.embedder.embed([query])[0]
        now = time.time()
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in self._rows.values():
            if kinds and row["kind"] not in kinds:
                continue
            if not self._matches(row, scope, statuses):
                continue
            sim = cosine(qvec, row["embedding"])
            scored.append((rank_memory(sim, now - row["created_at"], row["use_count"]), row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = scored[:k]
        for _, row in top:
            row["use_count"] += 1
        return [self._record(row, score) for score, row in top]

    def recent(self, limit: int = 20) -> MemoryRecordList:
        rows = sorted(self._rows.values(), key=lambda r: r["created_at"], reverse=True)
        return [
            MemoryRecord(id=r["id"], kind=r["kind"], text=r["text"],
                         created_at=r["created_at"], metadata=r["metadata"])
            for r in rows[:limit]
        ]

    def stats(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for row in self._rows.values():
            by_kind[row["kind"]] = by_kind.get(row["kind"], 0) + 1
        return {"backend": self.backend, "count": len(self._rows), "by_kind": by_kind}

    def forget(self, memory_id: str) -> bool:
        return self._rows.pop(memory_id, None) is not None


class PgVectorStore:
    """基于 pgvector 的存储：在 SQL 中计算余弦距离，再由 Python 重新排序。"""

    backend = "pgvector"

    def __init__(self, url: str, embedder: Embedder) -> None:
        self.url = url
        self.embedder = embedder

    def write(self, text: str, kind: str = "lesson",
              metadata: dict[str, Any] | None = None) -> str:
        kind = kind if kind in VALID_KINDS else "lesson"
        memory_id = f"mem_{uuid.uuid4().hex[:12]}"
        vec = db.vector_literal(self.embedder.embed([text])[0])
        meta = metadata or {}
        with db.connect(self.url) as conn:
            conn.execute(
                """
                INSERT INTO memories (id, kind, text, embedding, metadata, run_id)
                VALUES (%s, %s, %s, %s::vector, %s::jsonb, %s)
                """,
                (memory_id, kind, text, vec, json.dumps(meta), meta.get("run_id")),
            )
        return memory_id

    def search(self, query: str, k: int = 5,
               kinds: list[str] | None = None) -> list[MemoryRecord]:
        vec = db.vector_literal(self.embedder.embed([query])[0])
        sql = """
            SELECT id, kind, text, metadata,
                   EXTRACT(EPOCH FROM created_at) AS created_epoch,
                   use_count,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM memories
        """
        params: list[Any] = [vec]
        if kinds:
            sql += " WHERE kind = ANY(%s)"
            params.append(list(kinds))
        sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params.extend([vec, k * 3])

        with db.connect(self.url) as conn:
            rows = conn.execute(sql, params).fetchall()

        now = time.time()
        records = [
            MemoryRecord(
                id=r[0], kind=r[1], text=r[2], metadata=r[3] or {},
                created_at=float(r[4]),
                score=rank_memory(float(r[6]), now - float(r[4]), int(r[5])),
            )
            for r in rows
        ]
        records.sort(key=lambda m: m.score, reverse=True)
        top = records[:k]
        if top:
            self._touch([m.id for m in top])
        return top

    def _touch(self, ids: list[str]) -> None:
        with db.connect(self.url) as conn:
            conn.execute(
                "UPDATE memories SET use_count = use_count + 1, last_used_at = now() "
                "WHERE id = ANY(%s)",
                (ids,),
            )

    def recent(self, limit: int = 20) -> list[MemoryRecord]:
        with db.connect(self.url) as conn:
            rows = conn.execute(
                "SELECT id, kind, text, metadata, EXTRACT(EPOCH FROM created_at) "
                "FROM memories ORDER BY created_at DESC LIMIT %s",
                (limit,),
            ).fetchall()
        return [
            MemoryRecord(id=r[0], kind=r[1], text=r[2], metadata=r[3] or {},
                         created_at=float(r[4]))
            for r in rows
        ]

    def stats(self) -> dict[str, Any]:
        with db.connect(self.url) as conn:
            rows = conn.execute("SELECT kind, count(*) FROM memories GROUP BY kind").fetchall()
        by_kind = {r[0]: int(r[1]) for r in rows}
        return {"backend": self.backend, "count": sum(by_kind.values()), "by_kind": by_kind}

    def forget(self, memory_id: str) -> bool:
        with db.connect(self.url) as conn:
            result = conn.execute("DELETE FROM memories WHERE id = %s", (memory_id,))
        return bool(getattr(result, "rowcount", 0))


def build_memory_store(settings: Any | None = None,
                       embedder: Embedder | None = None) -> MemoryBackend:
    """按 `ACA_MEMORY_BACKEND` 装配后端；不静默切换，也不自动回退到 mem0。

    默认 `openviking`：一个事实的权威正文只存在 OpenViking，不可用就直接报错，
    不退回 mem0/pg/内存写入。`mem0` 与 `pg` 仅保留给旧数据只读导出与回滚对照。
    """
    from agent.config import get_settings
    from agent.memory.embeddings import build_embedder

    settings = settings or get_settings()
    embedder = embedder or build_embedder(settings)

    if settings.memory_backend == "openviking":
        from agent.memory.openviking_backend import build_openviking_backend

        # 设计冻结：OpenViking 不可用时显式写入必须失败，不自动回退其它后端。
        return build_openviking_backend(settings)

    if settings.memory_backend == "mem0":
        from agent.memory.mem0_backend import Mem0Backend

        return Mem0Backend(settings, embedder)

    if db.is_available(settings.database_url):
        from agent.memory.pg_backend import PgMemoryBackend

        # 回滚路径也走治理后端，保证两套后端覆盖同一套治理规则。
        return PgMemoryBackend(settings.database_url, embedder)

    log.warning(
        "postgres is unreachable - falling back to in-memory memory. "
        "Nothing written this run will survive it. Start it with `make db-up`."
    )
    return InMemoryStore(embedder)
