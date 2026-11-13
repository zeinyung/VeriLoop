"""检索索引的存储实现。

Postgres 执行两种搜索：基于 pgvector 的余弦搜索，以及基于持久化 tsvector 的全文搜索。
同时保留两者十分重要：向量嵌入不擅长精确标识符，而查询 `ToolRegistry.invoke` 的
开发者希望找到真正包含该文本的代码行。检索器会融合两种排序结果。
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from agent.memory import db
from agent.memory.embeddings import cosine
from agent.rag.chunker import Chunk
from agent.rag.identity import document_key as make_document_key
from agent.types import RetrievedChunk

log = logging.getLogger(__name__)


def checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


@runtime_checkable
class ChunkWriter(Protocol):
    """只在一次事务上下文中使用的索引写入接口。"""

    def upsert_document(
        self,
        source: str,
        title: str,
        kind: str,
        digest: str,
        metadata: dict[str, Any] | None = None,
        *,
        source_digest: str | None = None,
    ) -> tuple[str, bool]: ...

    def replace_chunks(
        self, document_id: str, source: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> int: ...


@runtime_checkable
class ChunkStore(Protocol):
    def transaction(self) -> AbstractContextManager[ChunkWriter]: ...

    def vector_search(self, vector: list[float], k: int) -> list[RetrievedChunk]: ...

    def text_search(self, query: str, k: int) -> list[RetrievedChunk]: ...

    def documents(self) -> list[dict[str, Any]]: ...

    def stats(self) -> dict[str, Any]: ...

    def delete(self, source: str, *, document_key: str | None = None) -> bool: ...

    def mark_stale(self, source: str, *, document_key: str | None = None) -> bool: ...


class InMemoryChunkStore:
    backend = "in-memory"

    def __init__(self) -> None:
        self._docs: dict[str, dict[str, Any]] = {}
        self._chunks: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    @contextmanager
    def transaction(self) -> Iterator[ChunkWriter]:
        """先写副本，成功退出后才发布，避免失败写入污染原索引。"""
        with self._lock:
            docs = {doc_id: doc.copy() for doc_id, doc in self._docs.items()}
            chunks = self._chunks.copy()
            yield _InMemoryChunkWriter(docs, chunks)
            self._docs, self._chunks = docs, chunks

    def vector_search(self, vector: list[float], k: int) -> list[RetrievedChunk]:
        with self._lock:
            scored = [(cosine(vector, row["embedding"]), row) for row in self._chunks.values()]
            scored.sort(key=lambda pair: pair[0], reverse=True)
            return [
                _to_chunk(row, score, self._docs[row["document_id"]])
                for score, row in scored[:k]
            ]

    def text_search(self, query: str, k: int) -> list[RetrievedChunk]:
        with self._lock:
            terms = {t for t in query.lower().split() if len(t) > 2}
            if not terms:
                return []
            scored = []
            for row in self._chunks.values():
                body = row["text"].lower()
                hits = sum(1 for t in terms if t in body)
                if hits:
                    scored.append((hits / len(terms), row))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            return [
                _to_chunk(row, score, self._docs[row["document_id"]])
                for score, row in scored[:k]
            ]

    def documents(self) -> list[dict[str, Any]]:
        with self._lock:
            counts: dict[str, int] = {}
            for row in self._chunks.values():
                counts[row["document_id"]] = counts.get(row["document_id"], 0) + 1
            return [
                {
                    "source": d["source"],
                    "title": d["title"],
                    "kind": d["kind"],
                    "chunks": counts.get(d["id"], 0),
                    "metadata": d["metadata"].copy(),
                    "source_digest": d.get("source_digest"),
                    "stale_at": d.get("stale_at"),
                }
                for d in self._docs.values()
            ]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": self.backend,
                "documents": len(self._docs),
                "chunks": len(self._chunks),
            }

    def delete(self, source: str, *, document_key: str | None = None) -> bool:
        with self._lock:
            matches = [
                i
                for i, d in self._docs.items()
                if d["source"] == source
                and (document_key is None or d["document_key"] == document_key)
            ]
            if not matches:
                return False
            if len(matches) > 1:
                raise ValueError(f"ambiguous document source: {source}")
            doc_id = matches[0]
            self._docs.pop(doc_id)
            for cid in [c for c, v in self._chunks.items() if v["document_id"] == doc_id]:
                self._chunks.pop(cid)
            return True

    def mark_stale(self, source: str, *, document_key: str | None = None) -> bool:
        with self._lock:
            matches = [
                d
                for d in self._docs.values()
                if d["source"] == source
                and (document_key is None or d["document_key"] == document_key)
            ]
            if len(matches) > 1:
                raise ValueError(f"ambiguous document source: {source}")
            if not matches:
                return False
            matches[0]["stale_at"] = matches[0].get("stale_at") or datetime.now(UTC)
            return True


class _InMemoryChunkWriter:
    def __init__(self, docs: dict[str, dict[str, Any]], chunks: dict[str, dict[str, Any]]) -> None:
        self._docs = docs
        self._chunks = chunks

    def upsert_document(
        self,
        source: str,
        title: str,
        kind: str,
        digest: str,
        metadata: dict[str, Any] | None = None,
        *,
        source_digest: str | None = None,
    ) -> tuple[str, bool]:
        key = make_document_key(source, kind, metadata)
        for doc_id, doc in self._docs.items():
            if doc["document_key"] == key:
                if (
                    doc["source"] == source
                    and doc["checksum"] == digest
                    and doc.get("source_digest") == source_digest
                    and doc.get("stale_at") is None
                    and doc["metadata"] == (metadata or {})
                ):
                    return doc_id, False
                doc.update(
                    source=source,
                    title=title,
                    kind=kind,
                    checksum=digest,
                    metadata=metadata or {},
                    source_digest=source_digest,
                    stale_at=None,
                )
                return doc_id, True
        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        self._docs[doc_id] = {
            "id": doc_id,
            "source": source,
            "document_key": key,
            "title": title,
            "kind": kind,
            "checksum": digest,
            "metadata": metadata or {},
            "source_digest": source_digest,
            "stale_at": None,
        }
        return doc_id, True

    def replace_chunks(
        self, document_id: str, source: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> int:
        for cid in [c for c, v in self._chunks.items() if v["document_id"] == document_id]:
            self._chunks.pop(cid)
        for chunk, vector in zip(chunks, vectors, strict=True):
            cid = f"chk_{uuid.uuid4().hex[:12]}"
            self._chunks[cid] = {
                "id": cid,
                "document_id": document_id,
                "source": source,
                "text": chunk.text,
                "ordinal": chunk.ordinal,
                "embedding": vector,
                "metadata": {"lines": chunk.lines, **chunk.metadata},
            }
        return len(chunks)


class PgChunkStore:
    backend = "pgvector"

    def __init__(self, url: str) -> None:
        self.url = url

    @contextmanager
    def transaction(self) -> Iterator[ChunkWriter]:
        """整个索引更新复用同一个数据库连接和显式事务。"""
        with db.transaction(self.url) as conn:
            yield _PgChunkWriter(conn)

    def vector_search(self, vector: list[float], k: int) -> list[RetrievedChunk]:
        literal = db.vector_literal(vector)
        with db.connect(self.url) as conn:
            rows = conn.execute(
                """
                SELECT c.id, d.source, c.text, c.metadata,
                       1 - (c.embedding <=> %s::vector) AS score,
                       d.kind, d.source_digest, d.stale_at, d.metadata
                FROM chunks c JOIN documents d ON d.id = c.document_id
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (literal, literal, k),
            ).fetchall()
        return [_pg_chunk(r) for r in rows]

    def text_search(self, query: str, k: int) -> list[RetrievedChunk]:
        with db.connect(self.url) as conn:
            rows = conn.execute(
                """
                SELECT c.id, d.source, c.text, c.metadata,
                       ts_rank(c.tsv, plainto_tsquery('english', %s)) AS score,
                       d.kind, d.source_digest, d.stale_at, d.metadata
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.tsv @@ plainto_tsquery('english', %s)
                ORDER BY score DESC
                LIMIT %s
                """,
                (query, query, k),
            ).fetchall()
        return [_pg_chunk(r) for r in rows]

    def documents(self) -> list[dict[str, Any]]:
        with db.connect(self.url) as conn:
            rows = conn.execute(
                "SELECT d.source, d.title, d.kind, count(c.id), "
                "d.metadata, d.source_digest, d.stale_at "
                "FROM documents d LEFT JOIN chunks c ON c.document_id = d.id "
                "GROUP BY d.id ORDER BY d.source"
            ).fetchall()
        return [
            {
                "source": r[0],
                "title": r[1],
                "kind": r[2],
                "chunks": int(r[3]),
                "metadata": r[4] or {},
                "source_digest": r[5],
                "stale_at": r[6],
            }
            for r in rows
        ]

    def stats(self) -> dict[str, Any]:
        with db.connect(self.url) as conn:
            docs = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
            chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return {"backend": self.backend, "documents": int(docs), "chunks": int(chunks)}

    def delete(self, source: str, *, document_key: str | None = None) -> bool:
        with db.connect(self.url) as conn:
            if document_key is None:
                ids = conn.execute(
                    "SELECT id FROM documents WHERE source=%s LIMIT 2", (source,)
                ).fetchall()
                if len(ids) > 1:
                    raise ValueError(f"ambiguous document source: {source}")
                if not ids:
                    return False
                result = conn.execute("DELETE FROM documents WHERE id=%s", (ids[0][0],))
            else:
                result = conn.execute(
                    "DELETE FROM documents WHERE source=%s AND document_key=%s",
                    (source, document_key),
                )
        return bool(getattr(result, "rowcount", 0))

    def mark_stale(self, source: str, *, document_key: str | None = None) -> bool:
        with db.connect(self.url) as conn:
            params: tuple[Any, ...]
            if document_key is None:
                ids = conn.execute(
                    "SELECT id FROM documents WHERE source=%s LIMIT 2", (source,)
                ).fetchall()
                if len(ids) > 1:
                    raise ValueError(f"ambiguous document source: {source}")
                if not ids:
                    return False
                where, params = "id=%s", (ids[0][0],)
            else:
                where, params = "source=%s AND document_key=%s", (source, document_key)
            result = conn.execute(
                f"UPDATE documents SET stale_at=COALESCE(stale_at, now()) WHERE {where}",
                params,
            )
        return bool(result.rowcount)


class _PgChunkWriter:
    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def upsert_document(
        self,
        source: str,
        title: str,
        kind: str,
        digest: str,
        metadata: dict[str, Any] | None = None,
        *,
        source_digest: str | None = None,
    ) -> tuple[str, bool]:
        key = make_document_key(source, kind, metadata)
        row = self._conn.execute(
            "SELECT id, checksum, source_digest, stale_at, metadata, source FROM documents "
            "WHERE document_key = %s FOR UPDATE",
            (key,),
        ).fetchone()
        if (
            row
            and row[1] == digest
            and row[2] == source_digest
            and row[3] is None
            and (row[4] or {}) == (metadata or {})
            and row[5] == source
        ):
            return row[0], False
        if row:
            self._conn.execute(
                "UPDATE documents SET source=%s, title=%s, kind=%s, checksum=%s, "
                "metadata=%s::jsonb, "
                "source_digest=%s, stale_at=NULL, indexed_at=now() WHERE id=%s",
                (source, title, kind, digest, json.dumps(metadata or {}), source_digest, row[0]),
            )
            return row[0], True
        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        self._conn.execute(
            "INSERT INTO documents (id, source, document_key, title, kind, "
            "checksum, metadata, source_digest) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)",
            (doc_id, source, key, title, kind, digest, json.dumps(metadata or {}), source_digest),
        )
        return doc_id, True

    def replace_chunks(
        self, document_id: str, source: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> int:
        self._conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
        for chunk, vector in zip(chunks, vectors, strict=True):
            self._conn.execute(
                "INSERT INTO chunks (id, document_id, ordinal, text, embedding, metadata) "
                "VALUES (%s, %s, %s, %s, %s::vector, %s::jsonb)",
                (
                    f"chk_{uuid.uuid4().hex[:12]}",
                    document_id,
                    chunk.ordinal,
                    chunk.text,
                    db.vector_literal(vector),
                    json.dumps({"lines": chunk.lines, "source": source, **chunk.metadata}),
                ),
            )
        return len(chunks)


def _to_chunk(row: dict[str, Any], score: float, doc: dict[str, Any]) -> RetrievedChunk:
    return RetrievedChunk(
        id=row["id"],
        source=row["source"],
        text=row["text"],
        score=float(score),
        metadata={
            **row["metadata"],
            "source_kind": doc["kind"],
            "source_digest": doc.get("source_digest"),
            "stale_at": doc.get("stale_at"),
            "source_root": doc["metadata"].get("source_root"),
        },
    )


def _pg_chunk(row: Any) -> RetrievedChunk:
    return _to_chunk(
        {"id": row[0], "source": row[1], "text": row[2], "metadata": row[3] or {}},
        row[4],
        {
            "kind": row[5],
            "source_digest": row[6],
            "stale_at": row[7],
            "metadata": row[8] or {},
        },
    )


def build_chunk_store(settings: Any | None = None) -> ChunkStore:
    from agent.config import get_settings

    settings = settings or get_settings()
    if db.is_available(settings.database_url):
        return PgChunkStore(settings.database_url)
    log.warning("postgres unreachable - the knowledge index will live in memory only")
    return InMemoryChunkStore()
