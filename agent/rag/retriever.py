"""检索。

采用混合检索，因为单独使用任一方式都不够：向量嵌入能够泛化不同措辞，却容易遗漏
精确标识符；全文搜索擅长标识符，却难以处理改写表达。两种排序都经过最小—最大归一化
后再进行混合，使最终分数保持在 0～1 范围内，便于设定相关性下限。

下限比排序本身更重要。返回三个相关性很弱的文本块并让模型将其视为事实，正是编码
Agent 虚构不存在 API 的常见原因。因此，低于下限时检索器不返回任何内容，并要求
Agent 改为直接读取文件。
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent.errors import StaleIndexError, ToolError
from agent.memory.embeddings import Embedder
from agent.rag.identity import absolute_source_root, document_key
from agent.rag.store import ChunkStore
from agent.types import RetrievedChunk
from agent.workspace.protected import ProtectedPaths, is_sensitive_path
from agent.workspace.watcher import WorkspaceChange, WorkspaceWatcher

log = logging.getLogger(__name__)

VECTOR_WEIGHT = 0.7
TEXT_WEIGHT = 0.3
MAX_PER_SOURCE = 3


def source_is_fresh(chunk: RetrievedChunk, *, workspace: Path | None = None) -> bool:
    """检索及已召回片段共用字节级校验；不修改索引或片段快照。"""
    metadata = chunk.metadata
    if not metadata.get("source_digest") or metadata.get("stale_at") is not None:
        return False
    if metadata.get("source_kind") != "file":
        return True  # index_text 的不可变文档不代表工作区文件。
    origin = metadata.get("source_root")
    if not isinstance(origin, str) or not origin:
        return False
    if workspace is not None and origin != str(workspace.resolve()):
        return False
    if is_sensitive_path(chunk.source) or is_sensitive_path(origin):
        return False
    try:
        path = ProtectedPaths(origin).require_protected(chunk.source)
        current = hashlib.sha256(path.read_bytes()).hexdigest()
    except (OSError, ToolError):
        return False
    return current == metadata["source_digest"]


def _normalise(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [1.0 if hi > 0 else 0.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


class Retriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        *,
        top_k: int = 6,
        min_score: float = 0.25,
        min_dense: float = 0.50,
        min_sparse: float = 0.01,
        hybrid: bool = True,
        workspace: Path | None = None,
        watcher: WorkspaceWatcher | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.min_score = min_score
        self.min_dense = min_dense
        self.min_sparse = min_sparse
        self.hybrid = hybrid
        self.workspace = workspace.resolve() if workspace is not None else None
        self.watcher = watcher
        self.change_callback: Callable[[WorkspaceChange], None] | None = None

    def for_workspace(self, root: Path, watcher: WorkspaceWatcher) -> Retriever:
        """共享索引和嵌入器，但每次运行独立持有根目录与 Watcher。"""
        return Retriever(
            self.store,
            self.embedder,
            top_k=self.top_k,
            min_score=self.min_score,
            min_dense=self.min_dense,
            min_sparse=self.min_sparse,
            hybrid=self.hybrid,
            workspace=root,
            watcher=watcher,
        )

    def on_files_changed(self, change: WorkspaceChange) -> None:
        """同一份受保护内容 diff 驱动索引失效；删除来源直接清理。"""
        if not change.changed_paths or self.workspace is None:
            return
        changed = set(change.changed_paths)
        for doc in self.store.documents():
            if (
                doc["kind"] != "file"
                or doc["source"] not in changed
                or doc["metadata"].get("source_root") != str(self.workspace)
            ):
                continue
            if doc["source"] in change.snapshot.digests:
                if doc["source_digest"] != change.snapshot.digests[doc["source"]]:
                    self.store.mark_stale(
                        doc["source"],
                        document_key=document_key(doc["source"], doc["kind"], doc["metadata"]),
                    )
            else:
                self.store.delete(
                    doc["source"],
                    document_key=document_key(doc["source"], doc["kind"], doc["metadata"]),
                )

    def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        if self.watcher is not None:
            change = self.watcher.scan(full=True)
            if self.change_callback is not None:
                self.change_callback(change)
            else:
                self.on_files_changed(change)
        k = k or self.top_k
        pool = k * 4

        qvec = self.embedder.embed([query])[0]
        # 绝对下限必须在最小—最大归一化之前：唯一弱候选归一化后会被抬成 1.0。
        dense = [
            chunk for chunk in self.store.vector_search(qvec, pool) if chunk.score >= self.min_dense
        ]
        sparse = (
            [
                chunk
                for chunk in self.store.text_search(query, pool)
                if chunk.score >= self.min_sparse
            ]
            if self.hybrid
            else []
        )

        blended: dict[str, RetrievedChunk] = {}
        for chunk, norm in zip(dense, _normalise([c.score for c in dense]), strict=True):
            chunk.metadata = {**chunk.metadata, "dense": round(chunk.score, 4)}
            chunk.score = VECTOR_WEIGHT * norm
            blended[chunk.id] = chunk

        for chunk, norm in zip(sparse, _normalise([c.score for c in sparse]), strict=True):
            existing = blended.get(chunk.id)
            if existing is not None:
                existing.score += TEXT_WEIGHT * norm
                existing.metadata["sparse"] = round(norm, 4)
            else:
                chunk.metadata = {**chunk.metadata, "sparse": round(norm, 4)}
                chunk.score = TEXT_WEIGHT * norm
                blended[chunk.id] = chunk

        # 返回前逐来源读取当前原始字节，不复用 path/size/mtime 缓存。
        # 在排序/配额之前排除旧来源，避免旧块消耗有效结果名额。
        fresh: list[RetrievedChunk] = []
        stale: set[str] = set()
        verified: dict[tuple[str, str | None], bool] = {}
        for chunk in blended.values():
            key = (
                self._document_key(chunk),
                chunk.metadata.get("source_digest"),
            )
            if key not in verified:
                verified[key] = self._source_is_fresh(chunk)
            if verified[key]:
                fresh.append(chunk)
            else:
                stale.add(chunk.source)
        if stale:
            message = (
                f"该来源自索引后已变更或缺少来源摘要：{', '.join(sorted(stale))}；"
                "请重新索引或直接 read_file。"
            )
            if not fresh:
                raise StaleIndexError(message)
            log.warning(message)
        ranked = sorted(fresh, key=lambda c: c.score, reverse=True)
        kept = self._diversify([c for c in ranked if c.score >= self.min_score], k)
        log.debug("retrieved %d/%d chunks above floor for %r", len(kept), len(ranked), query)
        return kept

    def _source_is_fresh(self, chunk: RetrievedChunk) -> bool:
        fresh = source_is_fresh(chunk, workspace=self.workspace)
        origin = chunk.metadata.get("source_root")
        if (
            not fresh
            and chunk.metadata.get("source_kind") == "file"
            and isinstance(origin, str)
            and absolute_source_root(origin)
            and (self.workspace is None or origin == str(self.workspace))
            and not is_sensitive_path(chunk.source)
            and not is_sensitive_path(origin)
        ):
            # 排除其它工作区的候选不能把那个工作区的索引标成过期。
            self.store.mark_stale(chunk.source, document_key=self._document_key(chunk))
        return fresh

    def _diversify(self, chunks: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
        """限制单个文件在结果集中可以占据的数量。"""
        per_source: dict[str, int] = {}
        out: list[RetrievedChunk] = []
        for chunk in chunks:
            source_key = self._document_key(chunk)
            count = per_source.get(source_key, 0)
            if count >= MAX_PER_SOURCE:
                continue
            per_source[source_key] = count + 1
            out.append(chunk)
            if len(out) >= k:
                break
        return out

    @staticmethod
    def _document_key(chunk: RetrievedChunk) -> str:
        metadata = chunk.metadata
        if metadata.get("source_kind") == "file" and not metadata.get("source_root"):
            return chunk.source  # 无法归属的旧文件在新鲜度检查中会被拒绝。
        return document_key(
            chunk.source,
            metadata.get("source_kind", "doc"),
            {"source_root": metadata.get("source_root")},
        )

    @staticmethod
    def as_context_block(chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return ""
        parts = [f"[{c.citation()}]\n{c.text.strip()}" for c in chunks]
        return "\n\n".join(parts)


def build_retriever(settings: Any | None = None) -> Retriever:
    from agent.config import get_settings
    from agent.memory.embeddings import build_embedder
    from agent.rag.store import build_chunk_store

    settings = settings or get_settings()
    return Retriever(
        build_chunk_store(settings),
        build_embedder(settings),
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
        min_dense=settings.retrieval_min_dense,
        min_sparse=settings.retrieval_min_sparse,
    )
