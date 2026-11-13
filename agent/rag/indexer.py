"""索引流水线：读取 → 分块 → 生成向量 → 插入或更新。

文档与原始文件内容摘要同事务写入；目录清理只作用于本次索引根内的来源。
"""

from __future__ import annotations

import fnmatch
import hashlib
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.errors import ToolError
from agent.memory.embeddings import Embedder
from agent.rag.chunker import chunk_text
from agent.rag.identity import absolute_source_root, document_key
from agent.rag.store import ChunkStore, checksum
from agent.workspace.protected import ProtectedPaths, is_sensitive_path

log = logging.getLogger(__name__)

DEFAULT_INCLUDE = (
    "*.py",
    "*.md",
    "*.rst",
    "*.txt",
    "*.toml",
    "*.yaml",
    "*.yml",
    "*.js",
    "*.ts",
    "*.tsx",
    "*.jsx",
    "*.go",
    "*.rs",
    "*.java",
    "*.sql",
    "*.sh",
)

DEFAULT_EXCLUDE = (
    "*/.git/*",
    "*/node_modules/*",
    "*/.venv/*",
    "*/venv/*",
    "*/__pycache__/*",
    "*/dist/*",
    "*/build/*",
    "*/.mypy_cache/*",
    "*/.pytest_cache/*",
    "*.lock",
)

MAX_FILE_BYTES = 400_000


@dataclass
class IndexReport:
    indexed: int = 0
    skipped: int = 0
    chunks: int = 0
    sources: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    pruned: int = 0

    def merge(self, other: IndexReport) -> IndexReport:
        self.indexed += other.indexed
        self.skipped += other.skipped
        self.chunks += other.chunks
        self.sources.extend(other.sources)
        self.errors.extend(other.errors)
        self.pruned += other.pruned
        return self

    def as_dict(self) -> dict[str, Any]:
        return {
            "indexed": self.indexed,
            "skipped": self.skipped,
            "chunks": self.chunks,
            "errors": self.errors,
            "pruned": self.pruned,
        }


class Indexer:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        *,
        chunk_tokens: int = 400,
        chunk_overlap: int = 60,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.chunk_tokens = chunk_tokens
        self.chunk_overlap = chunk_overlap

    def index_text(
        self,
        source: str,
        text: str,
        *,
        title: str = "",
        kind: str = "doc",
        metadata: dict[str, Any] | None = None,
        source_digest: str | None = None,
    ) -> IndexReport:
        report = IndexReport()
        digest = checksum(text)
        source_digest = source_digest or hashlib.sha256(text.encode("utf-8")).hexdigest()
        source_root = (metadata or {}).get("source_root")
        if kind == "file" and not absolute_source_root(source_root):
            raise ToolError("file sources require an absolute source_root; use index_file")
        if kind == "file" and (is_sensitive_path(source) or is_sensitive_path(str(source_root))):
            raise ToolError("sensitive file sources cannot be indexed")
        with self.store.transaction() as writer:
            doc_id, changed = writer.upsert_document(
                source=source,
                title=title or source,
                kind=kind,
                digest=digest,
                metadata=metadata,
                source_digest=source_digest,
            )
            if not changed:
                report.skipped += 1
                return report

            chunks = chunk_text(
                text, target_tokens=self.chunk_tokens, overlap_tokens=self.chunk_overlap
            )
            if not chunks:
                writer.replace_chunks(doc_id, source, [], [])
                report.skipped += 1
                return report

            vectors = self.embedder.embed([c.text for c in chunks])
            written = writer.replace_chunks(doc_id, source, chunks, vectors)
        report.indexed += 1
        report.chunks += written
        report.sources.append(source)
        return report

    def index_file(self, path: str | Path, *, root: Path | None = None) -> IndexReport:
        path = Path(path).expanduser().absolute()
        root = root.expanduser().resolve() if root is not None else path.parent
        report = IndexReport()
        try:
            source = path.relative_to(root).as_posix()
            paths = ProtectedPaths(root)
            if is_sensitive_path(path) or not paths.is_protected(source):
                report.skipped += 1
                return report
            if path.stat().st_size > MAX_FILE_BYTES:
                report.skipped += 1
                return report
            content = path.read_bytes()
            if len(content) > MAX_FILE_BYTES:
                report.skipped += 1
                return report
        except (OSError, ValueError, ToolError) as exc:
            report.errors.append(f"{path}: {exc}")
            return report

        return self.index_text(
            source,
            content.decode("utf-8", errors="replace"),
            title=path.name,
            kind="file",
            metadata={"source_root": str(root)},
            source_digest=hashlib.sha256(content).hexdigest(),
        )

    def index_directory(
        self,
        directory: str | Path,
        *,
        include: tuple[str, ...] = DEFAULT_INCLUDE,
        exclude: tuple[str, ...] = DEFAULT_EXCLUDE,
        prune: bool = False,
    ) -> IndexReport:
        root = Path(directory).expanduser().resolve()
        paths = ProtectedPaths(root)
        report = IndexReport()
        if is_sensitive_path(root):
            report.skipped += 1
            return report
        seen: set[str] = set()
        for directory, dirs, files in os.walk(root, followlinks=False):
            current = Path(directory)
            dirs[:] = sorted(
                name
                for name in dirs
                if not is_sensitive_path((current / name).relative_to(root))
                and not (current / name).is_symlink()
                and paths.is_protected((current / name).relative_to(root))
            )
            for name in sorted(files):
                path = current / name
                relative = path.relative_to(root).as_posix()
                if is_sensitive_path(relative) or not paths.is_protected(relative):
                    continue
                as_posix = path.as_posix()
                if any(fnmatch.fnmatch(as_posix, pattern) for pattern in exclude):
                    continue
                if not any(fnmatch.fnmatch(name, pattern) for pattern in include):
                    continue
                seen.add(relative)
                report.merge(self.index_file(path, root=root))
        if prune:
            for doc in self.store.documents():
                if (
                    doc["kind"] == "file"
                    and doc["metadata"].get("source_root") == str(root)
                    and doc["source"] not in seen
                ):
                    report.pruned += int(
                        self.store.delete(
                            doc["source"],
                            document_key=document_key(doc["source"], doc["kind"], doc["metadata"]),
                        )
                    )
        log.info(
            "indexed %d files (%d chunks), skipped %d",
            report.indexed,
            report.chunks,
            report.skipped,
        )
        return report


def build_indexer(settings: Any | None = None) -> Indexer:
    from agent.config import get_settings
    from agent.memory.embeddings import build_embedder
    from agent.rag.store import build_chunk_store

    settings = settings or get_settings()
    return Indexer(
        build_chunk_store(settings),
        build_embedder(settings),
        chunk_tokens=settings.chunk_tokens,
        chunk_overlap=settings.chunk_overlap,
    )
