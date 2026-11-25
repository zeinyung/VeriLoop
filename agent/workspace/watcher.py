"""工作区两层变更检测与可审计的摘要扫描成本。"""

from __future__ import annotations

import hashlib
import json
import logging
import statistics
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType

from agent.errors import SandboxViolation, ToolError
from agent.workspace.protected import FileStamp, ProtectedPaths

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkspaceSnapshot:
    stamps: Mapping[str, FileStamp]
    digests: Mapping[str, str]
    excluded: Mapping[str, FileStamp]
    workspace_digest: str


@dataclass(frozen=True)
class ScanCost:
    files_scanned: int
    protected_files: int
    files_hashed: int
    bytes_hashed: int
    elapsed_ms: float


@dataclass(frozen=True)
class WorkspaceChange:
    snapshot: WorkspaceSnapshot
    workspace_version: int
    changed_paths: tuple[str, ...]
    excluded_changes: tuple[str, ...]
    cost: ScanCost


class WorkspaceWatcher:
    """先建立版本 0；scan 做预筛，scan(full=True) 做 gate/提交/检索前复核。

    调用方传入工作区外的记录路径（可由现有 Settings.trace_dir 派生）。每次扫描
    追加一条 JSONL，包含排除文件变化与成本；全量扫描另记录累计耗时 p50/p95。
    不同实例不共享状态；持久化失败时不发布新版本，允许调用方重试。
    """

    def __init__(self, root: str | Path, *, record_path: str | Path) -> None:
        self.paths = ProtectedPaths(root)
        self.record_path = Path(record_path).resolve()
        if self.record_path.is_relative_to(self.paths.root):
            raise SandboxViolation("watcher records must be stored outside the workspace")
        self.workspace_version = 0
        self._snapshot: WorkspaceSnapshot | None = None
        self._full_scan_ms: list[float] = []
        self.scan(full=True)

    @property
    def snapshot(self) -> WorkspaceSnapshot:
        assert self._snapshot is not None
        return self._snapshot

    @property
    def workspace_digest(self) -> str:
        return self.snapshot.workspace_digest

    def restore_checkpoint(self, version: int, digest: str) -> bool:
        """Align a new process with its saved version; changed content advances it once."""
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError("invalid checkpoint workspace version")
        if not isinstance(digest, str):
            raise ValueError("invalid checkpoint workspace digest")
        if not digest:
            return False  # checkpoints predating the first workspace snapshot
        self.scan(full=True)
        changed = self.workspace_digest != digest
        self.workspace_version = version + int(changed)
        return changed

    @staticmethod
    def diff(before: WorkspaceSnapshot, after: WorkspaceSnapshot) -> tuple[str, ...]:
        """只按路径与内容摘要比较，touch 和同内容重写不构成变化。"""
        return tuple(
            path
            for path in sorted(before.digests.keys() | after.digests.keys())
            if before.digests.get(path) != after.digests.get(path)
        )

    def scan(self, *, full: bool = False) -> WorkspaceChange:
        started = time.perf_counter()
        previous = self._snapshot
        inventory = self.paths.inventory()
        stamps: dict[str, FileStamp] = {}
        digests: dict[str, str] = {}
        excluded: dict[str, FileStamp] = {}
        files_hashed = bytes_hashed = 0
        for item in inventory:
            if not item.protected:
                excluded[item.path] = item.stamp
                continue
            stamps[item.path] = item.stamp
            if not full and previous is not None and previous.stamps.get(item.path) == item.stamp:
                digests[item.path] = previous.digests[item.path]
                continue
            digests[item.path], byte_count = self._hash_file(item.path, item.stamp)
            files_hashed += 1
            bytes_hashed += byte_count

        # NUL 分隔路径与固定长度 sha256，避免文件名含冒号或换行造成拼接歧义。
        digest = hashlib.sha256()
        for path, file_digest in sorted(digests.items()):
            digest.update(path.encode("utf-8") + b"\0" + file_digest.encode("ascii") + b"\0")
        current = WorkspaceSnapshot(
            MappingProxyType(stamps),
            MappingProxyType(digests),
            MappingProxyType(excluded),
            digest.hexdigest(),
        )
        changed = () if previous is None else self.diff(previous, current)
        old_excluded = {} if previous is None else previous.excluded
        excluded_changes = tuple(
            path
            for path in sorted(old_excluded.keys() | excluded.keys())
            if old_excluded.get(path) != excluded.get(path)
        )
        cost = ScanCost(
            len(inventory),
            len(stamps),
            files_hashed,
            bytes_hashed,
            (time.perf_counter() - started) * 1000,
        )
        version = self.workspace_version + bool(changed)
        samples = [*self._full_scan_ms, cost.elapsed_ms] if full else self._full_scan_ms
        p95 = (
            statistics.quantiles(samples, n=100, method="inclusive")[94]
            if len(samples) > 1
            else samples[0]
        )
        record = {
            "event": "workspace.scan",
            "layer": "full" if full else "prefilter",
            "workspace_version": version,
            "workspace_digest": current.workspace_digest,
            "changed_paths": changed,
            "excluded_changes": excluded_changes,
            "cost": asdict(cost),
            "full_scan_count": len(samples),
            "full_scan_p50_ms": statistics.median(samples),
            "full_scan_p95_ms": p95,
        }
        try:
            self.record_path.parent.mkdir(parents=True, exist_ok=True)
            with self.record_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            raise ToolError(f"cannot persist watcher cost/audit record: {exc}") from exc
        self._snapshot = current
        self.workspace_version = version
        self._full_scan_ms = samples
        return WorkspaceChange(current, version, changed, excluded_changes, cost)

    def _hash_file(self, relative: str, expected: FileStamp) -> tuple[str, int]:
        path = self.paths.resolve(relative)
        digest = hashlib.sha256()
        byte_count = 0
        try:
            with path.open("rb") as source:
                while block := source.read(1024 * 1024):
                    digest.update(block)
                    byte_count += len(block)
            info = path.lstat()
            self.paths._check_type(path, info)
            if FileStamp(info.st_size, info.st_mtime_ns) != expected or byte_count != expected.size:
                raise ToolError(f"workspace file changed during scan; retry: {relative}")
        except OSError as exc:
            raise ToolError(f"cannot hash workspace file {relative}: {exc}") from exc
        return digest.hexdigest(), byte_count
