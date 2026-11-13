"""程序持有的受保护路径规则，不读取工作区的忽略配置。"""

from __future__ import annotations

import logging
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from agent.errors import SandboxViolation, ToolError

log = logging.getLogger(__name__)

# 沿用工作区的依赖/构建产物排除项，并补齐 I1 指定的运行产物。
# 使用不可变集合；调用方和工作区 .gitignore 均不能扩展信任边界。
EXCLUDED_DIRECTORIES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "__pycache__",
        "htmlcov",
        "tmp",
    }
)

SENSITIVE_NAMES = frozenset({".env", "id_rsa"})
SENSITIVE_SUFFIXES = (".pem", ".key")
SENSITIVE_DIRS = frozenset({".ssh"})


def is_sensitive_path(path: str | Path) -> bool:
    """Use one rule for task admission, sandbox masking, and RAG indexing."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    if not parts:
        return False
    name = parts[-1].casefold()
    return (
        name in SENSITIVE_NAMES
        or name.endswith(SENSITIVE_SUFFIXES)
        or any(part.casefold() in SENSITIVE_DIRS for part in parts)
    )


@dataclass(frozen=True)
class FileStamp:
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class WorkspaceFile:
    path: str
    stamp: FileStamp
    protected: bool


class ProtectedPaths:
    """除内置产物外保护所有普通文件，包括无扩展名文件、锁文件与二进制资产。

    不跟随文件/目录链接或 Windows reparse point，避免别名绕过排除规则或根边界。
    敏感路径断言单独提供，供任务创建入口在接入时调用。
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ToolError(f"workspace is not a directory: {self.root}")

    def resolve(self, relative: str | Path) -> Path:
        """解析相对路径并验证根边界；缺失文件也可用于写入前检查。"""
        raw = str(relative).replace("\\", "/")
        parts = PurePosixPath(raw).parts
        if not parts or PurePosixPath(raw).is_absolute() or PureWindowsPath(raw).drive:
            raise SandboxViolation(f"workspace path must be relative: {relative}")
        if ".." in parts:
            raise SandboxViolation(f"workspace path cannot contain '..': {relative}")
        path = self.root
        try:
            for part in parts:
                path = path / part
                if path.exists() or path.is_symlink():
                    self._check_type(path, path.lstat())
            if not path.resolve().is_relative_to(self.root):
                raise SandboxViolation(f"workspace path escapes root: {relative}")
        except OSError as exc:
            raise ToolError(f"cannot inspect workspace path {relative}: {exc}") from exc
        return path

    def is_protected(self, relative: str | Path) -> bool:
        path = self.resolve(relative)
        return self._is_protected(path.relative_to(self.root).parts)

    @staticmethod
    def _is_protected(parts: tuple[str, ...]) -> bool:
        return not (
            any(part.casefold() in EXCLUDED_DIRECTORIES for part in parts[:-1])
            or parts[-1].casefold() in EXCLUDED_DIRECTORIES
            or parts[-1].casefold().endswith((".pyc", ".log"))
            or parts[-1].casefold().startswith(".coverage")
        )

    def require_protected(self, relative: str | Path) -> Path:
        """供 G8 检查交付位置；排除目录不能承载交付物。"""
        if not self.is_protected(relative):
            raise SandboxViolation(f"artifact is outside the protected file set: {relative}")
        return self.resolve(relative)

    def inventory(self) -> tuple[WorkspaceFile, ...]:
        """只读元数据，包含被排除文件，供 Watcher 记录其变化。"""
        files: list[WorkspaceFile] = []
        pending = [self.root]
        try:
            while pending:
                directory = pending.pop()
                with os.scandir(directory) as entries:
                    for entry in entries:
                        path = Path(entry.path)
                        info = entry.stat(follow_symlinks=False)
                        self._check_type(path, info)
                        if stat.S_ISDIR(info.st_mode):
                            pending.append(path)
                            continue
                        relative = path.relative_to(self.root).as_posix()
                        files.append(
                            WorkspaceFile(
                                relative,
                                FileStamp(info.st_size, info.st_mtime_ns),
                                self._is_protected(path.relative_to(self.root).parts),
                            )
                        )
        except OSError as exc:
            raise ToolError(f"cannot inventory workspace; retry after files settle: {exc}") from exc
        return tuple(sorted(files, key=lambda item: item.path))

    def assert_no_sensitive_files(self) -> None:
        """按设计拒绝 .env、私钥和 .ssh 路径，包括被摘要规则排除的目录。"""
        for item in self.inventory():
            if is_sensitive_path(item.path):
                raise SandboxViolation(
                    f"remove sensitive workspace file before creating task: {item.path}"
                )

    @staticmethod
    def _check_type(path: Path, info: os.stat_result) -> None:
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise SandboxViolation(f"workspace links are not supported: {path}")
        if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
            raise SandboxViolation(f"workspace special files are not supported: {path}")
