"""工作区范围限制。

模型生成的每个文件路径都会经过 `Workspace.resolve`。它拒绝绝对路径、指向外部的
符号链接和 `..` 路径穿越。这里一旦出错，编码 Agent 就可能变成 Shell 漏洞，
因此实现刻意采用严格策略，并配有独立的单元测试。
"""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from pathlib import Path

from agent.errors import SandboxViolation
from agent.workspace.protected import SENSITIVE_DIRS as SENSITIVE_DIRS
from agent.workspace.protected import SENSITIVE_NAMES as SENSITIVE_NAMES
from agent.workspace.protected import SENSITIVE_SUFFIXES as SENSITIVE_SUFFIXES
from agent.workspace.protected import ProtectedPaths, is_sensitive_path

IGNORED_DIRS = {
    ".git",
    ".hg",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
}

BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".gz", ".tar",
    ".so", ".dylib", ".dll", ".pyc", ".woff", ".woff2", ".mp4", ".wasm",
}


class Workspace:
    """单次运行使用的沙箱目录。"""

    def __init__(self, root: str | os.PathLike[str], max_file_bytes: int = 512_000,
                 allowed_roots: list[Path] | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        if allowed_roots is not None:
            roots = [Path(item).expanduser().resolve() for item in allowed_roots]
            if not any(self.root == item or item in self.root.parents for item in roots):
                raise SandboxViolation(
                    f"workspace {self.root} is outside allowed roots: "
                    + ", ".join(str(item) for item in roots)
                )
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_file_bytes = max_file_bytes

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助方法
        return f"Workspace({self.root})"

    # -- 路径处理 -----------------------------------------------------------

    def resolve(self, relative: str) -> Path:
        if relative is None:
            raise SandboxViolation("no path given")
        candidate = Path(str(relative).strip())
        if candidate.is_absolute():
            raise SandboxViolation(f"absolute paths are not allowed: {relative}")
        if any(part == ".." for part in candidate.parts):
            raise SandboxViolation(f"path escapes the workspace: {relative}")

        target = (self.root / candidate).resolve()
        # `resolve()` 会跟随符号链接，因此也能发现工作区内指向磁盘其他位置的链接。
        if target != self.root and self.root not in target.parents:
            raise SandboxViolation(f"path escapes the workspace: {relative}")
        return target

    def relative(self, path: Path) -> str:
        try:
            # 工具结果会进入提示词、追踪和评测，因此无论宿主系统是什么，
            # 都使用模型更稳定地理解的 POSIX 分隔符。
            relative = path.relative_to(self.root)
            return relative.as_posix() or "."
        except ValueError:  # pragma: no cover - 只有上面的逻辑存在缺陷时才会触发
            return path.as_posix()

    # -- 输入输出 -----------------------------------------------------------

    def read(self, relative: str) -> str:
        path = self.resolve(relative)
        if not path.exists():
            raise SandboxViolation(f"no such file: {relative}")
        if path.is_dir():
            raise SandboxViolation(f"{relative} is a directory")
        size = path.stat().st_size
        if size > self.max_file_bytes:
            raise SandboxViolation(
                f"{relative} is {size} bytes, over the {self.max_file_bytes} byte read limit"
            )
        return self.decode_text(path, path.read_bytes())

    def decode_text(self, path: Path, data: bytes) -> str:
        """Decode the exact bytes used by the file precondition, with universal newlines."""
        if path.suffix.lower() in BINARY_SUFFIXES:
            raise SandboxViolation(
                f"{self.relative(path)} looks binary; refusing to read it as text"
            )
        return data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")

    def write(self, relative: str, content: str) -> Path:
        return self.publish(relative, content.replace("\n", os.linesep).encode("utf-8"))

    def publish(
        self,
        relative: str,
        data: bytes,
        *,
        original: bytes | None = None,
        check_original: bool = False,
    ) -> Path:
        """Publish complete bytes within one directory. Cooperating writers hold the lease."""
        if len(data) > self.max_file_bytes:
            raise SandboxViolation("refusing to write a file over the size limit")
        path = ProtectedPaths(self.root).resolve(relative.strip())
        mode = None
        if path.exists():
            info = path.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise SandboxViolation("atomic write requires a regular single-link file")
            mode = stat.S_IMODE(info.st_mode)
            if not mode & 0o222 or mode & 0o7000:
                raise SandboxViolation("cannot replace read-only or special mode file")
            # Check the file's ACL even if its parent permits replacement.
            os.close(os.open(path, os.O_WRONLY))
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=".aca-write-", suffix=".log")
        temp = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if mode is not None:
                temp.chmod(mode)
            if check_original and (path.read_bytes() if path.exists() else None) != original:
                raise SandboxViolation("file changed during atomic write")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        return path

    def exists(self, relative: str) -> bool:
        try:
            return self.resolve(relative).exists()
        except SandboxViolation:
            return False

    def walk(self, relative: str = ".", max_entries: int = 400) -> list[str]:
        base = self.resolve(relative)
        if not base.exists():
            raise SandboxViolation(f"no such directory: {relative}")
        out: list[str] = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for name in sorted(filenames):
                out.append(self.relative(Path(dirpath) / name))
                if len(out) >= max_entries:
                    return out
        return out

    def tree(self, relative: str = ".") -> list[str]:
        """只列出一层内容；目录优先，并使用末尾斜杠标记。"""
        base = self.resolve(relative)
        if not base.is_dir():
            raise SandboxViolation(f"{relative} is not a directory")
        entries = [e for e in base.iterdir() if e.name not in IGNORED_DIRS]
        dirs = sorted(f"{e.name}/" for e in entries if e.is_dir())
        files = sorted(
            f"{e.name}  ({e.stat().st_size}b)" for e in entries if e.is_file()
        )
        return dirs + files

    def snapshot(self) -> dict[str, str]:
        """供评测框架比较前后差异的低成本内容映射。"""
        return {p: self.read(p) for p in self.walk() if _is_text(p)}

    def sensitive_files(self) -> list[str]:
        """列出需要在容器内遮蔽的敏感路径（.env、私钥、.ssh 目录）。

        与 `ProtectedPaths.assert_no_sensitive_files` 同一口径：断言层负责拒绝创建
        任务，本方法供 DockerBackend 在挂载时用 `/dev/null` 覆盖残余文件。
        """
        found: list[str] = []
        for item in ProtectedPaths(self.root).inventory():
            if is_sensitive_path(item.path):
                found.append(item.path)
        return found

    def destroy(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def _is_text(relative: str) -> bool:
    return Path(relative).suffix.lower() not in BINARY_SUFFIXES
