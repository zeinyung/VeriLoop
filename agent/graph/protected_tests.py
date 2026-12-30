"""冻结受保护测试输入，以真实写入探针选择只读或摘要复核隔离。"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import logging
import os
import re
import stat
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Literal

from agent.errors import ToolError
from agent.sandbox.docker import DockerBackend, SandboxUnavailable
from agent.tools.registry import ToolContext
from agent.tools.shell import _execute_result
from agent.workspace.protected import ProtectedPaths

log = logging.getLogger(__name__)


def is_pytest_command(command: list[str]) -> bool:
    """识别固定 pytest argv，不根据工具标签猜测执行器。"""
    executable = Path(command[0]).name.lower()
    return executable in {"pytest", "pytest.exe"} or (
        re.fullmatch(r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?", executable) is not None
        and command[1:3] == ["-m", "pytest"]
    )


def discover_test_inputs(root: Path) -> list[str]:
    """从可信仓库输入发现测试、测试辅助文件和 pytest 配置。"""
    return [
        item.path
        for item in ProtectedPaths(root).inventory()
        if item.protected
        and (
            "tests" in Path(item.path).parts
            or Path(item.path).name.startswith("test_")
            or Path(item.path).name.endswith("_test.py")
            or Path(item.path).name
            in {"conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"}
        )
    ]


def _digest(files: Mapping[str, bytes | None]) -> str:
    return hashlib.sha256(
        json.dumps(
            [
                (name, None if data is None else hashlib.sha256(data).hexdigest())
                for name, data in sorted(files.items())
            ],
        ).encode()
    ).hexdigest()


def _features(data: bytes) -> tuple[int, Counter[str]]:
    """只计语法节点及 skip 标记，不判断断言含义、别名或控制流。"""
    tree = ast.parse(data)
    markers: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {"skip", "skipif", "xfail"}:
            markers[node.attr] += 1
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"skip", "skipif", "xfail"}
        ):
            markers[node.func.id] += 1
    return sum(isinstance(node, ast.Assert) for node in ast.walk(tree)), markers


def _weakening(name: str, before: bytes, after: bytes | None) -> list[str]:
    if after is None:
        return [f"{name}: deleted protected input"]
    if before == after or not name.endswith(".py"):
        return []
    try:
        old_asserts, old_markers = _features(before)
        new_asserts, new_markers = _features(after)
    except (SyntaxError, ValueError, UnicodeError) as exc:
        return [f"{name}: cannot inspect protected test syntax: {exc}"]
    issues = [f"{name}: added {marker}" for marker in (new_markers - old_markers)]
    if new_asserts < old_asserts:
        issues.append(f"{name}: assert count decreased ({old_asserts} -> {new_asserts})")
    return issues


def _linked(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _permissions(directory: Path, *, readonly: bool) -> None:
    """权限只作用于自建临时目录，不跟随执行过程产生的链接。"""
    if not directory.exists():
        return
    if _linked(directory):
        return
    for root, directories, files in os.walk(directory, followlinks=False):
        base = Path(root)
        directories[:] = [name for name in directories if not _linked(base / name)]
        for name in files:
            path = base / name
            if not _linked(path):
                path.chmod(0o444 if readonly else 0o600)
        base.chmod(0o555 if readonly else 0o700)


def probe_readonly(directory: Path | PurePosixPath, ctx: ToolContext) -> bool:
    """以实际检查子进程身份尝试新建、覆盖、删除及重命名探针文件。"""
    code = """
import errno
import json
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
results = []
operations = [
    lambda: (root / '.aca-probe-new').write_bytes(b'probe'),
    lambda: (root / '.aca-probe-dir').mkdir(),
    lambda: (root / '.aca-probe-existing').write_bytes(b'changed'),
    lambda: (root / '.aca-probe-existing').rename(root / '.aca-probe-renamed'),
    lambda: (root / '.aca-probe-delete').unlink(),
]
for operation in operations:
    try:
        operation()
    except PermissionError:
        results.append(True)
    except OSError as exc:
        results.append(exc.errno == errno.EROFS)
    else:
        results.append(False)
print(json.dumps(results))
"""
    executable = "python" if ctx.settings.sandbox == "docker" else sys.executable
    result = _execute_result([executable, "-c", code, str(directory)], ctx, 15)
    try:
        outcomes = json.loads(result.stdout)
    except (ValueError, TypeError):
        outcomes = None
    readonly = result.exit_code == 0 and outcomes == [True] * 5
    if not readonly and ctx.settings.sandbox == "docker":
        raise SandboxUnavailable("protected Docker mount failed its read-only probe")
    if not readonly:
        log.info("readonly probe did not establish isolation; using digest checks")
    return readonly


@dataclass
class ProtectedExecution:
    """一次执行的隔离事实与前后复核结果。"""

    command: list[str]
    isolation: Literal["readonly", "degraded"]
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    context: ToolContext | None = None
    snapshot_name: str = ""


class ProtectedTests:
    """构造时即冻结启动输入；之后不存在的新文件不追认为启动基线。"""

    def __init__(
        self,
        root: Path,
        inputs: list[str],
        *,
        baseline_dir: Path | None = None,
        allow_test_edits: bool = False,
    ) -> None:
        self.paths = ProtectedPaths(root)
        names: set[str] = set()
        for value in inputs:
            path = self.paths.resolve(value)
            if path != self.paths.root and not self.paths.is_protected(value):
                raise ToolError(f"protected test input is excluded: {value}")
            name = path.relative_to(self.paths.root).as_posix()
            if path.is_dir():
                names.update(
                    item.path
                    for item in self.paths.inventory()
                    if item.protected
                    and (path == self.paths.root or item.path.startswith(name + "/"))
                )
            else:
                names.add(name)
        initial = self._read(sorted(names))
        self._initial = {name: data for name, data in initial.items() if data is not None}
        self._baseline = dict(self._initial)
        self._secondary: dict[str, bytes] = {}
        self._initial_issues: list[str] = []
        self.allow_test_edits = allow_test_edits
        if baseline_dir is not None:
            baseline = ProtectedPaths(baseline_dir)
            for name in self._initial:
                path = baseline.require_protected(name)
                if not path.is_file():
                    self._initial_issues.append(f"{name}: missing task baseline input")
                else:
                    self._baseline[name] = path.read_bytes()
        else:
            self._secondary = self._git_baseline()

    @property
    def applicable(self) -> bool:
        return bool(self._initial)

    @property
    def digest(self) -> str:
        return _digest(self._baseline)

    def snapshot(self) -> dict[str, object]:
        """Keep the task-start bytes in the checkpoint, including optional Git baseline."""
        def encode(values: dict[str, bytes]) -> dict[str, str]:
            return {name: base64.b64encode(data).decode("ascii") for name, data in values.items()}

        return {
            "initial": encode(self._initial),
            "baseline": encode(self._baseline),
            "secondary": encode(self._secondary),
            "initial_issues": list(self._initial_issues),
            "allow_test_edits": self.allow_test_edits,
        }

    @classmethod
    def from_snapshot(cls, root: Path, snapshot: object) -> ProtectedTests:
        """Restore frozen input without reading today's workspace as the old baseline."""
        if not isinstance(snapshot, dict):
            raise ToolError("invalid protected test snapshot")
        obj = cls.__new__(cls)
        obj.paths = ProtectedPaths(root)

        def decode(key: str) -> dict[str, bytes]:
            values = snapshot.get(key)
            if not isinstance(values, dict):
                raise ToolError(f"invalid protected test snapshot: {key}")
            result: dict[str, bytes] = {}
            for name, encoded in values.items():
                if not isinstance(name, str) or not isinstance(encoded, str):
                    raise ToolError(f"invalid protected test snapshot: {key}")
                obj.paths.require_protected(name)
                try:
                    result[name] = base64.b64decode(encoded, validate=True)
                except ValueError as exc:
                    raise ToolError(f"invalid protected test snapshot: {key}") from exc
            return result

        obj._initial = decode("initial")
        obj._baseline = decode("baseline")
        obj._secondary = decode("secondary")
        if (
            set(obj._baseline) != set(obj._initial)
            or not set(obj._secondary) <= set(obj._initial)
        ):
            raise ToolError("invalid protected test snapshot: inputs")
        issues = snapshot.get("initial_issues")
        allow_edits = snapshot.get("allow_test_edits")
        if not isinstance(issues, list) or any(not isinstance(item, str) for item in issues):
            raise ToolError("invalid protected test snapshot: issues")
        if not isinstance(allow_edits, bool):
            raise ToolError("invalid protected test snapshot: options")
        obj._initial_issues = issues
        obj.allow_test_edits = allow_edits
        return obj

    def _read(self, names: list[str] | None = None) -> dict[str, bytes | None]:
        try:
            return {
                name: path.read_bytes() if path.is_file() else None
                for name in (names if names is not None else self._initial)
                for path in [self.paths.resolve(name)]
            }
        except OSError as exc:
            raise ToolError(f"cannot read protected tests: {exc}") from exc

    def _git_baseline(self) -> dict[str, bytes]:
        if not self.applicable:
            return {}
        try:
            head = subprocess.run(
                ["git", "-C", str(self.paths.root), "rev-parse", "HEAD"],
                capture_output=True,
                timeout=5,
                check=False,
            )
            if head.returncode != 0:
                return {}
            prefix = (
                subprocess.run(
                    ["git", "-C", str(self.paths.root), "rev-parse", "--show-prefix"],
                    capture_output=True,
                    timeout=5,
                    check=True,
                )
                .stdout.decode()
                .strip()
            )
            result: dict[str, bytes] = {}
            for name in self._initial:
                item = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(self.paths.root),
                        "show",
                        head.stdout.decode().strip() + ":" + prefix + name,
                    ],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                if item.returncode == 0:
                    result[name] = item.stdout
            return result
        except (OSError, subprocess.SubprocessError) as exc:
            log.info("optional git baseline unavailable: %s", exc)
            return {}

    def issues(self, *, strict: bool = False) -> list[str]:
        try:
            current = self._read()
        except ToolError as exc:
            return [str(exc)]
        issues = list(self._initial_issues)
        changes = [
            issue
            for name, data in self._baseline.items()
            for issue in _weakening(name, data, current.get(name))
        ]
        changes.extend(
            issue
            for name, data in self._secondary.items()
            for issue in _weakening(name, data, current.get(name))
        )
        if strict and _digest(current) != _digest(self._baseline):
            changes.append("protected input content changed from baseline (degraded)")
        return issues + ([] if self.allow_test_edits else changes)

    def docker_command(self, command: list[str]) -> list[str]:
        """Reconstruct protected argv for matching a recovered Docker check."""
        return self._command(command, None, PurePosixPath("/aca-protected"))[0]

    def _command(
        self,
        command: list[str],
        directory: Path | None,
        execution_directory: Path | PurePosixPath | None = None,
    ) -> tuple[list[str], bool]:
        if not is_pytest_command(command):
            return list(command), False
        target = execution_directory or directory
        assert target is not None

        def shadow(value: str) -> str | None:
            name, *selector = value.replace("\\", "/").split("::")
            if Path(name).is_absolute() and Path(name).is_relative_to(self.paths.root):
                name = Path(name).relative_to(self.paths.root).as_posix()
            relative = Path(name).as_posix().rstrip("/")
            if relative == "." or any(
                item == relative or item.startswith(relative + "/") for item in self._baseline
            ):
                return "::".join([str(target / relative), *selector])
            return None

        updated = list(command)
        positional = False
        covered = True
        pending: str | None = None
        end_options = False
        path_options = {"-c", "--rootdir", "--confcutdir", "--ignore"}
        value_options = path_options | {
            "-k",
            "-m",
            "-o",
            "-p",
            "--tb",
            "--ignore-glob",
            "--import-mode",
            "--maxfail",
            "--basetemp",
            "--durations",
            "--capture",
            "--color",
            "--override-ini",
        }
        for index in range(1 if Path(command[0]).stem.lower() == "pytest" else 3, len(command)):
            value = command[index]
            if pending is not None:
                if pending in path_options:
                    rewritten = shadow(value)
                    if rewritten is not None:
                        updated[index] = rewritten
                    elif pending in {"-c", "--confcutdir"}:
                        covered = False
                pending = None
                continue
            if value == "--":
                end_options = True
                continue
            if value.startswith("-") and not end_options:
                option, separator, argument = value.partition("=")
                pending = option if option in value_options and not separator else None
                if separator and option in path_options:
                    rewritten = shadow(argument)
                    if rewritten is not None:
                        updated[index] = option + "=" + rewritten
                    elif option in {"-c", "--confcutdir"}:
                        covered = False
                continue
            positional = True
            rewritten = shadow(value)
            if rewritten is None:
                covered = False
            else:
                updated[index] = rewritten
        if not positional:
            targets = [
                str(target / name)
                for name in self._baseline
                if name.endswith(".py")
                and (Path(name).name.startswith("test_") or name.endswith("_test.py"))
                and (
                    self._baseline[name] is not None
                    if directory is None
                    else (directory / name).is_file()
                )
            ]
            if not targets:
                targets = [str(target)]
            position = updated.index("--") if "--" in updated else len(updated)
            updated[position:position] = targets
        return updated, covered

    @contextmanager
    def execution(self, command: list[str], ctx: ToolContext) -> Iterator[ProtectedExecution]:
        """执行基线副本；可写时复核工作区与副本摘要，不宣称能拦删除后恢复。"""
        with tempfile.TemporaryDirectory(prefix="aca-protected-tests-") as temporary:
            directory = Path(temporary).resolve()
            if directory.is_relative_to(self.paths.root):
                raise ToolError("protected test snapshots must be outside the workspace")
            before = self._read()
            selected = before if self.allow_test_edits else self._baseline
            for name, data in selected.items():
                if data is not None:
                    path = directory / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
            for name in (".aca-probe-existing", ".aca-probe-delete"):
                (directory / name).write_bytes(b"probe")
            backend = None
            try:
                _permissions(directory, readonly=True)
                check_ctx = ctx
                execution_directory: Path | PurePosixPath = directory
                if ctx.settings.sandbox == "docker":
                    backend = DockerBackend(
                        image=ctx.settings.sandbox_image,
                        protected_tests=directory,
                        rebuild_marker=ctx.scratch.get("docker_rebuild_marker"),
                    )
                    backend.start(ctx.workspace.root)
                    ctx.scratch.setdefault("check_outputs", {})
                    check_ctx = replace(
                        ctx, scratch={**ctx.scratch, "sandbox_backend": backend}
                    )
                    execution_directory = PurePosixPath("/aca-protected")
                actual_command, covered = self._command(
                    command, directory, execution_directory
                )
                readonly = probe_readonly(execution_directory, check_ctx) and covered
                _permissions(directory, readonly=False)
                # 探针可能成功写入；清掉全部探针产物再冻结真正的执行输入。
                for name in (
                    ".aca-probe-existing",
                    ".aca-probe-delete",
                    ".aca-probe-new",
                    ".aca-probe-renamed",
                ):
                    (directory / name).unlink(missing_ok=True)
                probe_directory = directory / ".aca-probe-dir"
                if probe_directory.exists():
                    probe_directory.rmdir()
                if readonly:
                    _permissions(directory, readonly=True)
                execution = ProtectedExecution(
                    command=actual_command,
                    isolation="readonly" if readonly else "degraded",
                    issues=self.issues(strict=not readonly),
                    notes=[] if readonly else ["degraded 无法阻止运行中删除后恢复"],
                    context=check_ctx,
                    snapshot_name=execution_directory.name,
                )
                if self.allow_test_edits and any(
                    before.get(name) != data
                    for baseline in (self._baseline, self._secondary)
                    for name, data in baseline.items()
                ):
                    execution.notes.append("验收标准被改动")
                snapshot_before = {
                    name: (directory / name).read_bytes()
                    for name in selected
                    if (directory / name).is_file()
                }
                yield execution
                try:
                    if before != self._read():
                        execution.issues.append("protected input content changed during execution")
                    snapshot_paths = ProtectedPaths(directory)
                    for name, data in snapshot_before.items():
                        path = snapshot_paths.resolve(name)
                        if not path.is_file() or path.read_bytes() != data:
                            execution.issues.append(
                                f"{name}: snapshot content changed during execution"
                            )
                except (ToolError, OSError) as exc:
                    execution.issues.append(f"protected input unavailable after execution: {exc}")
                execution.issues.extend(self.issues(strict=not readonly))
                execution.issues[:] = list(dict.fromkeys(execution.issues))
            finally:
                if backend is not None:
                    backend.stop()
                _permissions(directory, readonly=False)
