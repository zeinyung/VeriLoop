"""DockerBackend：在容器内执行命令，`docker create` 一次 + 多次 `docker exec` 复用。

设计约束（§3.3）：默认无网络；根文件系统只读，只把本次工作区 rw 挂到 `/workspace`；
`/tmp` 用 64MB tmpfs；非 root、`--cap-drop ALL`、`no-new-privileges`；
内存/CPU/PID 受限；命令级 timeout 用 `docker kill` 收敛，避免挂起进程。

Docker 不可用时构造/启动直接失败并提示，**不静默回退 LocalBackend**；`local` 只能由
使用者显式选择（`ACA_SANDBOX=local`）。
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from agent.errors import SandboxViolation, ToolError
from agent.sandbox.base import ExecutionRequest
from agent.types import ExecutionResult

log = logging.getLogger(__name__)

DOCKER = "docker"
DEFAULT_USER = "1000:1000"
# 只有解释器相关变量允许进入容器；任何 *API_KEY/TOKEN/SECRET/PASSWORD 永不透传。
ENV_ALLOWLIST = {
    "PYTHONPATH",
    "PYTHONIOENCODING",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONUNBUFFERED",
}
SENSITIVE_MARKERS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD")


class SandboxUnavailable(ToolError):
    """No command dispatched. Keep the checkpoint available for manual recovery."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            error_type="sandbox_unavailable",
            recoverability="stop",
            execution_attempted=False,
            counts_toward_streak=False,
        )


def sandbox_user(workspace: Path) -> str:
    """Linux bind mounts retain ownership, including atomic writes with mode 0600."""
    if sys.platform == "linux":
        uid, gid = os.geteuid(), os.getegid()
        # Never select an identity supplied by a different workspace owner.
        if uid >= 1000 and gid >= 1000 and workspace.stat().st_uid == uid:
            return f"{uid}:{gid}"
    return DEFAULT_USER


def valid_image_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", value) is not None


def _bind(source: Path, target: str) -> str:
    # Docker --mount uses CSV, including on workspaces whose paths contain commas.
    escaped = str(source).replace('"', '""')
    return f'type=bind,"src={escaped}",dst={target}'


def _memory_bytes(limit: str) -> int:
    match = re.fullmatch(r"([0-9]+)([kmg]?)b?", limit.lower())
    if not match or not int(match[1]):
        raise SandboxUnavailable("unsupported Docker memory limit")
    return int(match[1]) * 1024 ** "bkmg".index(match[2] or "b")


# Keep the command as argv. Isolated mode prevents workspace modules or PYTHONPATH from
# replacing the launcher. The child inherits the original environment and standard streams.
_EXEC = """
import os, sys
status = os.spawnvp(os.P_WAIT, sys.argv[1], sys.argv[1:])
code = 128 - status if status < 0 else status
os.write(2, ("ACA_EXIT=%d" % code).encode("ascii"))
sys.exit(code)
"""


class DockerBackend:
    """容器内执行；接口与 LocalBackend 相同。"""

    name = "docker"

    def __init__(
        self,
        *,
        image: str = "aca-sandbox:latest",
        memory: str = "512m",
        cpus: str = "1",
        pids_limit: int = 128,
        protected_tests: Path | None = None,
        rebuild_marker: Path | None = None,
    ) -> None:
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.protected_tests = protected_tests
        self._marker = rebuild_marker
        self._rebuilt = False
        self._started_at = ""
        self._root: Path | None = None
        self._container: str | None = None

    def start(self, workspace: Path) -> None:
        if self._container is not None:
            raise SandboxUnavailable("sandbox is already running")
        self._root = workspace.resolve()
        inspected = self._run([DOCKER, "image", "inspect", "--format", "{{.Id}}", "--", self.image])
        identity = inspected.stdout.strip()
        if (
            inspected.returncode
            or not valid_image_id(identity)
            or (valid_image_id(self.image) and identity != self.image)
        ):
            raise SandboxUnavailable(
                f"Cannot verify local Docker image {self.image}. Restore the original image "
                "and retry manually."
            )
        self.image = identity
        self._create()

    def _create(self) -> None:
        if self._root is None or not self._root.is_dir() or self._root.resolve() != self._root:
            raise SandboxUnavailable("sandbox workspace is unavailable or changed")
        command = [
            DOCKER,
            "create",
            "--pull=never",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=64m",
            "--user",
            sandbox_user(self._root),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--memory",
            self.memory,
            "--cpus",
            self.cpus,
            "--pids-limit",
            str(self.pids_limit),
            "--mount",
            _bind(self._root, "/workspace"),
            "-w",
            "/workspace",
        ]
        if self.protected_tests is not None:
            snapshot = self.protected_tests.resolve()
            if not snapshot.is_dir() or snapshot.is_relative_to(self._root):
                raise SandboxUnavailable("invalid protected test snapshot")
            command += ["--mount", _bind(snapshot, "/aca-protected") + ",readonly"]
        # 第二层防御：工作区里仍存在的敏感文件在容器内用 /dev/null 空文件覆盖。
        # 延迟导入避免 tools 包初始化时的循环依赖。
        from agent.tools.sandbox import Workspace

        for relative in Workspace(self._root).sensitive_files():
            command += ["-v", f"/dev/null:/workspace/{relative}:ro"]
        command += [self.image, "sleep", "infinity"]
        created = self._run(command)
        container = created.stdout.strip()
        if created.returncode or not re.fullmatch("[0-9a-f]{64}", container):
            raise SandboxUnavailable("docker create failed; check image and bind mounts")
        # Only a successful create grants ownership. Never remove a name derived from a path.
        self._container = container
        self._started_at = ""
        try:
            if self._run([DOCKER, "start", container]).returncode or not self._ready():
                raise SandboxUnavailable("sandbox did not start with the required configuration")
        except SandboxUnavailable:
            self._remove_container()
            raise

    @staticmethod
    def _missing(stderr: str) -> bool:
        return "No such container:" in stderr or "No such object:" in stderr

    def _ready(self) -> bool:
        assert self._container and self._root
        result = self._run([DOCKER, "container", "inspect", self._container])
        if result.returncode:
            if self._missing(result.stderr):
                return False
            raise SandboxUnavailable("cannot inspect Docker sandbox")
        try:
            (info,) = json.loads(result.stdout)
            state = info["State"]
            if not state["Running"] or (
                self._started_at and state["StartedAt"] != self._started_at
            ):
                return False
            host = info["HostConfig"]
            mounts = {m["Destination"]: m for m in info["Mounts"]}
            expected = {"/workspace": (self._root, True)}
            if self.protected_tests is not None:
                expected["/aca-protected"] = (self.protected_tests.resolve(), False)
            valid = (
                info["Id"] == self._container
                and info["Image"] == self.image
                and info["Config"]["User"] == sandbox_user(self._root)
                and host["NetworkMode"] == "none"
                and host["ReadonlyRootfs"]
                and not host["Privileged"]
                and not host["CapAdd"]
                and "ALL" in host["CapDrop"]
                and "no-new-privileges" in host["SecurityOpt"]
                and host["Tmpfs"] == {"/tmp": "rw,size=64m"}
                and host["PidsLimit"] == self.pids_limit
                and host["NanoCpus"] == int(float(self.cpus) * 1_000_000_000)
                and host["Memory"] == _memory_bytes(self.memory)
                and all(
                    mounts[name]["Type"] == "bind"
                    and Path(mounts[name]["Source"]) == path
                    and mounts[name]["RW"] is writable
                    for name, (path, writable) in expected.items()
                )
            )
            if not valid or not state["StartedAt"]:
                raise SandboxUnavailable("Docker sandbox image, isolation or mount mismatch")
            self._started_at = state["StartedAt"]
        except (KeyError, ValueError, TypeError) as exc:
            raise SandboxUnavailable("invalid Docker sandbox inspection") from exc
        return True

    def _reserve_rebuild(self) -> None:
        # Agent.run already owns run_lock. Reserve before creation even if the process dies.
        exhausted = "Docker sandbox rebuild already used; manual recovery required"
        if self._rebuilt:
            raise SandboxUnavailable(exhausted)
        if self._marker is not None:
            try:
                if self._marker.resolve() != self._marker.absolute():
                    raise SandboxUnavailable("unsafe sandbox rebuild marker path")
                self._marker.parent.mkdir(parents=True, exist_ok=True)
                with self._marker.open("xb") as stream:
                    stream.write(b"1\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            except FileExistsError as exc:
                raise SandboxUnavailable(exhausted) from exc
            except OSError as exc:
                raise SandboxUnavailable("cannot persist Docker rebuild reservation") from exc
        self._rebuilt = True

    def execute(
        self,
        req: ExecutionRequest,
        *,
        before_dispatch: Callable[[], None] | None = None,
        allow_rebuild: bool = True,
    ) -> ExecutionResult:
        if self._container is None or self._root is None:
            raise SandboxUnavailable("docker backend is not started")
        if req.network:
            raise SandboxViolation("network access is not available inside the sandbox")
        if not self._ready():
            if not allow_rebuild:
                raise SandboxUnavailable("original Docker sandbox was lost")
            self._reserve_rebuild()
            log.warning("rebuilding lost sandbox %s before dispatch", self._container)
            self._remove_container()
            self._create()
        assert self._container is not None
        command = [DOCKER, "exec", "-i"]
        for key, value in req.env.items():
            lowered = key.upper()
            if key in ENV_ALLOWLIST and not any(marker in lowered for marker in SENSITIVE_MARKERS):
                command += ["-e", f"{key}={value}"]
        workdir = self._container_cwd(req.cwd)
        if workdir is not None:
            command += ["-w", workdir]
        # Docker CLI errors and program exits share the same status codes. Require a
        # matching completion trailer instead of guessing from localized error messages.
        command += [self._container, "python", "-I", "-S", "-c", _EXEC, *req.argv]
        if before_dispatch:
            before_dispatch()
        started = time.perf_counter()
        try:
            proc = subprocess.run(  # noqa: S603 - argv 由 harness/工具构造，不交给 Shell
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=req.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            self._kill()
            return ExecutionResult(
                exit_code=None,
                stdout="",
                stderr="",
                timed_out=True,
                duration_ms=int((time.perf_counter() - started) * 1000),
                backend="docker",
            )
        except OSError:
            return ExecutionResult(
                exit_code=None,
                backend="docker",
                stdout="",
                stderr="",
                blocked_reason="Docker exec transport unavailable",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        trailer = f"ACA_EXIT={proc.returncode}"
        completed = proc.returncode >= 0 and proc.stderr.endswith(trailer)
        return ExecutionResult(
            exit_code=proc.returncode if completed else None,
            blocked_reason=None if completed else "Docker command outcome unknown",
            stdout=proc.stdout or "",
            stderr=proc.stderr.removesuffix(trailer),
            duration_ms=int((time.perf_counter() - started) * 1000),
            backend="docker",
        )

    def stop(self) -> None:
        self._remove_container()
        self._root = None

    def _container_cwd(self, host_cwd: str | None) -> str | None:
        if host_cwd is None or self._root is None:
            return "/workspace"
        try:
            relative = Path(host_cwd).resolve().relative_to(self._root)
        except ValueError:
            return "/workspace"
        return "/workspace" if str(relative) == "." else f"/workspace/{relative.as_posix()}"

    def _kill(self) -> None:
        if self._container is None:
            return
        log.warning("killing sandbox container %s after a timeout", self._container)
        self._cleanup(["kill", self._container])

    def _cleanup(self, args: list[str]) -> None:
        try:
            result = self._run([DOCKER, *args])
            if result.returncode and not self._missing(result.stderr):
                log.warning("Docker %s failed for sandbox %s", args[0], self._container)
        except SandboxUnavailable as exc:
            log.warning("sandbox %s cleanup failed: %s", self._container, exc)

    def _remove_container(self) -> None:
        if self._container is not None:
            self._cleanup(["rm", "-f", self._container])
            self._container = None

    @staticmethod
    def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(  # noqa: S603 - 固定 docker argv，不交给 Shell
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxUnavailable(f"Docker {command[1]} unavailable or timed out") from exc
