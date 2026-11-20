"""DockerBackend：在容器内执行命令，`docker create` 一次 + 多次 `docker exec` 复用。

设计约束（§3.3）：默认无网络；根文件系统只读，只把本次工作区 rw 挂到 `/workspace`；
`/tmp` 用 64MB tmpfs；非 root（1000:1000）、`--cap-drop ALL`、`no-new-privileges`；
内存/CPU/PID 受限；命令级 timeout 用 `docker kill` 收敛，避免挂起进程。

Docker 不可用时构造/启动直接失败并提示，**不静默回退 LocalBackend**；`local` 只能由
使用者显式选择（`ACA_SANDBOX=local`）。
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
import time
from pathlib import Path

from agent.errors import SandboxViolation, ToolError
from agent.sandbox.base import ExecutionRequest
from agent.types import ExecutionResult

log = logging.getLogger(__name__)

DOCKER = "docker"
# 只有解释器相关变量允许进入容器；任何 *API_KEY/TOKEN/SECRET/PASSWORD 永不透传。
ENV_ALLOWLIST = {
    "PYTHONPATH",
    "PYTHONIOENCODING",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONUNBUFFERED",
}
SENSITIVE_MARKERS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD")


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
    ) -> None:
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.protected_tests = protected_tests
        self._root: Path | None = None
        self._container: str | None = None

    def start(self, workspace: Path) -> None:
        self._root = Path(workspace).resolve()
        identity = str(self._root)
        if self.protected_tests is not None:
            identity += "|" + str(self.protected_tests.resolve())
        self._container = (
            "aca-sandbox-"
            + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
        )
        self._remove_container()
        command = [
            DOCKER,
            "create",
            "--name",
            self._container,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=64m",
            "--user",
            "1000:1000",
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
            "-v",
            f"{self._root}:/workspace:rw",
            "-w",
            "/workspace",
        ]
        if self.protected_tests is not None:
            snapshot = self.protected_tests.resolve(strict=True)
            if not snapshot.is_dir() or snapshot.is_relative_to(self._root):
                raise ToolError("protected test snapshot must be a directory outside the workspace")
            command += ["-v", f"{snapshot}:/aca-protected:ro"]
        # 第二层防御：工作区里仍存在的敏感文件在容器内用 /dev/null 空文件覆盖。
        # 延迟导入避免 tools 包初始化时的循环依赖。
        from agent.tools.sandbox import Workspace

        for relative in Workspace(self._root).sensitive_files():
            command += ["-v", f"/dev/null:/workspace/{relative}:ro"]
        command += [self.image, "sleep", "infinity"]
        created = self._run(command)
        if created.returncode != 0:
            raise ToolError(
                "docker create failed: " + (created.stderr or created.stdout).strip()[:500]
            )
        started = self._run([DOCKER, "start", self._container])
        if started.returncode != 0:
            self._remove_container()
            raise ToolError(
                "docker start failed: " + (started.stderr or started.stdout).strip()[:500]
            )

    def execute(self, req: ExecutionRequest) -> ExecutionResult:
        if self._container is None or self._root is None:
            raise ToolError("docker backend is not started; call start(workspace) first")
        if req.network:
            raise SandboxViolation("network access is not available inside the sandbox")
        command = [DOCKER, "exec", "-i"]
        for key, value in req.env.items():
            lowered = key.upper()
            if key in ENV_ALLOWLIST and not any(
                marker in lowered for marker in SENSITIVE_MARKERS
            ):
                command += ["-e", f"{key}={value}"]
        workdir = self._container_cwd(req.cwd)
        if workdir is not None:
            command += ["-w", workdir]
        command += [self._container, *req.argv]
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
        return ExecutionResult(
            exit_code=proc.returncode,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            duration_ms=int((time.perf_counter() - started) * 1000),
            backend="docker",
        )

    def stop(self) -> None:
        self._remove_container()
        self._container = None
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
        self._run([DOCKER, "kill", self._container])
        # 容器被 kill 后 exec 不再可用；下一次 start 会重建。
        self._container = None

    def _remove_container(self) -> None:
        if self._container is None:
            return
        self._run([DOCKER, "rm", "-f", self._container])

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
            )
        except FileNotFoundError as exc:
            raise ToolError(
                "docker CLI not found; install Docker Desktop or set ACA_SANDBOX=local"
            ) from exc
