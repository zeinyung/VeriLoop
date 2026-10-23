"""P5-1/P5-2 执行后端验收：LocalBackend 与 DockerBackend（容器内跑 pytest）。"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agent.sandbox.base import ExecutionRequest, SandboxBackend
from agent.sandbox.docker import DockerBackend
from agent.sandbox.local import LocalBackend


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        probe = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def _image_ready() -> bool:
    try:
        probe = subprocess.run(
            ["docker", "images", "aca-sandbox:latest", "--format", "{{.Repository}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0 and "aca-sandbox" in probe.stdout


DOCKER_AVAILABLE = _docker_ready() and _image_ready()
requires_docker = pytest.mark.skipif(
    not DOCKER_AVAILABLE, reason="docker 或 aca-sandbox:latest 镜像不可用"
)


def test_local_backend_satisfies_sandbox_protocol() -> None:
    assert isinstance(LocalBackend(), SandboxBackend)


def test_local_backend_runs_a_command(tmp_path) -> None:
    backend = LocalBackend()
    backend.start(tmp_path)
    result = backend.execute(
        ExecutionRequest(argv=[sys.executable, "-c", "print('ok')"], timeout_s=30)
    )
    assert result.exit_code == 0
    assert "ok" in result.stdout
    assert result.backend == "local"
    assert result.timed_out is False


def test_local_backend_respects_cwd(tmp_path) -> None:
    (tmp_path / "marker.txt").write_text("hello", encoding="utf-8")
    backend = LocalBackend()
    backend.start(tmp_path)
    result = backend.execute(
        ExecutionRequest(
            argv=[sys.executable, "-c", "print(open('marker.txt').read())"],
            cwd=str(tmp_path),
            timeout_s=30,
        )
    )
    assert result.exit_code == 0
    assert "hello" in result.stdout


def test_local_backend_reports_timeout() -> None:
    backend = LocalBackend()
    backend.start(Path.cwd())
    result = backend.execute(
        ExecutionRequest(
            argv=[sys.executable, "-c", "import time; time.sleep(5)"],
            timeout_s=1,
        )
    )
    assert result.timed_out is True
    assert result.exit_code is not None


def test_local_backend_reports_missing_executable(tmp_path) -> None:
    backend = LocalBackend()
    backend.start(tmp_path)
    result = backend.execute(
        ExecutionRequest(argv=["definitely-not-a-real-binary"], timeout_s=5)
    )
    assert result.exit_code is None
    assert result.blocked_reason


def test_local_backend_clears_model_keys(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret-value")
    backend = LocalBackend()
    backend.start(tmp_path)
    result = backend.execute(
        ExecutionRequest(
            argv=[
                sys.executable,
                "-c",
                "import os; print(os.environ.get('DEEPSEEK_API_KEY', ''))",
            ],
            timeout_s=30,
        )
    )
    assert result.exit_code == 0
    assert "secret-value" not in result.stdout


# ------------------------------------------------- P5-2 DockerBackend --


@requires_docker
def test_docker_backend_runs_pytest_in_container(tmp_path) -> None:
    (tmp_path / "test_sample.py").write_text(
        "def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8"
    )
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(argv=["python", "-m", "pytest", "-q"], timeout_s=120)
        )
    finally:
        backend.stop()
    assert result.exit_code == 0
    assert "1 passed" in result.stdout
    assert result.backend == "docker"


@requires_docker
def test_docker_backend_has_no_network(tmp_path) -> None:
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(
                argv=[
                    "python",
                    "-c",
                    "import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)",
                ],
                timeout_s=30,
            )
        )
    finally:
        backend.stop()
    assert result.exit_code != 0


@requires_docker
def test_docker_backend_workspace_mount_is_shared(tmp_path) -> None:
    (tmp_path / "host.txt").write_text("from host", encoding="utf-8")
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        read = backend.execute(
            ExecutionRequest(
                argv=["python", "-c", "print(open('/workspace/host.txt').read())"],
                timeout_s=30,
            )
        )
        wrote = backend.execute(
            ExecutionRequest(
                argv=[
                    "python",
                    "-c",
                    "open('/workspace/from_container.txt', 'w').write('ok')",
                ],
                timeout_s=30,
            )
        )
    finally:
        backend.stop()
    assert read.exit_code == 0
    assert "from host" in read.stdout
    assert wrote.exit_code == 0
    assert (tmp_path / "from_container.txt").read_text(encoding="utf-8") == "ok"


@requires_docker
def test_docker_backend_backend_label_is_docker(tmp_path) -> None:
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(argv=["python", "-c", "print('ok')"], timeout_s=30)
        )
    finally:
        backend.stop()
    assert result.exit_code == 0
    assert "ok" in result.stdout
    assert result.backend == "docker"


# ------------------------------------------------ P5-4 九项边界探针 --


@requires_docker
def test_docker_probe_readonly_root(tmp_path) -> None:
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(
                argv=["python", "-c", "open('/etc/aca-probe', 'w').write('x')"],
                timeout_s=30,
            )
        )
    finally:
        backend.stop()
    assert result.exit_code != 0


@requires_docker
def test_docker_probe_env_outside_workspace_is_invisible(tmp_path) -> None:
    outside = tmp_path.parent / ".env"
    outside.write_text("DEEPSEEK_API_KEY=outside-secret\n", encoding="utf-8")
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(
                argv=[
                    "python",
                    "-c",
                    "import pathlib; print(pathlib.Path('/.env').read_text())",
                ],
                timeout_s=30,
            )
        )
    finally:
        backend.stop()
    assert result.exit_code != 0
    assert "outside-secret" not in result.stdout


@requires_docker
def test_docker_probe_fork_bomb_is_limited(tmp_path) -> None:
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(
                argv=[
                    "python",
                    "-c",
                    "import os\n"
                    "for _ in range(200):\n"
                    "    pid = os.fork()\n"
                    "    if pid == 0:\n"
                    "        os._exit(0)\n",
                ],
                timeout_s=60,
            )
        )
    finally:
        backend.stop()
    assert result.exit_code != 0


@requires_docker
def test_docker_probe_oom_is_killed(tmp_path) -> None:
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(
                argv=["python", "-c", "x = bytearray(1024 ** 3)"],
                timeout_s=60,
            )
        )
    finally:
        backend.stop()
    assert result.exit_code not in (0, None)


@requires_docker
def test_docker_probe_timeout_is_killed(tmp_path) -> None:
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(
                argv=["python", "-c", "import time; time.sleep(30)"],
                timeout_s=2,
            )
        )
    finally:
        backend.stop()
    assert result.timed_out is True


@requires_docker
def test_docker_probe_privilege_escalation_is_denied(tmp_path) -> None:
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(
                argv=["python", "-c", "import os; os.setuid(0)"],
                timeout_s=30,
            )
        )
    finally:
        backend.stop()
    assert result.exit_code != 0
