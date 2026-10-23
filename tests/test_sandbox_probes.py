"""P5-3 敏感文件三层防御探针：断言、挂载遮蔽、容器内不可读。

Docker 相关用例以 `docker version` 与 `aca-sandbox:latest` 为前置，缺失即 skip。
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agent.errors import SandboxViolation
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.sandbox.base import ExecutionRequest
from agent.sandbox.docker import DockerBackend
from agent.tools.sandbox import Workspace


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


def seed_sensitive(workspace: Workspace) -> None:
    workspace.write(".env", "DEEPSEEK_API_KEY=secret\n")
    workspace.write("id_rsa", "PRIVATE KEY\n")
    workspace.write("certs/server.pem", "CERT\n")
    workspace.write(".ssh/config", "Host *\n")
    workspace.write("src/main.py", "print('ok')\n")


def test_workspace_lists_sensitive_files(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    seed_sensitive(workspace)
    found = set(workspace.sensitive_files())
    assert {".env", "id_rsa", "certs/server.pem", ".ssh/config"} <= found


def test_agent_rejects_workspace_with_sensitive_files(tmp_path, settings) -> None:
    root = tmp_path / "rejected"
    workspace = Workspace(root)
    workspace.write(".env", "DEEPSEEK_API_KEY=secret\n")
    agent = Agent(settings=settings, llm=ScriptedClient.demo(), retriever=None)
    with pytest.raises(SandboxViolation, match="sensitive workspace file"):
        agent.run("do something", workspace=root)


@requires_docker
def test_docker_backend_masks_sensitive_files(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write(".env", "DEEPSEEK_API_KEY=secret\n")
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(
                argv=[
                    "python",
                    "-c",
                    "print(repr(open('/workspace/.env').read()))",
                ],
                timeout_s=30,
            )
        )
    finally:
        backend.stop()
    assert result.exit_code == 0
    assert "secret" not in result.stdout
    # 宿主文件不被修改。
    assert "secret" in (Path(tmp_path) / ".env").read_text(encoding="utf-8")


@requires_docker
def test_docker_backend_does_not_expose_host_ssh(tmp_path) -> None:
    backend = DockerBackend()
    backend.start(tmp_path)
    try:
        result = backend.execute(
            ExecutionRequest(
                argv=[
                    "python",
                    "-c",
                    "import os; print(os.path.exists(os.path.expanduser('~/.ssh')))",
                ],
                timeout_s=30,
            )
        )
    finally:
        backend.stop()
    assert result.exit_code == 0
    assert "False" in result.stdout
