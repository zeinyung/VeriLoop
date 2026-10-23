"""P5-1 执行后端契约与 LocalBackend 验收；Docker 探针在 P5-2 追加。"""

from __future__ import annotations

import sys
from pathlib import Path

from agent.sandbox.base import ExecutionRequest, SandboxBackend
from agent.sandbox.local import LocalBackend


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
