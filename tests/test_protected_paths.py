"""P0a-4 路径规则与真实文件系统边界验收。"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from agent.errors import SandboxViolation, ToolError
from agent.workspace.protected import ProtectedPaths


@pytest.mark.parametrize(
    "relative",
    [
        "src/app.py",
        "tests/test_app.py",
        "config/settings.yaml",
        "pyproject.toml",
        "uv.lock",
        "package-lock.json",
        "Cargo.lock",
        ".gitignore",
        ".env.example",
        "Dockerfile",
        "README.md",
        "assets/logo.png",
        "custom/generated.py",
    ],
)
def test_sources_tests_config_locks_assets_protected(tmp_path: Path, relative: str) -> None:
    paths = ProtectedPaths(tmp_path)
    assert paths.is_protected(relative)
    assert paths.require_protected(relative) == tmp_path / relative


@pytest.mark.parametrize(
    "relative",
    [
        ".pytest_cache/v/cache/nodeids",
        "pkg/__pycache__/x.pyc",
        "pkg/x.pyc",
        ".coverage",
        ".coverage.host.123",
        "htmlcov/index.html",
        "nested/tmp/code.py",
        "server.log",
        "logs/server.log",
        "node_modules/a/index.js",
        ".git/config",
        ".venv/lib/example.py",
        "dist/index.js",
        "nested/.ruff_cache/cache",
    ],
)
def test_internal_exclusions_cannot_be_artifacts(tmp_path: Path, relative: str) -> None:
    paths = ProtectedPaths(tmp_path)
    assert not paths.is_protected(relative)
    with pytest.raises(SandboxViolation, match="protected file set"):
        paths.require_protected(relative)


def test_gitignore_cannot_hide_source_or_lock(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("*\n", encoding="utf-8")
    (tmp_path / "hidden.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("lock", encoding="utf-8")
    entries = ProtectedPaths(tmp_path).inventory()
    assert {item.path for item in entries if item.protected} == {
        ".gitignore",
        "hidden.py",
        "uv.lock",
    }


@pytest.mark.parametrize(
    "relative", ["../escape", "a/../../escape", "/etc/passwd", "C:/x", "C:x", "."]
)
def test_invalid_paths_rejected(tmp_path: Path, relative: str) -> None:
    with pytest.raises(SandboxViolation):
        ProtectedPaths(tmp_path).require_protected(relative)


@pytest.mark.parametrize(
    "relative", [".env", "private.pem", "tmp/key.key", "id_rsa", ".ssh/config"]
)
def test_sensitive_assertion_checks_even_excluded_files(tmp_path: Path, relative: str) -> None:
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("sensitive sentinel", encoding="utf-8")
    with pytest.raises(SandboxViolation, match="remove sensitive"):
        ProtectedPaths(tmp_path).assert_no_sensitive_files()


def test_env_example_allowed_and_missing_root_rejected(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("TOKEN=", encoding="utf-8")
    ProtectedPaths(tmp_path).assert_no_sensitive_files()
    with pytest.raises(ToolError, match="not a directory"):
        ProtectedPaths(tmp_path / "missing")


def test_real_directory_link_cannot_hide_or_escape(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    target = tmp_path / "outside"
    root.mkdir()
    target.mkdir()
    (target / "secret.py").write_text("secret", encoding="utf-8")
    link = root / "alias"
    if os.name == "nt":
        # Windows junction 无需符号链接特权，实际触发 reparse point 检查。
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True
        )
    else:
        link.symlink_to(target, target_is_directory=True)
    paths = ProtectedPaths(root)
    with pytest.raises(SandboxViolation, match="links"):
        paths.inventory()
    with pytest.raises(SandboxViolation, match="links"):
        paths.require_protected("alias/secret.py")
