"""默认安装不再包含 mem0ai：核心路径不导入它，缺失时给出明确安装提示。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from agent.config import Settings
from agent.errors import StoreError


def test_core_memory_modules_do_not_import_mem0(tmp_path: Path) -> None:
    """导入记忆主干不应把 mem0 拉进来：它是可选依赖。"""
    import agent.memory.openviking_backend  # noqa: F401
    import agent.memory.store  # noqa: F401

    assert "mem0" not in sys.modules


def test_mem0_backend_reports_the_optional_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.memory.mem0_backend import Mem0Backend

    # 让 `from mem0 import Memory` 失败，模拟未安装可选依赖。
    monkeypatch.setitem(sys.modules, "mem0", None)
    settings = Settings(
        DEEPSEEK_API_KEY="",
        workspace_root=tmp_path / "ws",
        trace_dir=tmp_path / "traces",
        memory_backend="mem0",
        mem0_database_url="postgresql://nobody@127.0.0.1:1/none",
    )

    with pytest.raises(StoreError) as caught:  # noqa: PT012 - 构造期就要失败
        Mem0Backend._build(settings, embedder=None)  # type: ignore[arg-type]

    assert "legacy-mem0" in str(caught.value)


def test_openviking_is_the_default_backend() -> None:
    settings = Settings(DEEPSEEK_API_KEY="")
    assert settings.memory_backend == "openviking"


def test_capture_mode_defaults_to_explicit() -> None:
    """原生 extraction 的运行关门未通过前，自动候选捕获默认关闭（安全默认值）。"""
    settings = Settings(DEEPSEEK_API_KEY="")

    assert settings.memory_backend == "openviking"
    assert settings.memory_capture_mode == "explicit"