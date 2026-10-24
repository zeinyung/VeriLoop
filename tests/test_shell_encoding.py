"""P1-2c 回归：子进程输出非 ASCII 时父进程必须按 UTF-8 解码且不能崩溃。"""

import sys
from pathlib import Path

from agent.tools.shell import run_local_process


def test_non_ascii_stdout_is_decoded(tmp_path: Path) -> None:
    result = run_local_process(
        [sys.executable, "-c", "print('中文输出 ok')"], tmp_path, 30,
    )
    assert result.exit_code == 0
    assert "中文输出 ok" in result.stdout


def test_non_ascii_stderr_is_decoded(tmp_path: Path) -> None:
    code = "import sys; print('错误：中文', file=sys.stderr); sys.exit(1)"
    result = run_local_process([sys.executable, "-c", code], tmp_path, 30)
    assert result.exit_code == 1
    assert "错误：中文" in result.stderr


def test_mismatched_child_encoding_does_not_raise(tmp_path: Path) -> None:
    """子进程写 GBK 字节，父进程用 UTF-8 + errors=replace 解码，只能降级不能崩。"""
    code = "import sys; sys.stdout.buffer.write('中文'.encode('gbk'))"
    result = run_local_process([sys.executable, "-c", code], tmp_path, 30)
    assert result.exit_code == 0
    assert result.stdout != ""
