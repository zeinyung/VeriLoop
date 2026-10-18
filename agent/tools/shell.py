"""命令执行。

命令永远不会经过 Shell，而是使用 shlex 拆分后直接执行，从根本上消除
`; rm -rf ~` 这一类问题；可执行程序本身也必须位于白名单中。Agent 确实需要但
尚未列出的程序，应经过明确评估后单独添加，而不是放宽整个规则。
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys

from pydantic import BaseModel, Field

from agent.errors import ToolError
from agent.tools.registry import ToolContext, registry

ALLOWED_EXECUTABLES = {
    "python", "python3", "pytest", "ruff", "mypy", "black",
    "node", "npm", "npx", "pnpm", "yarn",
    "git", "make",
    "ls", "cat", "head", "tail", "wc", "sort", "uniq", "diff", "grep", "find", "echo",
}

# 会修改历史、发布内容或访问网络的子命令。
BLOCKED_GIT = {"push", "remote", "clone", "fetch", "pull", "config", "clean"}

MAX_OUTPUT = 12_000


class RunCommandArgs(BaseModel):
    command: str = Field(description="Command line to run, e.g. 'pytest -q tests/test_x.py'")
    timeout: int | None = Field(default=None, description="Seconds before the command is killed")


@registry.register(RunCommandArgs, mutating=True)
def run_command(ctx: ToolContext, args: RunCommandArgs) -> str:
    """在工作区内运行命令，并返回退出码、标准输出和标准错误。

    不使用 Shell，因此管道、重定向和 `&&` 均不可用；每次调用只运行一条命令。
    仅允许执行固定白名单中的程序。
    """
    argv = _parse(args.command)
    timeout = args.timeout or ctx.settings.shell_timeout
    return _execute(argv, ctx, timeout, label=args.command)


class RunPythonArgs(BaseModel):
    code: str = Field(description="Python source to execute in the workspace directory")
    timeout: int | None = Field(default=None, description="Seconds before execution is killed")


@registry.register(RunPythonArgs, mutating=True)
def run_python(ctx: ToolContext, args: RunPythonArgs) -> str:
    """执行 Python 代码片段，并将工作区加入 sys.path。

    适合检查刚编写的模块能否导入及行为是否正确。代码片段在新进程中运行，
    因此不同调用之间不会保留任何状态。
    """
    timeout = args.timeout or ctx.settings.shell_timeout
    return _execute([sys.executable, "-c", args.code], ctx, timeout, label="python -c")


class RunTestsArgs(BaseModel):
    target: str = Field(default="", description="Optional test path or node id to narrow the run")
    timeout: int | None = Field(default=None, description="Seconds before the run is killed")


@registry.register(RunTestsArgs, mutating=True)
def run_tests(ctx: ToolContext, args: RunTestsArgs) -> str:
    """在工作区中运行 pytest 并返回摘要。

    只有此工具返回测试通过，任务才算完成；如果没有测试，应先编写测试。
    """
    argv = [sys.executable, "-m", "pytest", "-q", "--no-header"]
    if args.target:
        argv.append(args.target)
    timeout = args.timeout or max(ctx.settings.shell_timeout, 120)
    return _execute(argv, ctx, timeout, label="pytest")


# --------------------------------------------------------------------------


def _parse(command: str) -> list[str]:
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise ToolError(f"could not parse command: {exc}") from exc
    if not argv:
        raise ToolError("empty command")

    exe = os.path.basename(argv[0])
    if exe not in ALLOWED_EXECUTABLES:
        raise ToolError(
            f"{exe!r} is not on the allowlist. Permitted: {', '.join(sorted(ALLOWED_EXECUTABLES))}"
        )
    if exe == "git" and len(argv) > 1 and argv[1] in BLOCKED_GIT:
        raise ToolError(f"`git {argv[1]}` is blocked inside the sandbox")
    return argv


def _execute(argv: list[str], ctx: ToolContext, timeout: int, label: str) -> str:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ctx.workspace.root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("VOYAGE_API_KEY", None)

    try:
        proc = subprocess.run(  # noqa: S603 - argv 已通过白名单且不会交给 Shell 解析
            argv,
            cwd=ctx.workspace.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ToolError(f"executable not found: {argv[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"`{label}` exceeded the {timeout}s timeout and was killed") from exc

    return _format(label, proc.returncode, proc.stdout, proc.stderr)


def _format(label: str, code: int, stdout: str, stderr: str) -> str:
    parts = [f"$ {label}", f"exit code: {code}"]
    if stdout.strip():
        parts.append("--- stdout ---\n" + _clip(stdout))
    if stderr.strip():
        parts.append("--- stderr ---\n" + _clip(stderr))
    if not stdout.strip() and not stderr.strip():
        parts.append("(no output)")
    return "\n".join(parts)


def _clip(text: str) -> str:
    text = text.rstrip()
    if len(text) <= MAX_OUTPUT:
        return text
    keep = MAX_OUTPUT // 2
    return f"{text[:keep]}\n... [{len(text) - MAX_OUTPUT} chars elided] ...\n{text[-keep:]}"
