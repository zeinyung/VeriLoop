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
import time
from dataclasses import replace
from pathlib import Path, PureWindowsPath

from pydantic import BaseModel, Field

from agent.errors import ToolError
from agent.sandbox.base import ExecutionRequest, SandboxBackend
from agent.sandbox.docker import DockerBackend
from agent.sandbox.local import LocalBackend
from agent.tool_failures import normalized_error_root
from agent.tools.registry import ToolContext, registry
from agent.types import ExecutionResult

ALLOWED_EXECUTABLES = {
    "python", "python3", "pytest", "ruff", "mypy", "black",
    "node", "npm", "npx", "pnpm", "yarn",
    "git", "make",
    "ls", "cat", "head", "tail", "wc", "sort", "uniq", "diff", "grep", "find", "echo",
}

# 会修改历史、发布内容或访问网络的子命令。
BLOCKED_GIT = {"push", "remote", "clone", "fetch", "pull", "config", "clean"}

MAX_OUTPUT = 12_000


def git_operation(
    argv: list[str], workspace: Path | None = None
) -> tuple[str, Path | None, list[str]]:
    """Accept only the known safe global -C form before inspecting the operation."""
    index = 1
    root = workspace.resolve() if workspace is not None else None
    directory = root
    while index < len(argv) and argv[index] == "-C":
        if index + 1 >= len(argv):
            raise ToolError("incomplete git -C option")
        operand = argv[index + 1]
        path = Path(operand)
        if (
            not operand or operand.startswith("-") or path.is_absolute()
            or PureWindowsPath(operand).drive or ".." in path.parts
        ):
            raise ToolError("git -C directory must stay within the workspace")
        if directory is not None:
            directory = (directory / path).resolve()
            if root is not None and not directory.is_relative_to(root):
                raise ToolError("git -C directory must stay within the workspace")
        index += 2
    if index >= len(argv) or argv[index].startswith("-"):
        raise ToolError("unknown or incomplete git global option")
    return argv[index].casefold(), directory, argv[index + 1 :]


def git_subcommand(argv: list[str], workspace: Path | None = None) -> str:
    return git_operation(argv, workspace)[0]


class RunCommandArgs(BaseModel):
    command: str = Field(description="Command line to run, e.g. 'pytest -q tests/test_x.py'")
    timeout: int | None = Field(default=None, description="Seconds before the command is killed")


@registry.register(RunCommandArgs, mutating=True)
def run_command(ctx: ToolContext, args: RunCommandArgs) -> str:
    """在工作区内运行命令，并返回退出码、标准输出和标准错误。

    不使用 Shell，因此管道、重定向和 `&&` 均不可用；每次调用只运行一条命令。
    仅允许执行固定白名单中的程序。
    """
    argv = _parse(args.command, workspace=ctx.workspace.root)
    timeout = args.timeout or ctx.settings.shell_timeout
    return _execute(argv, ctx, timeout, label=args.command)


def _python_executable(ctx: ToolContext) -> str:
    # 宿主虚拟环境的绝对路径在容器内不可用。
    return "python" if ctx.settings.sandbox == "docker" else sys.executable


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
    return _execute([_python_executable(ctx), "-c", args.code], ctx, timeout, label="python -c")


class RunTestsArgs(BaseModel):
    target: str = Field(default="", description="Optional test path or node id to narrow the run")
    timeout: int | None = Field(default=None, description="Seconds before the run is killed")


@registry.register(RunTestsArgs, mutating=True)
def run_tests(ctx: ToolContext, args: RunTestsArgs) -> str:
    """在工作区中运行 pytest 并返回摘要。

    此调用用于探索验证；完成门只接受可信或已确认检查的独立执行证据。
    """
    argv = [_python_executable(ctx), "-m", "pytest", "-q", "--no-header"]
    if args.target:
        argv.append(args.target)
    timeout = args.timeout or max(ctx.settings.shell_timeout, 120)
    return _execute(argv, ctx, timeout, label="pytest")


# --------------------------------------------------------------------------


def _parse(command: str, *, workspace: Path | None = None) -> list[str]:
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise ToolError(
            f"could not parse command: {exc}",
            error_type="invalid_arguments",
            recoverability="change_arguments",
            execution_attempted=False,
            stable_fields={"condition": "parse"},
        ) from exc
    if not argv:
        raise ToolError(
            "empty command",
            error_type="invalid_arguments",
            recoverability="change_arguments",
            execution_attempted=False,
            stable_fields={"condition": "empty_command"},
        )

    exe = os.path.basename(argv[0])
    if exe not in ALLOWED_EXECUTABLES:
        raise ToolError(
            f"{exe!r} is not on the allowlist. Permitted: {', '.join(sorted(ALLOWED_EXECUTABLES))}",
            error_type="policy_denied",
            recoverability="stop",
            execution_attempted=False,
            stable_fields={"condition": "executable_not_allowed", "executable": exe},
        )
    if exe == "git":
        operation = git_subcommand(argv, workspace)
        if operation in BLOCKED_GIT:
            raise ToolError(
                f"`git {operation}` is blocked inside the sandbox",
                error_type="policy_denied",
                recoverability="stop",
                execution_attempted=False,
                stable_fields={"condition": "git_operation_blocked", "operation": operation},
            )
    return argv


def _execute(argv: list[str], ctx: ToolContext, timeout: int, label: str) -> str:
    # A live Docker backend checks/rebuilds its container before recording the command intent.
    if ctx.before_command and not isinstance(ctx.scratch.get("sandbox_backend"), DockerBackend):
        ctx.before_command()
        ctx = replace(ctx, before_command=None)
    result = _execute_result(argv, ctx, timeout)
    if getattr(result, "backend", None) == "docker" and (
        result.exit_code is None or result.timed_out
    ):
        raise ToolError(
            "Docker command outcome unknown; reconcile manually",
            error_type="unknown_side_effect",
            recoverability="stop",
        )
    if result.timed_out:
        raise ToolError(
            f"`{label}` exceeded the {timeout}s timeout and was killed",
            error_type="timeout",
            recoverability="retry_same",
            stable_fields={"tool": label},
        )
    if result.exit_code is None:
        raise ToolError(
            result.blocked_reason or f"`{label}` could not be executed",
            error_type="environment_unavailable",
            recoverability="stop",
            stable_fields={"tool": label, "blocked_reason": result.blocked_reason},
        )
    output = _format(label, result.exit_code, result.stdout, result.stderr)
    if result.exit_code != 0:
        raise ToolError(
            output,
            error_type="command_failed",
            recoverability="change_approach",
            stable_fields={
                "tool": label,
                "exit_code": result.exit_code,
                "output": normalized_error_root(output),
            },
        )
    return output


def _backend(ctx: ToolContext) -> SandboxBackend:
    """按 ACA_SANDBOX 选择执行后端；Docker 不可用即失败，不静默回退 local。"""
    backend = ctx.scratch.get("sandbox_backend")
    if backend is not None:
        return backend
    if ctx.settings.sandbox == "docker":
        backend = DockerBackend(image=ctx.settings.sandbox_image)
    else:
        backend = LocalBackend()
    backend.start(ctx.workspace.root)
    ctx.scratch["sandbox_backend"] = backend
    return backend


def _execute_result(
    argv: list[str],
    ctx: ToolContext,
    timeout: float,
    *,
    allow_rebuild: bool = True,
) -> ExecutionResult:
    """执行 harness 持有的 argv；后端由 ACA_SANDBOX 决定（local/docker）。

    结构化结果保留真实退出码、超时与后端标签；探索工具经 `_execute` 复用同一入口。
    """
    request = ExecutionRequest(
        argv=list(argv),
        cwd=str(ctx.workspace.root),
        timeout_s=max(1, int(timeout)),
    )
    backend = _backend(ctx)
    if isinstance(backend, DockerBackend):
        result = backend.execute(
            request,
            before_dispatch=ctx.before_command,
            allow_rebuild=allow_rebuild,
        )
    else:
        result = backend.execute(request)
    if ctx.events is not None:
        from agent.observability.events import EventType

        ctx.events.emit(
            EventType.SANDBOX_EXEC, backend=result.backend,
            exit_code=result.exit_code, timed_out=result.timed_out,
            oom=result.oom, duration_ms=result.duration_ms,
            blocked_reason=result.blocked_reason,
        )
    return result


def run_local_process(argv: list[str], cwd: Path, timeout: float) -> ExecutionResult:
    """宿主机执行核心：LocalBackend 延迟导入并复用，避免复制 subprocess 逻辑。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(cwd)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("DEEPSEEK_API_KEY", None)
    env.pop("VOYAGE_API_KEY", None)
    started = time.perf_counter()
    timed_out = False
    try:
        with subprocess.Popen(  # noqa: S603 - argv 由 harness/工具构造，不交给 Shell
            argv,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as proc:
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                stdout, stderr = proc.communicate()
    except OSError as exc:
        return ExecutionResult(
            exit_code=None,
            stdout="",
            stderr=str(exc),
            blocked_reason=str(exc),
            duration_ms=int((time.perf_counter() - started) * 1000),
            backend="local",
        )
    return ExecutionResult(
        exit_code=proc.returncode,
        stdout=stdout or "",
        stderr=stderr or "",
        timed_out=timed_out,
        duration_ms=int((time.perf_counter() - started) * 1000),
        backend="local",
    )


def _format(label: str, code: int, stdout: str, stderr: str) -> str:
    parts = [f"$ {label}", f"exit code: {code}"]
    if stdout.strip():
        parts.append("--- stdout ---\n" + stdout.rstrip())
    if stderr.strip():
        parts.append("--- stderr ---\n" + stderr.rstrip())
    if not stdout.strip() and not stderr.strip():
        parts.append("(no output)")
    return "\n".join(parts)


def _clip(text: str) -> str:
    text = text.rstrip()
    if len(text) <= MAX_OUTPUT:
        return text
    keep = MAX_OUTPUT // 2
    return f"{text[:keep]}\n... [{len(text) - MAX_OUTPUT} chars elided] ...\n{text[-keep:]}"
