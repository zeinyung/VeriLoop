"""Deterministic, side-effect-free risk classification before tool execution.

The caller supplies the limits and workspace precondition from its validated
Settings/runtime state. This module neither executes tools nor changes files.
"""

from __future__ import annotations

import re
import shlex
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

from agent.errors import ToolError
from agent.tools.shell import ALLOWED_EXECUTABLES, BLOCKED_GIT, git_operation, git_subcommand

Level = Literal["auto", "approve", "deny"]


@dataclass(frozen=True)
class Risk:
    level: Level
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RiskPolicy:
    timeout_threshold_s: int
    disk_quota_bytes: int
    sensitive_files_masked: bool
    denied_command_patterns: tuple[str, ...] = ()
    overrides_user_preference: bool = False


_FILE_TOOLS = {"read_file", "list_dir", "write_file", "edit_file", "append_file"}
_WRITE_TOOLS = {"write_file", "edit_file", "append_file"}
_SHELL_TOOLS = {"run_command", "run_python", "run_tests"}
_AUTO_TOOLS = {
    "find_files", "grep",
    "read_context_source", "request_plan", "complete_step",
    "search_knowledge", "recall", "submit_result", "remember", "propose_goal_checks",
}
_MANIFESTS = {
    "requirements.txt", "pyproject.toml", "poetry.lock", "pdm.lock", "uv.lock",
    "package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock",
}
_GIT_READS = {"status", "log", "show", "diff", "grep", "ls-files", "rev-parse", "branch"}
_NETWORK = re.compile(
    r"\b(?:curl|wget|ssh|scp|nc|netcat|ping|git\s+(?:clone|fetch|pull|push)"
    r"|requests\.|urllib\.|httpx\.|socket\.)", re.I,
)
_SECRET = re.compile(
    r"(?:\.env\b|(?:^|[/\\])\.ssh(?:[/\\]|\b)|\bid_rsa\b"
    r"|\b(?:DEEPSEEK|VOYAGE|ANTHROPIC)_API_KEY\b)", re.I,
)


def _workspace_path(raw: object, workspace: Path) -> tuple[Path | None, str | None]:
    value = str(raw).strip().replace("\\", "/")
    pure = PurePosixPath(value)
    if not value or pure.is_absolute() or PureWindowsPath(value).drive or ".." in pure.parts:
        return None, f"path escapes workspace: {raw}"
    root = workspace.resolve()
    target = (root / value).resolve()
    if not target.is_relative_to(root):
        return None, f"path escapes workspace: {raw}"
    return target, None


def classify(tool: str, args: Mapping[str, object], workspace: Path, policy: RiskPolicy) -> Risk:
    """Return the strongest matching decision, with actionable rule reasons."""
    deny: list[str] = []
    approve: list[str] = []
    if not policy.sensitive_files_masked:
        deny.append("workspace contains unmasked sensitive files")

    if tool in _FILE_TOOLS:
        path, error = _workspace_path(args.get("path", "."), workspace)
        if error:
            deny.append(error)
        elif path is not None:
            name = path.name.casefold()
            parts = {part.casefold() for part in path.parts}
            if tool == "read_file" and (
                name in {".env", "id_rsa"} or ".ssh" in parts
                or name.endswith((".pem", ".key"))
            ):
                deny.append("reading workspace secrets is forbidden")
            if tool in _WRITE_TOOLS:
                relative = path.relative_to(workspace.resolve()).as_posix().casefold()
                if (name == ".env" or name in _MANIFESTS
                        or relative.startswith(".github/workflows/")):
                    approve.append(f"protected configuration change: {relative}")
                content_size = len(str(args.get("content", "")).encode("utf-8"))
                if tool in {"write_file", "append_file"} and content_size > policy.disk_quota_bytes:
                    deny.append("write exceeds disk quota")

    elif tool in _SHELL_TOOLS:
        command = ""
        if tool == "run_command":
            command = str(args.get("command", ""))
        elif tool == "run_python":
            command = str(args.get("code", ""))
        try:
            argv = shlex.split(command) if tool == "run_command" else []
        except ValueError:
            deny.append("command cannot be parsed")
            argv = []
        if tool == "run_command" and not argv:
            deny.append("empty command")
        # Command operands and pytest targets still have to stay in the workspace.
        operands = argv[1:] if tool == "run_command" else [str(args.get("target", ""))]
        for operand in operands:
            if operand and not operand.startswith("-") and (
                operand.startswith(("/", "~/", "..", "\\\\"))
                or PureWindowsPath(operand).drive
            ):
                deny.append(f"command path escapes workspace: {operand}")
        if tool == "run_python" and re.search(
            r"(?:open|Path)\s*\(\s*['\"](?:/|~/|\.\./|[A-Za-z]:[/\\])", command,
        ):
            deny.append("Python code references a path outside the workspace")
        if "--privileged" in command or "/var/run/docker.sock" in command:
            deny.append("privileged container or Docker socket access is forbidden")
        if _NETWORK.search(command) or bool(args.get("network", False)):
            deny.append("network access is unavailable in this sandbox")
        if _SECRET.search(command):
            deny.append("secret access or injection into a subprocess is forbidden")
        for pattern in policy.denied_command_patterns:
            if re.search(pattern, command, re.I):
                deny.append(f"command matches deny pattern: {pattern}")
        if argv and Path(argv[0]).name.casefold() == "git":
            try:
                operation, _, options = git_operation(argv, workspace)
            except ToolError as exc:
                deny.append(str(exc))
            else:
                if operation in BLOCKED_GIT:
                    deny.append("blocked git operation")
                elif operation not in _GIT_READS or (
                    operation == "branch" and options not in ([], ["--show-current"], ["--list"])
                ):
                    approve.append("git write operation")
        timeout = args.get("timeout")
        if timeout is not None and (
            not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0
        ):
            deny.append("invalid timeout")
        elif timeout is not None and timeout > policy.timeout_threshold_s:
            approve.append("timeout exceeds approval threshold")

    elif tool in _AUTO_TOOLS:
        if tool == "remember" and args.get("kind") == "preference" and not str(
            args.get("subject") or ""
        ).strip():
            deny.append("preferences require an explicit subject")
        if tool == "remember" and policy.overrides_user_preference:
            approve.append("overwrites an explicit user preference")
    else:
        deny.append(f"unknown tool: {tool}")

    if deny:
        return Risk("deny", tuple(deny + approve))
    if approve:
        return Risk("approve", tuple(approve))
    return Risk("auto", ("within workspace and policy limits",))


def classify_argv(
    argv: list[str], workspace: Path, policy: RiskPolicy, *,
    sandbox: Literal["docker", "local"] = "local",
) -> Risk:
    """Conservatively classify a confirmed check without converting argv to shell text."""
    if not argv or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in argv):
        return Risk("deny", ("invalid command argv",))
    program = Path(argv[0]).name.casefold()
    if program.endswith(".exe"):
        program = program[:-4]
    if program not in ALLOWED_EXECUTABLES:
        return Risk("deny", ("executable is not on the allowlist",))
    if Path(argv[0]).is_absolute() and Path(argv[0]).resolve() != Path(sys.executable).resolve():
        return Risk("deny", ("absolute executable is outside the approved Python runtime",))
    if not policy.sensitive_files_masked:
        return Risk("deny", ("workspace contains unmasked sensitive files",))
    if program == "git":
        try:
            operation = git_subcommand(argv, workspace)
        except ToolError as exc:
            return Risk("deny", (str(exc),))
        if operation in BLOCKED_GIT:
            return Risk("deny", ("blocked git operation",))
    for arg in argv[1:]:
        if _NETWORK.search(arg) or _SECRET.search(arg):
            return Risk("deny", ("network or secret access is forbidden",))
        if "--privileged" in arg or "/var/run/docker.sock" in arg:
            return Risk("deny", ("privileged execution is forbidden",))
        if any(re.search(pattern, arg, re.I) for pattern in policy.denied_command_patterns):
            return Risk("deny", ("command matches a deny pattern",))
        if arg.startswith(("/", "~/", "..", "\\\\")) or PureWindowsPath(arg).drive:
            return Risk("deny", ("command argument references an outside path",))
    if sandbox == "docker" and program in {"pytest", "python", "python3"} and (
        program == "pytest" or argv[1:3] == ["-m", "pytest"]
    ):
        options = argv[1:] if program == "pytest" else argv[3:]
        if all(
            option in {"-q", "--no-header", "-x"}
            or (not option.startswith("-") and _workspace_path(
                option.split("::", 1)[0], workspace,
            )[1] is None)
            for option in options
        ):
            return Risk("auto", ("targeted pytest command in sandbox",))
    return Risk("approve", ("check command may have side effects",))
