"""Conditions for one batch of ordinary tool calls. No graph or UI dependencies."""

from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
import time
from collections.abc import Callable
from difflib import unified_diff
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from langchain_core.messages.tool import ToolCall

from agent.errors import ToolError
from agent.policy.risk import Level, RiskPolicy, classify
from agent.redaction import MAX_TRACE_VALUE, redact_text
from agent.sandbox.docker import DEFAULT_USER, sandbox_user
from agent.tool_failures import EXECUTION_TOOLS, attempt_digest
from agent.tools.filesystem import prepare_file_change
from agent.tools.registry import ToolContext
from agent.tools.shell import git_operation
from agent.workspace.protected import ProtectedPaths, is_sensitive_path


class ApprovalRecord(TypedDict):
    call_id: str
    digest: str
    level: Level
    reasons: list[str]
    expires_at: float | None
    condition: str
    approved: bool
    preview: NotRequired[dict[str, Any]]


def _file_preview(path: str, before: bytes | None, after: bytes) -> dict[str, Any]:
    """Filter whole versions before diffing so context lines cannot leak a key fragment."""
    preview: dict[str, Any] = {"operation": "create" if before is None else "modify"}
    if is_sensitive_path(path):
        return {**preview, "issue": "sensitive"}
    versions = (before or b"", after)
    if any(len(v) > 65536 or v.count(b"\n") > 2000 for v in versions):
        return {**preview, "issue": "too_large"}
    try:
        texts = [v.decode("utf-8") for v in versions]
    except UnicodeDecodeError:
        return {**preview, "issue": "binary"}
    if any("\x00" in text for text in texts):
        return {**preview, "issue": "binary"}
    clean = [redact_text(text) for text in texts]
    if clean != texts:
        preview["issue"] = "redacted"
    old, new = (s.splitlines(keepends=True) for s in clean)
    lines = unified_diff(old, new, fromfile="before", tofile="after", n=3)
    diff = "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines
    )
    if len(diff) > MAX_TRACE_VALUE:
        return {**preview, "issue": "too_large"}
    preview["diff"] = diff
    return preview


def current_policy(ctx: ToolContext) -> RiskPolicy:
    return RiskPolicy(
        timeout_threshold_s=ctx.settings.shell_timeout,
        disk_quota_bytes=ctx.settings.max_file_bytes,
        sensitive_files_masked=not bool(ctx.workspace.sensitive_files()),
    )


def _git_state(root: Path, argv: list[str]) -> str:
    operation, directory, _ = git_operation(argv, root)
    assert directory is not None
    paths = ProtectedPaths(root)
    repo = directory
    while not (repo / ".git").exists():
        if repo == root:
            if operation == "init":
                return "new:" + str(directory)
            raise ToolError("cannot identify a Git repository inside the workspace")
        repo = repo.parent
    git = paths.resolve(repo.relative_to(root) / ".git")
    if not git.is_dir():
        raise ToolError("cannot bind an external Git directory")
    # Inspect metadata only. Never run the proposed Git command to classify it.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}

    def query(*args: str) -> str:
        result = subprocess.run(
            ["git", "--git-dir", str(git), *args],
            cwd=repo,
            env=env,
            timeout=5,
            capture_output=True,
        )
        if result.returncode not in (0, 1):
            raise ToolError("cannot inspect Git HEAD")
        return result.stdout.decode().strip()

    branch = query("symbolic-ref", "-q", "HEAD")
    head = query("rev-parse", "--verify", "--quiet", "HEAD")
    if not branch and not head:
        raise ToolError("missing Git HEAD")
    index = paths.resolve(git.relative_to(root) / "index")
    staged = None
    if index.exists():
        with index.open("rb") as stream:
            staged = hashlib.file_digest(stream, "sha256").hexdigest()
    return attempt_digest(
        "git",
        {"repo": str(repo), "cwd": str(directory), "branch": branch, "head": head, "index": staged},
    )


def command_condition(ctx: ToolContext, call: ToolCall, workspace_digest: str) -> str:
    settings = ctx.settings
    argv = shlex.split(str(call["args"]["command"])) if call["name"] == "run_command" else []
    git = (
        _git_state(ctx.workspace.root, argv)
        if argv and Path(argv[0]).name.lower() == "git"
        else None
    )
    condition = {
        "workspace": workspace_digest,
        "sandbox": settings.sandbox,
        "image": settings.sandbox_image if settings.sandbox == "docker" else None,
        "timeout": call["args"].get("timeout") or settings.shell_timeout,
        "git": git,
    }
    if settings.sandbox == "docker":
        user = sandbox_user(ctx.workspace.root)
        # Preserve existing approval digests only for the original Docker identity.
        if user != DEFAULT_USER:
            condition["docker_user"] = user
    return attempt_digest("command", condition)


def binding(ctx: ToolContext, call: ToolCall) -> str:
    return attempt_digest(
        call["name"],
        {
            "run": ctx.run_id,
            "root": str(ctx.workspace.root),
            "id": call["id"],
            "args": call["args"],
        },
    )


def capture(
    ctx: ToolContext,
    call: ToolCall,
    policy: RiskPolicy,
    deadline: float | None,
    workspace_digest: Callable[[], str],
) -> ApprovalRecord:
    risk = classify(call["name"], call["args"], ctx.workspace.root, policy)
    record = ApprovalRecord(
        call_id=call["id"] or "",
        digest=binding(ctx, call),
        level=risk.level,
        reasons=list(risk.reasons),
        expires_at=deadline,
        condition="",
        approved=False,
    )
    if risk.level == "approve":
        try:
            if call["name"] in EXECUTION_TOOLS:
                record["condition"] = command_condition(ctx, call, workspace_digest())
                record["preview"] = {
                    "sandbox": ctx.settings.sandbox,
                    "timeout": call["args"].get("timeout") or ctx.settings.shell_timeout,
                }
            else:
                before, after, effect = prepare_file_change(ctx, call["name"], call["args"])
                record["preview"] = _file_preview(effect["path"], before, after)
                record["condition"] = attempt_digest("file", effect)
        except (ToolError, OSError, ValueError, subprocess.TimeoutExpired):
            record["level"] = "deny"
            record["reasons"] = ["cannot establish approval preconditions"]
    return record


def check_authorization(
    ctx: ToolContext,
    call: ToolCall,
    record: ApprovalRecord | None,
    *,
    effect: dict[str, Any] | None = None,
    workspace_digest: Callable[[], str] | None = None,
) -> None:
    """Check actual execution, including a policy tightened since the interruption."""
    risk = classify(call["name"], call["args"], ctx.workspace.root, current_policy(ctx))
    if risk.level == "deny" or (record and record["level"] == "deny"):
        raise ToolError(
            "policy denies this operation",
            error_type="policy_denied",
            recoverability="stop",
            execution_attempted=False,
        )
    if record and (record["call_id"] != call["id"] or record["digest"] != binding(ctx, call)):
        raise stale("tool or arguments changed")
    if record is None or record["level"] != "approve":
        if risk.level == "approve":
            raise stale("missing approval")
        return
    if not record["approved"]:
        raise stale("approval not granted")
    if record["expires_at"] is None or time.time() >= record["expires_at"]:
        raise stale("approval expired")
    if call["name"] in EXECUTION_TOOLS:
        if workspace_digest is None:
            raise stale("missing command context")
        try:
            current = command_condition(ctx, call, workspace_digest())
        except (ToolError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise stale("cannot verify command context") from exc
        if current != record["condition"]:
            raise stale("command context changed")
    elif effect is None or record["condition"] != attempt_digest("file", effect):
        raise stale("target changed; read the file again before proposing a new write")
    # A full scan and Git inspection can outlast a nearly expired grant.
    if time.time() >= record["expires_at"]:
        raise stale("approval expired")


def stale(reason: str) -> ToolError:
    return ToolError(
        reason,
        error_type="approval_stale",
        recoverability="change_approach",
        execution_attempted=False,
        counts_toward_streak=False,
    )
