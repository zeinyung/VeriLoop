"""Digest-only identities and conservative failure classification for tools."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

from agent.types import Recoverability, ToolFailure

EXECUTION_TOOLS = frozenset({"run_command", "run_python", "run_tests"})

_VOLATILE = re.compile(
    r"(?:0x[0-9a-f]+|\b\d+(?:\.\d+)?(?:ms|s)?\b|[A-Za-z]:\\[^\s]+|/[^\s]+)",
    re.IGNORECASE,
)

_TOOL_FAMILIES = {
    "list_dir": "workspace_read",
    "read_file": "workspace_read",
    "find_files": "workspace_read",
    "grep": "workspace_read",
    "write_file": "file_write",
    "edit_file": "file_write",
    "append_file": "file_write",
    "run_tests": "test_execution",
    "run_python": "command_execution",
    "run_command": "command_execution",
    "search_knowledge": "knowledge_read",
    "recall": "knowledge_read",
    "remember": "memory_write",
    "submit_result": "submission",
}


def _digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def attempt_digest(tool: str, arguments: Mapping[str, Any]) -> str:
    """Identify an exact invocation without retaining its possibly sensitive arguments."""
    return _digest({"tool": tool, "arguments": arguments})


def failure_digest(error_type: str, stable_fields: object | None = None) -> str:
    """Identify a stable root cause without retaining full error text."""
    return _digest({"error_type": error_type, "root": stable_fields})


def normalized_error_root(message: str) -> str:
    """Best-effort legacy fallback; it may trigger review but never hard termination."""
    return " ".join(_VOLATILE.sub("<volatile>", message.lower()).split())[:500]


def make_failure(
    error_type: str,
    recoverability: Recoverability,
    source: str,
    *,
    stable_fields: object | None = None,
    execution_attempted: bool,
    counts_toward_streak: bool = True,
) -> ToolFailure:
    return ToolFailure(
        error_type=error_type,
        failure_digest=failure_digest(error_type, stable_fields),
        recoverability=recoverability,
        source=source,
        execution_attempted=execution_attempted,
        counts_toward_streak=counts_toward_streak,
    )


def legacy_failure(message: str, *, tool: str) -> ToolFailure:
    return make_failure(
        "tool_error",
        "change_approach",
        "legacy",
        stable_fields={"tool": tool, "message": normalized_error_root(message)},
        execution_attempted=True,
    )


def tool_family(tool: str) -> str:
    return _TOOL_FAMILIES.get(tool, tool)


def strategy_scope(plan_revision: int, step_id: str | None, recovery_epoch: int) -> str:
    return f"p{plan_revision}:s{step_id or 'none'}:e{recovery_epoch}"


def scoped_family_key(scope: str, family: str) -> str:
    return f"{scope}:{family}"


def guard_key(scope: str, context_token: str, digest: str) -> str:
    return _digest({"scope": scope, "context": context_token, "attempt": digest})
