"""Read-only eligibility for explicit task recovery. Ownership stays in Agent.run."""

from __future__ import annotations

from math import isfinite
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent.checks import TaskContract
from agent.config import Settings
from agent.context.compaction import validate_context_state
from agent.errors import ConfigError
from agent.graph.nodes.common import over_budget
from agent.graph.replan_policy import ReplanTrigger, validate_scope_version
from agent.graph.state import AgentState
from agent.graph.strategy import validate_strategy
from agent.graph.verification_types import CheckSpec, RecoveryDecision
from agent.runtime_state import Snapshot, terminal, trusted_snapshot
from agent.types import Usage


class ResumeConflict(ValueError):
    """The observed checkpoint cannot be taken over."""


class RunLimits(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    max_iterations: int = Field(gt=0)
    usd_budget: float = Field(ge=0)


def sandbox_blocker(trusted: dict[str, Any], settings: Settings) -> str | None:
    from agent.sandbox.docker import valid_image_id

    if trusted.get("sandbox", settings.sandbox) != settings.sandbox:
        return "sandbox_changed"
    if settings.sandbox == "docker" and not valid_image_id(trusted.get("sandbox_image_id")):
        return "docker_image_id_missing"
    return None


def effective_settings(settings: Settings, trusted: dict[str, Any]) -> Settings:
    if "limits" not in trusted:  # Existing snapshots used the current configuration.
        return settings
    limits = RunLimits.model_validate(trusted["limits"])
    # Zero means uncapped. Never mutate settings shared by other runs.
    costs = (limits.usd_budget, settings.usd_budget)
    return settings.model_copy(
        update={
            "max_iterations": min(limits.max_iterations, settings.max_iterations),
            "usd_budget": min((cost for cost in costs if cost > 0), default=0.0),
        }
    )


def supported_snapshot(snap: Snapshot, rid: str, workspace: str) -> bool:
    if snap.invalid:
        return False
    values = snap.values
    try:
        trusted = trusted_snapshot(values, rid, workspace)
        if "limits" in trusted:
            RunLimits.model_validate(trusted["limits"])
            if not isinstance(trusted.get("project"), str) or not trusted["project"]:
                return False
        for key in ("memory_enabled", "retrieval_enabled"):
            if key in trusted and not isinstance(trusted[key], bool):
                return False
        tools = trusted.get("enabled_tools", [])
        if not isinstance(tools, list) or not all(isinstance(name, str) for name in tools):
            return False
        if trusted["version"] > 1:
            TaskContract.model_validate(trusted.get("contract"))
        for check in trusted["checks"]:
            CheckSpec.model_validate(check)
        if values.get("pending_upgrade") is not None:
            # validate_strategy expects typed trigger/decision for an in-flight upgrade.
            values = {
                **values,
                "recovery_trigger": ReplanTrigger(**values["recovery_trigger"]),
                "recovery_decision": RecoveryDecision(values["recovery_decision"]),
            }
        validate_strategy(trusted, values)
        validate_scope_version(values.get("recovery_scope_version", 1))
        validate_context_state(values.get("context_state", {}))
        for key in ("task", "summary", "active_strategy"):
            if isinstance(values.get(key), str):
                values[key].encode("utf-8")
        return isinstance(values.get("task"), str) and bool(values["task"])
    except (ValueError, TypeError, KeyError, AttributeError, ConfigError):
        return False


def recovery_blocker(snap: Snapshot, settings: Settings, now: float) -> str | None:
    """Given a supported, authorized snapshot, decide whether to attempt a continuation."""
    values = snap.values
    if snap.approval:
        return (
            "manual_review"
            if snap.approval.get("kind") == "unknown_side_effect"
            else "awaiting_approval"
        )
    if terminal(values, snap.has_writes):
        return "terminal"
    trusted = values["trusted_run"]
    if trusted.get("fixed_evaluation"):
        return "evaluation_run"
    if reason := sandbox_blocker(trusted, settings):
        return reason
    # A nonterminal status alone is insufficient. The compiled graph verifies the
    # actual pending task under lock, including writes since the last checkpoint.
    routes = [k.removeprefix("branch:to:") for k in values if k.startswith("branch:to:")]
    if len(routes) != 1 or not routes[0]:
        return "no_continuation"
    limits = effective_settings(settings, trusted)
    iterations = values.get("iterations", 0)
    deadline = values.get("deadline_at")
    if type(iterations) is not int or iterations < 0:
        return "invalid_budget"
    if deadline is not None:
        if type(deadline) not in (int, float) or not isfinite(deadline):
            return "invalid_deadline"
        if now >= deadline:
            return "deadline_exceeded"
    try:
        usage = Usage.model_validate(values.get("usage", {}))
    except ValueError:
        return "invalid_budget"
    if not isfinite(usage.usd) or usage.usd < 0:
        return "invalid_budget"
    # The final Act may still need to finish its tools and verification.
    return over_budget(
        AgentState(iterations=iterations, usage=usage),
        limits,
        check_iterations=routes[0] in ("act", "context_prepare"),
    )
