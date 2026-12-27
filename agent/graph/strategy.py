"""Strategy decisions only. The graph owns execution and checkpoint changes."""

from __future__ import annotations

import re
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal, get_args

from agent.graph.verification_types import RecoveryDecision

if TYPE_CHECKING:
    from agent.graph.state import AgentState
    from agent.types import Plan

ActiveStrategy = Literal["legacy", "react", "plan_execute"]
Strategy = Literal[ActiveStrategy, "auto"]
STRATEGIES = get_args(Strategy)
VERSION = 1
UPGRADE_RULES = ("R1", "R3", "R4", "R6")
CONTROL_TOOLS = {"request_plan", "complete_step"}
VARIANTS = {
    "auto": ("auto_v1", "auto_v2", "auto_actor", "auto_recovery", "auto_direct"),
    "legacy": ("legacy_v1", "legacy_v2", "legacy_objective", "legacy_review"),
    "react": ("react",),
    "plan_execute": ("plan_execute",),
}


def strategy_contract(requested: Strategy, variant: str | None) -> dict[str, Any]:
    # Keep the default Legacy policy unchanged until the comparison has been reviewed.
    variant = variant or ("auto_v2" if requested == "auto" else VARIANTS[requested][0])
    if variant not in VARIANTS[requested]:
        raise ValueError("experiment variant does not match strategy")
    return {
        "strategy_version": 2 if requested == "auto" and variant != "auto_v1" else VERSION,
        "step_policy_version": 2 if requested == "legacy" and variant != "legacy_v1" else 1,
        "variant": variant,
    }


def auto_v2(state: AgentState) -> bool:
    return state.get("trusted_run", {}).get("strategy_version") == 2


def step_policy(state: AgentState) -> bool:
    return state.get("trusted_run", {}).get("step_policy_version") == 2


def eligible(state: AgentState, limit: int, *, before_act: bool = False) -> bool:
    gate = state.get("completion")
    return (
        state.get("trusted_run", {}).get("requested_strategy") == "auto"
        and state.get("active_strategy") == "react"
        and state.get("strategy_switch_count") == 0
        and state.get("plan") is None
        and limit - state.get("iterations", 0) >= 2 + int(before_act)
        and not state.get("program_stop_reason")
        and not state.get("finished")
        and state.get("submission") is None
        and not state.get("submission_accepted")
        and not state.get("submission_revalidation_pending")
        and state.get("proposed_checks", []) == state.get("confirmed_checks", [])
        and not (gate and (gate.invalid_checks or gate.unexecuted_submission_checks))
    )


def control_name(state: AgentState, limit: int, *, before_act: bool) -> str | None:
    if state.get("submission") is not None or state.get("pending_upgrade"):
        return None
    if step_policy(state) and (plan := cursor_plan(state)) and plan.current:
        return "complete_step"
    if (
        auto_v2(state)
        and state["trusted_run"]["variant"] != "auto_recovery"
        and eligible(state, limit, before_act=before_act)
    ):
        return "request_plan"
    return None


def select_strategy(task: str, requested: Strategy) -> tuple[ActiveStrategy, str]:
    if requested not in STRATEGIES:
        raise ValueError("invalid strategy")
    if requested != "auto":
        return requested, "manual"

    lines = []
    fence = ""
    example = False
    for raw in task.splitlines():
        line = raw.strip()
        if line.startswith(("```", "~~~")):
            if not fence:
                fence = line[:3]
            elif line.startswith(fence):
                fence = ""
            continue
        if fence:
            continue
        if not line:
            example = False
        if re.match(r"^(?:示例|例如|例子|examples?|e\.g\.)\s*[:：]?", line, re.I):
            example = True
        if not example and not line.startswith(">"):
            lines.append(re.sub(r"`[^`]*`", "", line))
    text = "\n".join(lines)
    if re.search(
        r"(?:先(?:完成)?[^。！？]{1,200}?(?:再|然后)|\bfirst\b[^!?]{1,200}?\bthen\b)\s*\S",
        text,
        re.I,
    ):
        return "plan_execute", "explicit_dependency"
    numbers = re.findall(r"^(?:阶段\s*|step\s+)?(\d{1,3})[.)、：:]\s*[^\s\d]", text, re.M | re.I)
    if any(int(b) == int(a) + 1 for a, b in pairwise(numbers)):
        return "plan_execute", "ordered_subtasks"
    return "react", "default_react"


def upgrade_reason(state: AgentState, max_iterations: int) -> str | None:
    """Only called after a non-terminal, normalized recovery decision."""
    trigger = state.get("recovery_trigger")
    if (
        not eligible(state, max_iterations)
        or trigger is None
        or trigger.rule not in UPGRADE_RULES
        or state.get("recovery_decision") is not RecoveryDecision.ADJUST
    ):
        return None
    return trigger.rule


def cursor_plan(state: AgentState) -> Plan | None:
    return state.get("plan") if state.get("active_strategy", "legacy") == "legacy" else None


def validate_strategy(snapshot: dict[str, Any], values: dict[str, Any]) -> None:
    observer = snapshot.get("observer_version", 1)
    if type(observer) is not int or observer not in (1, 2):
        raise ValueError("unsupported observer version")
    if observer == 2 and (
        snapshot.get("requested_strategy", "legacy") != "legacy"
        or snapshot.get("variant") != "legacy_v1"
        or snapshot.get("fixed_evaluation")
    ):
        raise ValueError("inconsistent observer policy")
    if snapshot.get("acceptance_version", 0) not in (0, 1) or snapshot.get(
        "progress_version", 1
    ) not in (1, 2, 3):
        raise ValueError("unsupported acceptance or progress version")
    if values.get("step_request") is not None and snapshot.get("step_policy_version") != 2:
        raise ValueError("step request outside Legacy v2")
    if values.get("upgrade_request") is not None and snapshot.get("strategy_version") != 2:
        raise ValueError("planning request outside Auto v2")
    if snapshot["version"] < 3:
        if values.get("active_strategy", "legacy") != "legacy" or values.get(
            "strategy_switch_count"
        ):
            raise ValueError("invalid legacy strategy state")
        return
    requested = snapshot.get("requested_strategy")
    count = values.get("strategy_switch_count")
    active = values.get("active_strategy")
    reason = values.get("strategy_reason")
    pending = values.get("pending_upgrade")
    if requested is not None and requested in STRATEGIES and "variant" in snapshot:
        contract = strategy_contract(requested, snapshot["variant"])
        if any(snapshot.get(key) != value for key, value in contract.items()):
            raise ValueError("inconsistent strategy version")
    elif snapshot.get("strategy_version") != VERSION or snapshot.get("step_policy_version", 1) != 1:
        raise ValueError("unknown policy version")
    if (
        type(snapshot.get("strategy_version")) is not int
        or type(snapshot.get("step_policy_version", 1)) is not int
        or requested not in STRATEGIES
        or type(count) is not int
        or (active == "react" and values.get("plan") is not None)
        or (active != "react" and (values.get("iterations") or count) and not values.get("plan"))
    ):
        raise ValueError("invalid strategy checkpoint")
    if snapshot["strategy_version"] == 2:
        request = values.get("upgrade_request")
        last = values.get("last_upgrade_decision") or {}
        if request is not None and (
            not isinstance(request, dict)
            or not request.get("id")
            or request.get("source") not in ("actor", *UPGRADE_RULES)
            or not isinstance(request.get("evidence_ids"), list)
        ):
            raise ValueError("invalid planning request")
        if active == "react" and count == 0 and reason == "default_react":
            if pending is None and last.get("decision") != "approved":
                return
            if (
                request
                and pending == request["id"] == last.get("id")
                and last.get("decision") == "approved"
                and last.get("source") == request["source"]
                and last.get("facts")
            ):
                return
        if (
            active == "plan_execute"
            and count == 1
            and values.get("plan")
            and not request
            and pending is None
            and reason in ("actor", *UPGRADE_RULES)
            and last.get("decision") == "approved"
            and last.get("source") == reason
            and last.get("id")
        ):
            return
        raise ValueError("inconsistent auto v2 checkpoint")
    if requested != "auto":
        if active != requested or count or reason != "manual" or pending is not None:
            raise ValueError("inconsistent fixed strategy")
        return
    if (
        active == "react"
        and count == 0
        and reason == "default_react"
        and (
            pending is None
            or (
                pending in UPGRADE_RULES
                and getattr(values.get("recovery_trigger"), "rule", None) == pending
                and values.get("recovery_decision") is RecoveryDecision.ADJUST
            )
        )
    ):
        return
    if active == "plan_execute" and pending is None:
        if count == 0 and reason in ("explicit_dependency", "ordered_subtasks"):
            return
        if count == 1 and reason in UPGRADE_RULES:
            return
    raise ValueError("inconsistent auto strategy")
