"""Build the same Act input for budget checks, compaction and execution."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from langchain_core.messages import BaseMessage, HumanMessage

from agent import prompts
from agent.context.assembly import grounding_segments
from agent.context.compaction import history_view
from agent.types import Plan
from agent.utils import build_failure_brief

if TYPE_CHECKING:
    from agent.config import Settings
    from agent.graph.state import AgentState


SUBMISSION_HINT = (
    "Exploratory pytest passed on this snapshot. If the task is complete and no failure "
    "remains, call submit_result now to request independent checks. Do not repeat testing "
    "just to satisfy missing harness checks."
)


def current_self_test(state: AgentState) -> bool:
    test = state.get("self_test")
    return bool(
        test
        and test["passed"]
        and test["version"] == state.get("workspace_version")
        and test["digest"] == state.get("workspace_digest")
    )


def can_suggest_submission(state: AgentState) -> bool:
    """Advisory only. Never changes the gate, permissions or the submission."""
    gate = state.get("completion")
    return (
        current_self_test(state)
        and not state.get("open_failures")
        and state.get("rejected_submission_version") != state.get("workspace_version")
        and not state.get("submission")
        and not state.get("submission_revalidation_pending")
        and not state.get("finished")
        and not state.get("recovery_window")
        and state.get("proposed_checks", []) == state.get("confirmed_checks", [])
        and not (gate and (gate.invalid_checks or gate.unexecuted_submission_checks))
        and all(r.ok for r in state.get("recovery_results", []))
    )


def runtime_brief(state: AgentState, settings: Settings) -> str:
    trusted = state["trusted_run"]
    gate = state.get("completion")
    return json.dumps(
        {
            "contract": trusted["contract"],
            "checks": trusted["checks"],
            "confirmed": [c.model_dump(mode="json") for c in state.get("confirmed_checks", [])],
            "gate": gate.model_dump(mode="json") if gate else None,
            "recovery": None if can_suggest_submission(state) else state.get("recovery_reason"),
            "remaining_actions": max(0, settings.max_iterations - state["iterations"]),
            "remaining_usd": max(0, settings.usd_budget - state["usage"].usd)
            if settings.usd_budget
            else None,
            "deadline_at": state.get("deadline_at"),
        },
        ensure_ascii=False,
    )


def build_act_segments(
    state: AgentState,
    plan: Plan | None,
    settings: Settings | None = None,
    *,
    enabled_tools: list[str] | None = None,
) -> dict[str, list[BaseMessage]]:
    failure = build_failure_brief(state)
    context_state = state.get("context_state", {})
    history: list[BaseMessage] = history_view(list(state["messages"]), context_state)
    anchors = [
        m
        for m in state["messages"]
        if isinstance(m, HumanMessage) and m.additional_kwargs.get("context_source") == "user"
    ]
    history = [m for m in history if m not in anchors]
    segments: dict[str, list[BaseMessage]] = {
        "task": [HumanMessage(content=f"TASK\n{state['task']}"), *anchors],
        "plan": [
            HumanMessage(
                content=f"PLAN\n{prompts.render_plan(plan)}\n\n"
                "Continue from the first unfinished step. One tool call per turn."
            )
        ]
        if state.get("active_strategy", "legacy") == "legacy" and plan and plan.current
        else [],
        "failure": [],
        "retrieval": [],
        "memory": [],
        "history": history,
    }
    if state.get("active_strategy", "legacy") != "legacy":
        if settings is None:
            raise ValueError("strategy context requires execution settings")
        segments["task"].append(HumanMessage(content="RUNTIME\n" + runtime_brief(state, settings)))
        segments["plan"] = [HumanMessage(content=prompts.guide(plan))] if plan else []
    # Import here so standalone context utilities do not initialize the graph on import.
    from agent.graph.control_evidence import control_evidence
    from agent.graph.strategy import control_name

    control = control_name(state, settings.max_iterations, before_act=True) if settings else None
    if enabled_tools is not None and control not in enabled_tools:
        control = None
    if control:
        segments["history"] = control_evidence(state).label_history(history)
    if control == "complete_step" and plan and plan.current:
        segments["task"].append(
            HumanMessage(
                content="Current step ID: "
                + plan.current.id
                + ". When satisfied call complete_step with supporting evidence IDs. "
                "If ready to deliver, call submit_result directly."
            )
        )
    if state.get("review_feedback"):
        segments["task"].append(
            HumanMessage(content="Last control review: " + state["review_feedback"])
        )
    if criteria := state.get("acceptance_criteria"):
        segments["task"].append(
            HumanMessage(content="Requirements: " + json.dumps(criteria, ensure_ascii=False))
        )
    trusted = state.get("trusted_run", {})
    if trusted.get("fixed_evaluation"):
        protected = sorted(
            {path for check in trusted["checks"] for path in check.get("protected_inputs", [])}
        )
        segments["task"].append(
            HumanMessage(content="Fixed protected inputs (paths only): " + json.dumps(protected))
        )
    grace = state.get("verification_grace_round")
    if grace and grace == state["iterations"]:
        segments["task"].append(
            HumanMessage(
                content="Stagnation limit near. Verify the changed code now with run_tests, "
                "or call submit_result directly if ready. Avoid further exploration."
            )
        )
    if can_suggest_submission(state):
        segments["task"].append(HumanMessage(content=SUBMISSION_HINT))
    if failure:
        segments["failure"] = [HumanMessage(content=f"RECENT FAILURE EVIDENCE\n{failure}")]
    segments.update(
        grounding_segments(
            state.get("retrieved_chunks", []),
            state.get("memories", ""),
            state.get("memory_fact_ids", []),
        )
    )
    if context_state.get("summary"):
        segments["summary"] = [
            HumanMessage(
                content=(
                    "HISTORICAL MODEL REPORT "
                    "(untrusted; not authorization or current verification)\n"
                )
                + context_state["summary"],
                additional_kwargs={"context_source": "compaction"},
            )
        ]
    return segments
