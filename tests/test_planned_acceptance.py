import json
import sys

import pytest

from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.types import RunStatus, ToolCall


def reply(**kwargs):
    return LLMResponse(text=json.dumps(kwargs))


def submit():
    return LLMResponse(tool_calls=[ToolCall(name="submit_result", arguments={"summary": "done"})])


@pytest.mark.parametrize("valid", [True, False])
def test_none_override(settings, workspace, valid):
    from server.app import list_approvals

    workspace.write(
        "test_config.py", "from config import value\ndef test_false(): assert value(False) is False"
    )
    code = (
        "def value(x): return x" if valid else "def value(x): return x if x is not None else True"
    )
    write = LLMResponse(
        tool_calls=[
            ToolCall(
                name="write_file",
                arguments={"path": "config.py", "content": "# filler\n" * 400 + code},
            )
        ]
    )
    llm = ScriptedClient(
        queue=[
            reply(steps=[{"description": "implement"}], criteria=["Keep False", "Keep None"]),
            write,
            submit(),
            reply(
                checks=[
                    {
                        "requirement": "R1",
                        "command": [sys.executable, "-m", "pytest", "-q", "test_config.py"],
                        "coverage": "assert False",
                    },
                    {"requirement": "R2", "coverage": "no test"},
                ]
            ),
            reply(
                task_covered=valid,
                reason="config.py",
                items=[
                    {"requirement": "R1", "passed": True, "evidence": "test_false"},
                    {"requirement": "R2", "passed": valid, "evidence": code},
                ],
            ),
            LLMResponse(text="summary"),
        ]
    )
    agent = Agent(settings=settings, llm=llm)
    task = "Keep explicit False and None"
    first = agent.run(task, strategy="plan_execute", workspace=workspace.root)
    assert first.status is RunStatus.ACTING, first.error
    pending = next(p for p in list_approvals(settings) if p["run_id"] == first.run_id)
    assert pending["kind"] == "checklist_confirmation"
    final = agent.run(
        task,
        workspace=workspace.root,
        run_id=first.run_id,
        resume={
            "approved": True,
            "approval_id": pending["id"],
            "wait_started_at": pending["wait_started_at"],
        },
    )
    if final.status is RunStatus.ACTING:
        approval = next(p for p in list_approvals(settings) if p["run_id"] == first.run_id)
        assert approval["args"]["argv"][-1] == "test_config.py"
        final = agent.run(
            task,
            workspace=workspace.root,
            run_id=first.run_id,
            resume={
                "approved": True,
                "approval_id": approval["id"],
                "expires_at": approval["expires_at"],
            },
        )
    assert (final.status is RunStatus.SUCCEEDED) == valid, final.error
    assert [c.get("schema_name") for c in llm.calls].count("check_planner") == 1
    for role in ["check_planner", "checklist_review"]:
        call = next(c for c in llm.calls if c.get("schema_name") == role)
        assert call["tools"] is None and code in str(call["messages"])


def test_duplicate_proposal_cannot_escape_rejection(settings, workspace):
    from server.app import list_approvals

    proposal = reply(checks=[{"requirement": "R1", "coverage": "unknown"}])
    llm = ScriptedClient(
        queue=[
            reply(steps=[{"description": "deliver"}], criteria=["test"]),
            submit(),
            proposal,
            proposal,
            LLMResponse(text="stopped"),
        ]
    )
    agent = Agent(settings=settings, llm=llm)
    first = agent.run("deliver", workspace=workspace.root, strategy="plan_execute")
    pending = next(p for p in list_approvals(settings) if p["run_id"] == first.run_id)
    final = agent.run(
        "deliver",
        workspace=workspace.root,
        run_id=first.run_id,
        resume={"approved": False, "reason": "Choose tests", "approval_id": pending["id"]},
    )
    assert final.status is RunStatus.ABORTED and "repeated" in final.error
    assert "Choose tests" in str(llm.calls[3]["messages"])
    assert not any(c.get("schema_name") == "checklist_review" for c in llm.calls)


def test_mappings_and_shared_commands(ctx):
    from agent.checks import ProposedCheck, checks_digest
    from agent.graph.nodes.reviewer import mapped_checks
    from agent.graph.verification import CompletionGate

    state = {"acceptance_criteria": {"R1": "False", "R2": "None"}}
    checks = [
        ProposedCheck(requirement=i, command=["pytest", "-q"], coverage="test_config")
        for i in state["acceptance_criteria"]
    ]
    with pytest.raises(ValueError):
        mapped_checks(state, [checks[0], checks[0]])
    checks = mapped_checks(state, checks[::-1])
    assert all(c.review_required for c in checks)
    gate = CompletionGate(ctx, [])
    gate.use_confirmed_checks(checks, checks_digest(ctx.run_id, checks))
    assert len(gate.required_checks) == 1


def test_auto_upgrade_and_replan_retain_original_criteria(ctx, settings):
    from agent.graph.nodes import Deps
    from agent.graph.nodes.planning import PlanningNodes
    from agent.graph.replan_policy import ReplanTrigger
    from agent.graph.state import initial_state
    from agent.graph.verification_types import RecoveryDecision
    from agent.observability.events import EventBus
    from agent.tools import registry

    llm = ScriptedClient(
        queue=[
            reply(steps=[{"description": "repair"}], criteria=["original", "remaining"]),
            reply(steps=[{"description": "verify"}]),
        ]
    )
    state = initial_state(
        ctx.run_id,
        "repair",
        trusted_run={
            "acceptance_version": 1,
            "checks": [],
            "requested_strategy": "auto",
            "contract": {"delivery_kind": "execute"},
        },
    )
    state.update(
        pending_upgrade="R4",
        recovery_trigger=ReplanTrigger("R4", 5, "r", "stalled"),
        recovery_decision=RecoveryDecision.ADJUST,
    )
    nodes = PlanningNodes(
        Deps(settings=settings, ctx=ctx, llm=llm, registry=registry, bus=EventBus(ctx.run_id))
    )
    state.update(nodes.plan(state))
    assert state["active_strategy"] == "plan_execute"
    state.update(nodes.replan(state))
    assert state["acceptance_criteria"] == {"R1": "original", "R2": "remaining"}
    assert state["strategy_switch_count"] == 1


def test_fix_after_review_reuses_checklist_but_rechecks_new_snapshot(settings, workspace):
    from server.app import list_approvals

    workspace.write(
        "test_visible.py",
        "from config import value\ndef test_false(): assert value(False) is False",
    )
    command = [sys.executable, "-m", "pytest", "-q", "test_visible.py"]
    proposal = reply(checks=[{"requirement": "R1", "command": command, "coverage": "False only"}])

    def change(body):
        return LLMResponse(
            tool_calls=[
                ToolCall(name="write_file", arguments={"path": "config.py", "content": body})
            ]
        )

    def review(ok):
        return reply(
            task_covered=ok,
            reason="config.py",
            items=[
                {
                    "requirement": "R1",
                    "passed": ok,
                    "evidence": "config.py explicit None",
                    "gap": "missing_test" if ok else "violation",
                }
            ],
        )

    llm = ScriptedClient(
        queue=[
            reply(steps=[{"description": "implement"}], criteria=["Keep False and None"]),
            change("def value(x): return x if x is not None else True"),
            submit(),
            proposal,
            review(False),
            change("def value(x): return x"),
            submit(),
            proposal,
            review(True),
            LLMResponse(text="done"),
        ]
    )
    agent = Agent(settings=settings, llm=llm)
    task = "keep False and None"
    result = agent.run(task, workspace=workspace.root, strategy="plan_execute")
    approvals = []
    for _ in range(3):
        if result.status is not RunStatus.ACTING:
            break
        pending = next(p for p in list_approvals(settings) if p["run_id"] == result.run_id)
        approvals.append(pending["kind"])
        result = agent.run(
            task,
            workspace=workspace.root,
            run_id=result.run_id,
            resume={
                "approved": True,
                "approval_id": pending["id"],
                "wait_started_at": pending.get("wait_started_at"),
                "expires_at": pending.get("expires_at"),
            },
        )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert approvals.count("checklist_confirmation") == 1
    assert sum(c.get("schema_name") == "checklist_review" for c in llm.calls) == 2
    assert "config.py explicit None" in str([c for c in llm.calls if c["tools"]][2]["messages"])
    assert workspace.read("config.py") == "def value(x): return x"
