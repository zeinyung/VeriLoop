"""Model-facing diagnostics preserve version and execution semantics."""

from agent.graph.verification_types import CompletionDecision, VerificationKind, VerificationResult
from agent.tool_failures import make_failure
from agent.types import ToolResult
from agent.utils import build_failure_brief


def _check(identifier, version, *, status="failed", agent_initiated=False):
    return VerificationResult(
        id=identifier,
        check_id="tests",
        kind=VerificationKind.TESTS,
        command=["pytest"],
        status=status,
        exit_code=1 if status == "failed" else 0,
        failed_tests=["test_example"] if status == "failed" else [],
        workspace_version=version,
        files_digest=f"digest-{version}",
        agent_initiated=agent_initiated,
        produced_at=1,
    )


def test_old_failure_is_historical_without_claiming_it_was_fixed():
    brief = build_failure_brief(
        {
            "workspace_version": 2,
            "workspace_digest": "digest-2",
            "evidence": [_check("old-failure", 1)],
        }
    )
    assert "historical" in brief
    assert "workspace_version=1" in brief
    assert "old-failure" in brief
    assert "test_example" in brief
    assert "resolved_by=" not in brief


def test_current_trusted_pass_is_distinguished_from_old_failure():
    brief = build_failure_brief(
        {
            "workspace_version": 2,
            "workspace_digest": "digest-2",
            "completion": CompletionDecision(
                allowed=False, status="executed_only", reasons=[], evidence_ids=["current-pass"]
            ),
            "evidence": [_check("old-failure", 1), _check("current-pass", 2, status="passed")],
        }
    )
    assert "historical" in brief
    assert "resolved_by=current-pass" in brief


def test_current_pass_not_accepted_by_gate_cannot_resolve_failure():
    brief = build_failure_brief(
        {
            "workspace_version": 2,
            "workspace_digest": "digest-2",
            "evidence": [_check("old-failure", 1), _check("unaccepted-pass", 2, status="passed")],
        }
    )
    assert "resolved_by=" not in brief


def test_replan_keeps_evidence_version_and_gate_acceptance(ctx, settings):
    from agent.graph.nodes.common import Deps
    from agent.graph.nodes.planning import PlanningNodes
    from agent.graph.state import initial_state
    from agent.llm.base import LLMResponse
    from agent.llm.scripted import ScriptedClient
    from agent.observability.events import EventBus
    from agent.tools import registry
    from agent.types import Plan, Step

    state = initial_state(ctx.run_id, "fix")
    state["plan"] = Plan(goal="fix", steps=[Step(description="inspect")])
    state["workspace_version"] = 2
    state["workspace_digest"] = "digest-2"
    state["evidence_version"] = 1
    state["evidence"] = [_check("old-failure", 1), _check("pass", 2, status="passed")]
    state["completion"] = CompletionDecision(
        allowed=False, status="executed_only", reasons=[], evidence_ids=["pass"]
    )
    llm = ScriptedClient(queue=[LLMResponse(text='{"steps":[{"description":"verify"}]}')])
    deps = Deps(settings=settings, llm=llm, registry=registry, ctx=ctx, bus=EventBus(ctx.run_id))
    PlanningNodes(deps).replan(state)
    assert "resolved_by=" not in str(llm.calls)


def test_agent_initiated_or_old_pass_cannot_resolve_failure():
    for passed in (
        _check("agent-pass", 2, status="passed", agent_initiated=True),
        _check("old-pass", 1, status="passed"),
    ):
        brief = build_failure_brief(
            {
                "workspace_version": 2,
                "workspace_digest": "digest-2",
                "evidence": [_check("current-failure", 2), passed],
            }
        )
        assert "current" in brief
        assert "resolved_by=" not in brief


def test_unversioned_tool_denial_is_not_described_as_current_code_failure():
    result = ToolResult(
        call_id="denied",
        tool="run_command",
        ok=False,
        error="not permitted",
        failure=make_failure(
            "policy_denied", "stop", "policy", execution_attempted=False, counts_toward_streak=False
        ),
    )
    brief = build_failure_brief({"workspace_version": 2, "recovery_results": [result]})
    assert "version_unknown" in brief
    assert "call_id=denied" in brief
    assert "error_type=policy_denied" in brief
    assert "execution_attempted=False" in brief


def test_later_failure_or_mismatched_digest_does_not_resolve_old_failure():
    passed = _check("pass", 2, status="passed")
    failed = _check("latest-failure", 2)
    brief = build_failure_brief(
        {
            "workspace_version": 2,
            "workspace_digest": "digest-2",
            "evidence": [_check("old-failure", 1), passed, failed],
        }
    )
    assert "resolved_by=" not in brief
    passed.files_digest = "unrelated-digest"
    brief = build_failure_brief(
        {
            "workspace_version": 2,
            "workspace_digest": "digest-2",
            "evidence": [_check("old-failure", 1), passed],
        }
    )
    assert "resolved_by=" not in brief
