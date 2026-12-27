"""Offline phase 2 contracts. No model credentials or remote services."""

import json

import pytest

from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.types import RunStatus, ToolCall


def action(name, **kwargs):
    return LLMResponse(tool_calls=[ToolCall(name=name, arguments=kwargs)])


def reply(**kwargs):
    return LLMResponse(text=json.dumps(kwargs))


def request(**overrides):
    return action(
        "request_plan", **{"reason": "migrate linked clients", "evidence_ids": [], **overrides}
    )


def run_case(settings, workspace, queue, variant="auto_v2"):
    workspace.write("a.py", "value = 42")
    client = ScriptedClient(
        queue=queue
        + [
            action("read_file", path="a.py"),
            action("submit_result", summary="42"),
            LLMResponse(text="42"),
        ]
    )
    result = Agent(settings=settings, llm=client, _evaluation_variant=variant).run(
        "First inspect the source, then report the value.",
        strategy=variant.split("_")[0],
        workspace=workspace.root,
        delivery_kind="read_only",
    )
    return result, client.calls


@pytest.mark.parametrize("verdict", ["approved", "rejected"])
def test_actor_upgrade(settings, workspace, verdict):
    queue = [request(), reply(decision=verdict, reason="related work")]
    if verdict == "approved":
        queue.append(reply(steps=[{"description": "read and report"}]))
    result, calls = run_case(settings, workspace, queue)
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.strategy_switch_count == int(verdict == "approved")
    assert result.active_strategy == ("plan_execute" if verdict == "approved" else "react")
    assert [c["schema_name"] for c in calls if c.get("schema_name")] == (
        ["strategy_decision", "plan"] if verdict == "approved" else ["strategy_decision"]
    )
    assert "request_plan" in {t.name for t in calls[0]["tools"]}


def test_invalid_or_repeated_evidence(settings, workspace):
    result, calls = run_case(
        settings,
        workspace,
        [
            request(evidence_ids=["absent"]),
            request(),
            reply(decision="rejected", reason="inspect first"),
            request(reason="different phrasing"),
        ],
    )
    assert result.strategy_switch_count == 0
    assert sum(c.get("schema_name") == "strategy_decision" for c in calls) == 1


def test_only_explicit_recovery_request_can_upgrade(settings, workspace):
    queue = [action("read_file", path="missing") for _ in range(2)]
    result, calls = run_case(
        settings, workspace, queue + [reply(decision="adjust", reason="fix the path")]
    )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert not any(c.get("schema_name") in ("strategy_decision", "plan") for c in calls)


def test_exhausted_optional_plan_returns_to_react(settings, workspace):
    result, calls = run_case(
        settings,
        workspace,
        [
            request(),
            reply(decision="approved", reason="linked work"),
            LLMResponse(text="bad"),
            LLMResponse(text="bad"),
        ],
    )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.strategy_switch_count == 0 and result.active_strategy == "react"
    assert sum(c.get("schema_name") == "plan" for c in calls) == 2


@pytest.mark.parametrize("refs", [[], ["E2"]])
def test_recovery_requests_review(settings, workspace, refs):
    queue = [action("read_file", path="missing") for _ in range(2)]
    result, calls = run_case(
        settings,
        workspace,
        queue
        + [
            reply(
                decision="adjust",
                reason="inspect",
                plan_request={"reason": "dependencies", "evidence_ids": refs},
            ),
            reply(decision="approved", reason="linked work"),
            reply(steps=[{"description": "read"}]),
        ],
    )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.strategy_switch_count == 1
    recovery = next(c for c in calls if c.get("schema_name") == "recovery_decision")
    assert json.loads(recovery["messages"][0].content)["tool_evidence"] == [
        {"evidence_id": "E2", "tool": "read_file", "ok": False}
    ]
    assert [c["schema_name"] for c in calls if "schema_name" in c] == [
        "recovery_decision",
        "strategy_decision",
        "plan",
    ]


@pytest.mark.parametrize("short", [True, False])
@pytest.mark.parametrize("exact", [True, False])
def test_one_step_at_a_time(settings, workspace, exact, short):
    import re

    workspace.write("a.py", "value = 42")
    read = action("read_file", path="a.py")
    client = ScriptedClient(
        queue=[
            reply(
                steps=[
                    {"description": "read_file a.py" if exact else "inspect value"},
                    {"description": "confirm value", "expected_tool": "read_file"},
                ]
            ),
            read,
        ]
    )
    ids = []

    def respond(system, messages):
        if "OBSERVER" in system.upper():
            return reply(summary="value 42", step_satisfied=True, verdict="continue")
        match = re.search(r"Current step ID: (\w+)", str(messages))
        if match:
            ids.append(match[1])
            if len(ids) == 1:
                return action(
                    "complete_step",
                    step_id=ids[0],
                    reason="read",
                    evidence_ids=["E1" if short else read.tool_calls[0].id],
                )
            return action("submit_result", summary="42")
        return LLMResponse(text="42")

    client.responder = respond
    result = Agent(settings=settings, llm=client, _evaluation_variant="legacy_v2").run(
        "inspect source", workspace=workspace.root, delivery_kind="read_only"
    )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert len(ids) == 2 and ids[0] != ids[1]
    assert sum(c.get("schema_name") == "observation" for c in client.calls) == int(not exact)


def test_actor_can_copy_evidence_label(settings, workspace):
    from langchain_core.messages import ToolMessage

    read = action("read_file", path="a.py")
    original = read.tool_calls[0].id
    result, calls = run_case(
        settings,
        workspace,
        [
            read,
            request(evidence_ids=["E1", original]),
            reply(decision="rejected", reason="local work"),
        ],
    )
    tool = next(m for m in calls[1]["messages"] if isinstance(m, ToolMessage))
    assert tool.tool_call_id == original
    assert tool.content.startswith("[evidence_id=E1]")
    assert not tool.artifact["content"].startswith("[evidence_id=")
    assert calls[2]["schema_name"] == "strategy_decision"
    facts = json.loads(calls[2]["messages"][0].content)
    assert [item["id"] for item in facts["evidence"]] == [original]
    assert result.status is RunStatus.SUCCEEDED


def recorded_pair(key, name="read_file", *, ok=True):
    from langchain_core.messages import ToolMessage

    from agent.types import ToolResult

    call = ToolCall(id=key, name=name, arguments={})
    result = ToolResult(
        call_id=key,
        tool=name,
        ok=ok,
        content="sample",
        metadata={"workspace_digest": "version-a", "workspace_version": 1},
    )
    return [
        LLMResponse(tool_calls=[call]).as_message(),
        ToolMessage(
            tool_call_id=key,
            name=name,
            content=result.content,
            artifact=result.model_dump(),
            status="success" if ok else "error",
        ),
    ]


def test_evidence_labels_survive_compaction_and_never_change_protocol_ids(settings):
    from agent.context.act import build_act_segments
    from agent.context.compaction import history_digest, message_identity
    from agent.graph.control_evidence import control_evidence
    from agent.graph.state import initial_state
    from agent.llm.requests import request_payload

    state = initial_state(
        "run",
        "inspect",
        trusted_run={
            "requested_strategy": "auto",
            "strategy_version": 2,
            "variant": "auto_v2",
            "contract": {},
            "checks": [],
        },
    )
    prefix = recorded_pair("first") + recorded_pair("control", "request_plan")
    state["messages"] = prefix + recorded_pair("third")
    state["context_state"] = {
        "version": 1,
        "summary": "a previous result",
        "covered_ids": [message_identity(m, i) for i, m in enumerate(prefix)],
        "source_digest": history_digest(prefix),
    }
    before = history_digest(state["messages"])
    tail = build_act_segments(state, None, settings)["history"]
    assert len(tail) == 2
    payload = request_payload(
        system="act", messages=tail, model="test", max_tokens=100, thinking=False
    )
    assert payload["messages"][-1]["tool_call_id"] == "third"
    assert payload["messages"][-1]["content"] == "[evidence_id=E3]\nsample"
    assert history_digest(state["messages"]) == before
    index = control_evidence(state)
    assert index.resolve("E1").call_id == "first"
    assert index.resolve("E3").call_id == "third"
    assert index.resolve("E2") is index.resolve("control") is None
    limited = build_act_segments(state, None, settings, enabled_tools=["read_file"])
    assert limited["history"][-1].content == "sample"
    state["iterations"] = settings.max_iterations - 2
    assert build_act_segments(state, None, settings)["history"][-1].content == "sample"


def test_ambiguous_and_unpaired_evidence_fails_closed():
    from agent.graph.control_evidence import control_evidence
    from agent.graph.state import AgentState

    state = AgentState(messages=recorded_pair("one") + recorded_pair("E1"))
    index = control_evidence(state)
    assert index.resolve("E1") is None
    assert index.resolve("one").call_id == "one"
    assert index.resolve("E2").call_id == "E1"
    state["messages"].extend(recorded_pair("one"))
    state["messages"].append(recorded_pair("orphan")[1])
    state["messages"].extend(recorded_pair("end"))
    index = control_evidence(state)
    for key in ("one", "E1", "E3", "orphan", "E4", "read_file", "E05"):
        assert index.resolve(key) is None
    assert index.resolve("E5").call_id == "end"
    assert control_evidence(AgentState(messages=[])).resolve("E5") is None


def test_evidence_validation_is_identical_for_short_and_original_ids():
    from agent.graph.nodes.decisions import evidence
    from agent.graph.state import AgentState

    state = AgentState(
        task="read",
        workspace_digest="version-a",
        workspace_version=1,
        messages=recorded_pair("first") + recorded_pair("failed", ok=False),
    )

    def check(*refs):
        return evidence(state, {"evidence_ids": refs}, step=True)

    assert check("first") == check("E1", "first", "E1")
    assert check("E1", "E99")[2].startswith("Unknown")
    assert check("E2")[2].startswith("Failed")
    state["workspace_version"] = 2
    assert check("first") == check("E1")
    assert check("E1")[2].startswith("Stale")


def test_unknown_charge_stops_resume(tmp_path):
    from agent.context.usage import UsageLedger
    from agent.errors import ConfigError
    from agent.types import Usage

    ledger = UsageLedger(tmp_path, "example", Usage())
    ledger.begin("plan/1", 2)
    with pytest.raises(ConfigError, match="unknown charge"):
        UsageLedger(tmp_path, "example", Usage())
    ledger.record("plan", Usage(requests=1))
    restored = UsageLedger(tmp_path, "example", Usage())
    assert restored.reconcile(Usage(), 0).requests == 1
    assert restored.begin("plan/1", 2) == "plan/1/2"


@pytest.mark.parametrize("boundary", ["decision", "plan", "after"])
def test_resume_at_request_boundaries(settings, workspace, monkeypatch, boundary):
    from agent.graph.nodes.context_prepare import ContextPrepareNode
    from agent.graph.nodes.decisions import StrategyDecision
    from agent.graph.nodes.planning import PlanningNodes

    workspace.write("a.py", "value = 42")
    approve = reply(decision="approved", reason="coordination needed")
    plan = reply(steps=[{"description": "read"}])
    cls, name = {
        "decision": (StrategyDecision, "__call__"),
        "plan": (PlanningNodes, "plan"),
        "after": (ContextPrepareNode, "__call__"),
    }[boundary]
    original = getattr(cls, name)

    def crash(self, state):
        if state.get("upgrade_request") or state.get("strategy_switch_count"):
            raise RuntimeError("simulated stop")
        return original(self, state)

    with monkeypatch.context() as patch:
        patch.setattr(cls, name, crash)
        result = Agent(settings=settings, llm=ScriptedClient(queue=[request(), approve, plan])).run(
            "inspect", strategy="auto", workspace=workspace.root, delivery_kind="read_only"
        )
    assert "simulated stop" in result.error
    assert result.strategy_switch_count == int(boundary == "after")
    pending = {"decision": [approve, plan], "plan": [plan], "after": []}[boundary]
    client = ScriptedClient(
        queue=pending
        + [
            action("read_file", path="a.py"),
            action("submit_result", summary="42"),
            LLMResponse(text="42"),
        ]
    )
    resumed = Agent(settings=settings, llm=client).run(
        "inspect", workspace=workspace.root, run_id=result.run_id, resume={}
    )
    assert resumed.status is RunStatus.SUCCEEDED, resumed.error
    assert resumed.strategy_switch_count == 1 and resumed.iterations == 3
    assert sum(c.get("schema_name") == "strategy_decision" for c in client.calls) == int(
        boundary == "decision"
    )
    assert sum(c.get("schema_name") == "plan" for c in client.calls) == int(boundary != "after")


def test_reject_mixed_batch_before_any_write(settings, workspace):
    mixed = request()
    mixed.tool_calls.append(ToolCall(name="write_file", arguments={"path": "x", "content": "bad"}))
    result, calls = run_case(settings, workspace, [mixed])
    assert not (workspace.root / "x").exists()
    assert result.strategy_switch_count == 0
    assert not any(c.get("schema_name") == "strategy_decision" for c in calls)


def test_unavailable_decision_keeps_react(settings, workspace):
    result, calls = run_case(settings, workspace, [request(), reply(bad=1), reply(bad=2)])
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.active_strategy == "react"
    assert sum(c.get("schema_name") == "strategy_decision" for c in calls) == 2
    assert "Review unavailable" in str(calls[3]["messages"])


@pytest.mark.parametrize("short", [True, False])
@pytest.mark.parametrize("changed", [True, False])
def test_recheck_read_before_resuming_plan(settings, workspace, monkeypatch, changed, short):
    from agent.graph.nodes.planning import PlanningNodes

    workspace.write("a.py", "value = 42")
    read = action("read_file", path="a.py")
    key = read.tool_calls[0].id

    def crash(self, state):
        raise RuntimeError("reopen before plan")

    with monkeypatch.context() as patch:
        patch.setattr(PlanningNodes, "plan", crash)
        result = Agent(
            settings=settings,
            llm=ScriptedClient(
                queue=[
                    read,
                    request(evidence_ids=["E1", key] if short else [key, key]),
                    reply(decision="approved", reason="linked"),
                ]
            ),
        ).run("inspect", strategy="auto", workspace=workspace.root, delivery_kind="read_only")
    assert "reopen before plan" in result.error
    workspace.write("a.py" if changed else "other.py", "value = 43")
    client = ScriptedClient(
        queue=(
            ([] if changed else [reply(steps=[{"description": "read"}])])
            + [
                action("read_file", path="a.py"),
                action("submit_result", summary="done"),
                LLMResponse(text="done"),
            ]
        )
    )
    resumed = Agent(settings=settings, llm=client).run(
        "inspect", workspace=workspace.root, run_id=result.run_id, resume={}
    )
    assert resumed.strategy_switch_count == int(not changed)
    assert sum(c.get("schema_name") == "plan" for c in client.calls) == int(not changed)
    assert not any(c.get("schema_name") == "strategy_decision" for c in client.calls)


def test_review_replan_and_fallback(settings, workspace):
    # Distinct successful reads leave the goal ambiguous without violating the
    # repeated-call guard. A failed third attempt cannot support step completion.
    read = action("read_file", path="a.py", end_line=1)
    result, calls = run_case(
        settings,
        workspace,
        [
            reply(steps=[{"description": "inspect value"}]),
            read,
            action("read_file", path="a.py", start_line=1),
            action("read_file", path="a.py"),
            reply(summary="need new route", step_satisfied=False, verdict="replan"),
            reply(decision="continue", reason="focus on result"),
        ],
        variant="legacy_v2",
    )
    assert sum(c.get("schema_name") == "observation" for c in calls) == 1, result.error
    judges = [str(c["messages"]) for c in calls if c.get("schema_name") == "recovery_decision"]
    assert judges and "R5" in judges[0]
