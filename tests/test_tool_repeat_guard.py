"""Scripted tool execution tests; invoke is faked so no commands are run."""

from langchain_core.messages import AIMessage, ToolMessage

from agent.graph.nodes import Deps, Nodes
from agent.graph.state import initial_state
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tool_failures import attempt_digest
from agent.tools import registry
from agent.types import Plan, RecoveryWindow, Step, ToolResult


def test_run_tests_repeats_only_after_workspace_changes(ctx, settings, monkeypatch):
    deps = Deps(settings=settings, llm=ScriptedClient.demo(), registry=registry,
                ctx=ctx, bus=EventBus(), tool_names=registry.names())
    node = Nodes(deps).tools
    invoked: list[str] = []

    def fake_invoke(payload, *, runtime):
        call = payload["messages"][0].tool_calls[0]
        invoked.append(call["id"])
        result = ToolResult(call_id=call["id"], tool="run_tests", ok=True,
                            content="1 passed (fake execution)")
        return {"messages": [ToolMessage(content=result.content, name="run_tests",
                                          tool_call_id=call["id"], artifact=result.model_dump())]}

    monkeypatch.setattr(node.node, "invoke", fake_invoke)
    state = initial_state("run-repeat", "test changes")
    outcomes = []
    for index, version in enumerate((0, 0, 0, 1), start=1):
        state["workspace_version"] = version
        state["messages"] = [AIMessage(content="", tool_calls=[{
            "id": f"call-{index}", "name": "run_tests", "args": {"path": "."},
        }])]
        update = node(state)
        outcomes.append(update["last_results"][0])
        state["call_attempts"] = update["call_attempts"]

    assert [item.ok for item in outcomes] == [True, True, False, True]
    assert outcomes[2].failure.error_type == "repeat_guard"
    assert invoked == ["call-1", "call-2", "call-4"]


def test_replan_scope_allows_the_baseline_call_again(ctx, settings, monkeypatch):
    deps = Deps(settings=settings, llm=ScriptedClient.demo(), registry=registry,
                ctx=ctx, bus=EventBus(), tool_names=registry.names())
    node = Nodes(deps).tools
    invoked: list[str] = []

    def fake_invoke(payload, *, runtime):
        call = payload["messages"][0].tool_calls[0]
        invoked.append(call["id"])
        result = ToolResult(call_id=call["id"], tool="list_dir", ok=True, content="ok")
        return {"messages": [ToolMessage(
            content="ok", name="list_dir", tool_call_id=call["id"],
            artifact=result.model_dump(),
        )]}

    monkeypatch.setattr(node.node, "invoke", fake_invoke)
    state = initial_state("replan-repeat", "inspect")
    state["plan"] = Plan(goal="inspect", steps=[Step(id="step", description="inspect")])
    arguments = {"path": "."}
    for index in range(2):
        state["messages"] = [AIMessage(content="", tool_calls=[{
            "id": f"old-{index}", "name": "list_dir", "args": arguments,
        }])]
        update = node(state)
        state["call_attempts"] = update["call_attempts"]

    state["plan"].revision = 1
    state["recovery_epoch"] = 1
    state["recovery_window"] = RecoveryWindow(
        trigger_key="R1:attempt:abc:e0",
        decision="replan",
        recovery_epoch=1,
        baseline_tool_family="workspace_read",
        baseline_attempt_digest=attempt_digest("list_dir", arguments),
        baseline_failure_digest="a" * 64,
        allow_same_attempt=True,
        corrections_remaining=2,
        executions_remaining=2,
        opened_iteration=1,
    )
    state["messages"] = [AIMessage(content="", tool_calls=[{
        "id": "new-plan", "name": "list_dir", "args": arguments,
    }])]
    result = node(state)
    assert result["last_results"][0].ok
    assert invoked == ["old-0", "old-1", "new-plan"]
