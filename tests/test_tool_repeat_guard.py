"""Scripted tool execution tests; invoke is faked so no commands are run."""

from langchain_core.messages import AIMessage, ToolMessage

from agent.graph.nodes import Deps, Nodes
from agent.graph.state import initial_state
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tools import registry
from agent.types import ToolResult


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
        state["seen_calls"] = update["seen_calls"]

    assert [item.ok for item in outcomes] == [True, True, False, True]
    assert "identical call" in (outcomes[2].error or "")
    assert invoked == ["call-1", "call-2", "call-4"]
