"""标准 ToolNode 与项目策略的集成测试，覆盖多调用和失败消息配对。"""

from langchain_core.messages import AIMessage, ToolMessage

from agent.graph.nodes import Deps, Nodes
from agent.graph.state import initial_state
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus, EventType
from agent.tools import registry
from agent.types import Usage
from agent.workspace.watcher import WorkspaceWatcher


def make_nodes(ctx, settings, names=None):
    return Nodes(Deps(
        settings=settings,
        llm=ScriptedClient.demo(),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
        tool_names=names if names is not None else registry.names(),
    ))


def tool_state(*calls):
    state = initial_state("run_test", "exercise tool execution")
    state["messages"] = [AIMessage(content="", tool_calls=list(calls))]
    return state


def test_dependent_tools_execute_sequentially_and_preserve_ids(ctx, settings):
    nodes = make_nodes(ctx, settings)
    result = nodes.tools(tool_state(
        {"id": "write", "name": "write_file", "args": {"path": "a.py", "content": "42"}},
        {"id": "read", "name": "read_file", "args": {"path": "a.py"}},
    ))
    assert [r.call_id for r in result["last_results"]] == ["write", "read"]
    assert all(r.ok for r in result["last_results"])
    assert "42" in result["last_results"][1].content
    assert all(isinstance(m, ToolMessage) for m in result["messages"])
    assert [m.tool_call_id for m in result["messages"]] == ["write", "read"]


def test_replayed_result_keeps_execution_version_after_other_file_changes(ctx, settings):
    watcher = WorkspaceWatcher(ctx.workspace.root,
                               record_path=settings.trace_dir / "watcher.jsonl")
    ctx.scratch["workspace_watcher"] = watcher
    nodes = make_nodes(ctx, settings)
    state = tool_state({"id": "write", "name": "write_file",
                        "args": {"path": "created.py", "content": "value = 1"}})
    first = nodes.tools(state)["last_results"][0]
    assert first.ok
    original_version = first.metadata["workspace_version"]
    original_digest = first.metadata["workspace_digest"]
    (ctx.workspace.root / "other.py").write_text("changed = 2", encoding="utf-8")
    watcher.scan(full=True)
    assert watcher.workspace_version > original_version
    replay = nodes.tools(state)["last_results"][0]
    assert replay.ok
    assert replay.metadata["execution_attempted"] is False
    assert replay.metadata["workspace_version"] == original_version
    assert replay.metadata["workspace_digest"] == original_digest


def test_validation_error_is_an_error_tool_message(ctx, settings):
    result = make_nodes(ctx, settings).tools(tool_state(
        {"id": "bad", "name": "read_file", "args": {}},
    ))
    assert result["messages"][0].status == "error"
    assert result["messages"][0].tool_call_id == "bad"
    assert result["last_results"][0].ok is False
    assert result["last_results"][0].failure.error_type == "invalid_arguments"
    assert result["last_results"][0].failure.execution_attempted is False


def test_disabled_tool_cannot_execute_even_if_it_is_registered(ctx, settings):
    result = make_nodes(ctx, settings, ["read_file"]).tools(tool_state(
        {"id": "denied", "name": "write_file", "args": {"path": "x.py", "content": "x"}},
    ))
    assert result["last_results"][0].ok is False
    assert result["last_results"][0].failure.error_type == "unknown_tool"
    assert not ctx.workspace.exists("x.py")


def test_failed_process_is_reported_to_model_as_failure(ctx, settings):
    result = make_nodes(ctx, settings).tools(tool_state(
        {"id": "exit", "name": "run_python", "args": {"code": "raise SystemExit(7)"}},
    ))
    assert result["last_results"][0].ok is False
    assert "exit code: 7" in result["messages"][0].content
    assert result["messages"][0].status == "error"


def test_repeat_guard_returns_a_matching_result_for_every_call(ctx, settings):
    result = make_nodes(ctx, settings).tools(tool_state(
        *[{"id": f"c{i}", "name": "list_dir", "args": {"path": "."}} for i in range(3)]
    ))
    assert [r.ok for r in result["last_results"]] == [True, True, False]
    assert [m.tool_call_id for m in result["messages"]] == ["c0", "c1", "c2"]
    assert result["messages"][-1].status == "error"


def test_exhausted_cost_budget_refuses_all_pending_calls(ctx, settings):
    state = tool_state(
        {"id": "a", "name": "write_file", "args": {"path": "a.py", "content": "1"}},
        {"id": "b", "name": "write_file", "args": {"path": "b.py", "content": "2"}},
    )
    state["usage"] = Usage(usd=settings.usd_budget + 1)
    result = make_nodes(ctx, settings).tools(state)
    assert len(result["messages"]) == 2
    assert not any(r.ok for r in result["last_results"])
    assert not ctx.workspace.exists("a.py")
    assert not ctx.workspace.exists("b.py")


def test_all_attempts_have_paired_metrics_events(ctx, settings):
    nodes = make_nodes(ctx, settings)
    nodes.tools(tool_state({"id": "bad", "name": "missing_tool", "args": {}}))
    events = nodes.tools.d.bus.history()
    assert [e.type for e in events] == [EventType.TOOL_CALLED, EventType.TOOL_RESULT]
    assert events[-1].data["ok"] is False
