"""Search must work through the graph without bypassing workspace policy."""

import pytest

from agent.graph.strategy import STRATEGIES
from agent.loop import Agent
from agent.observability.events import EventBus, EventType
from agent.policy.risk import RiskPolicy, classify
from agent.tools import registry
from agent.types import RunStatus, ToolCall
from evals.strategy_eval import RoleClient


def test_registered_tools_have_explicit_risk_rules(tmp_path):
    policy = RiskPolicy(60, 1000, True)
    for name in registry.names():
        risk = classify(name, {}, tmp_path, policy)
        assert f"unknown tool: {name}" not in risk.reasons
    assert classify("unknown_search", {}, tmp_path, policy).level == "deny"


@pytest.mark.parametrize("name", ["find_files", "grep"])
def test_search_checks_actual_files_and_policy(ctx, name):
    ws = ctx.workspace
    args = {"pattern": "*" if name == "find_files" else "needle"}
    ws.write("src/good.py", "needle")
    for path in ("nested/.env", "src/.SSH/config", "a/b/private.KEY", "private.pem"):
        ws.write(path, "needle")
    assert classify(name, args, ws.root, RiskPolicy(60, 1000, False)).level == "deny"
    assert classify(name, args, ws.root, RiskPolicy(60, 1000, True)).level == "auto"
    result = registry.invoke(ToolCall(name=name, arguments=args), ctx)
    assert result.ok
    assert result.content == ("src/good.py" if name == "find_files" else "src/good.py:1: needle")


@pytest.mark.parametrize("name", ["find_files", "grep"])
def test_search_rejects_escaped_walk_result(ctx, name, monkeypatch):
    monkeypatch.setattr(ctx.workspace, "walk", lambda: ["../outside.py"])
    result = registry.invoke(ToolCall(name=name, arguments={"pattern": "outside"}), ctx)
    assert not result.ok
    assert "cannot contain '..'" in result.error


def test_grep_skips_binary_and_oversized_files(ctx):
    ctx.workspace.max_file_bytes = 10
    ctx.workspace.write("a.png", "needle")
    (ctx.workspace.root / "b.txt").write_text("needle" * 2, encoding="utf8")
    ctx.workspace.write("c.txt", "needle")
    result = registry.invoke(ToolCall(name="grep", arguments={"pattern": "needle"}), ctx)
    assert result.ok
    assert result.content == "c.txt:1: needle"


@pytest.mark.parametrize("name", ["find_files", "grep"])
def test_search_excludes_hard_link_alias(ctx, name):
    ws = ctx.workspace
    outside = ws.root.parent / "outside.txt"
    outside.write_text("needle", encoding="utf8")
    (ws.root / "alias.py").hardlink_to(outside)
    ws.write("good.py", "needle")
    args = {"pattern": "*" if name == "find_files" else "needle"}
    result = registry.invoke(ToolCall(name=name, arguments=args), ctx)
    assert result.ok
    assert result.content == ("good.py" if name == "find_files" else "good.py:1: needle")


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_search_through_graph(settings, workspace, strategy):
    workspace.write("src/example.py", "answer = 42")
    actions = [
        {"tool": "find_files", "args": {"pattern": "*.py"}},
        {"tool": "grep", "args": {"pattern": "answer", "glob": "src/*.py"}},
        {"tool": "submit_result", "args": {"summary": "42"}},
    ]
    client = RoleClient({"actions": actions}, strategy)
    bus = EventBus()
    result = Agent(settings=settings, llm=client).run(
        "Locate the answer",
        strategy=strategy,
        delivery_kind="read_only",
        workspace=workspace.root,
        bus=bus,
    )
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.completion_status == "unverified"
    results = [e.data for e in bus.history() if e.type == EventType.TOOL_RESULT]
    assert [r["tool"] for r in results] == [a["tool"] for a in actions]
    assert all(r["ok"] for r in results)
    assert "src/example.py" in results[0]["preview"]
    assert "src/example.py:1: answer = 42" in results[1]["preview"]
    client.verify()
