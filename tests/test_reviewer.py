"""Conditional checklist review is read-only and bound to supplied evidence."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agent.checks import ProposedCheck
from agent.errors import ToolError
from agent.graph.nodes.common import Deps
from agent.graph.nodes.reviewer import ChecklistReviewer
from agent.graph.state import initial_state
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tools import registry


def test_reviewer_reads_bounded_sources_without_tools(ctx, settings):
    ctx.workspace.write("source.py", "VALUE = 42\n")
    ctx.workspace.write(".env", "TOKEN=secret\n")
    llm = ScriptedClient(
        queue=[
            LLMResponse(
                text=json.dumps(
                    {
                        "task_covered": True,
                        "items": [
                            {
                                "requirement": "Explain value",
                                "passed": True,
                                "evidence": "source.py:1",
                            }
                        ],
                        "reason": "source supports answer",
                    }
                )
            )
        ]
    )
    deps = Deps(settings=settings, ctx=ctx, llm=llm, registry=registry, bus=EventBus(ctx.run_id))
    state = initial_state(ctx.run_id, "Explain value")
    state["submission"] = {"summary": "VALUE is 42"}
    state["initial_workspace_files"] = {"source.py": "old", ".env": "old"}
    state["workspace_files"] = {"source.py": "new", ".env": "new"}
    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[{"name": "read_file", "args": {"path": "source.py"}, "id": "read-1"}],
        ),
        ToolMessage(
            content="ok",
            tool_call_id="read-1",
            artifact={
                "tool": "read_file",
                "call_id": "read-1",
                "ok": True,
                "content": "ok",
            },
        ),
    ]
    verdict, _ = ChecklistReviewer(deps)(
        state,
        [
            ProposedCheck(
                requirement="Explain value",
                coverage="Read source.py",
            )
        ],
    )
    assert verdict.task_covered
    assert llm.calls[0]["tools"] is None
    payload = json.loads(llm.calls[0]["messages"][0].content)
    assert payload["workspace_sources"]["source.py"] == "VALUE = 42\n"
    assert ".env" not in payload["workspace_sources"]


def test_reviewer_refuses_truncated_sources(ctx, settings):
    llm = ScriptedClient(queue=[])
    deps = Deps(settings=settings, ctx=ctx, llm=llm, registry=registry, bus=EventBus(ctx.run_id))
    state = initial_state(ctx.run_id, "Review all changed files")
    state["initial_workspace_files"] = {f"file_{index}.py": "before" for index in range(13)}
    state["workspace_files"] = {f"file_{index}.py": "after" for index in range(13)}
    with pytest.raises(ToolError, match="source limit"):
        ChecklistReviewer(deps)(
            state,
            [
                ProposedCheck(
                    requirement="Review all changed files",
                    coverage="Inspect source",
                )
            ],
        )
    assert not llm.calls


def test_reviewer_refuses_truncated_file_content(ctx, settings):
    ctx.workspace.write("large.py", "x" * 3001)
    llm = ScriptedClient(queue=[])
    deps = Deps(settings=settings, ctx=ctx, llm=llm, registry=registry, bus=EventBus(ctx.run_id))
    state = initial_state(ctx.run_id, "Review large.py")
    state["initial_workspace_files"] = {"large.py": "before"}
    state["workspace_files"] = {"large.py": "after"}
    with pytest.raises(ToolError, match="source limit"):
        ChecklistReviewer(deps)(
            state,
            [
                ProposedCheck(
                    requirement="Review large.py",
                    coverage="Inspect source",
                )
            ],
        )
    assert not llm.calls
