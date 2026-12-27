"""Archive pages must survive the actual tools -> Act message boundary."""

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from agent.context.archive import OutputArchive, OutputRef
from agent.errors import ToolError
from agent.graph.nodes import Deps, Nodes
from agent.graph.state import initial_state
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus
from agent.tools import registry
from agent.tools.context import ReadContextSource, read_context_source
from agent.types import ToolResult


def _store(ctx, text, *, ok=True):
    result = ToolResult(
        tool="run_tests",
        call_id="log",
        ok=ok,
        content=text if ok else "",
        error=None if ok else text,
        metadata={"other": "metadata-only"},
    )
    archive = OutputArchive(ctx.settings, ctx.run_id)
    ref = OutputRef.model_validate(archive.store(result, force=True).metadata["context_output"])
    ctx.scratch["context_sources"] = {ref.source_id: ref.model_dump()}
    return ref


def _read(ctx, ref, **kwargs):
    raw = read_context_source(ctx, ReadContextSource(source_id=ref.source_id, **kwargs))
    assert len(raw) <= 4000
    page = json.loads(raw)
    assert page["historical"] and page["source_id"] == ref.source_id
    return page


def test_pages_and_search_reach_act_intact(ctx, settings):
    ref = _store(ctx, "X" * 3500 + "MISSING_MARKER" + '中文🚀"\\\n' * 600)
    client = ScriptedClient()
    nodes = Nodes(
        Deps(
            settings=settings,
            llm=client,
            registry=registry,
            ctx=ctx,
            bus=EventBus(ctx.run_id),
            tool_names=["read_context_source"],
        )
    )

    def act_page(call_id, **options):
        state = initial_state(ctx.run_id, "inspect")
        args = {"source_id": ref.source_id, **options}
        call = {"id": call_id, "name": "read_context_source", "args": args}
        state["context_sources"] = ctx.scratch["context_sources"]
        state["messages"] = [AIMessage(content="", tool_calls=[call])]
        update = nodes.tools(state)
        result = update["last_results"][0]
        assert result.ok
        state.update({**update, "messages": state["messages"] + update["messages"]})
        nodes.act(state)
        sent = next(m for m in client.calls[-1]["messages"] if isinstance(m, ToolMessage))
        assert sent.content == result.content
        return json.loads(sent.content)

    full = OutputArchive(settings, ctx.run_id).read(ref)
    offset = 0
    pages = []
    while offset < len(full):
        page = act_page(f"page{offset}", offset=offset)
        assert page["offset"] == offset and page["content"]
        offset += len(page["content"])
        assert page["next_offset"] == offset and page["eof"] == (offset == len(full))
        pages.append(page["content"])
    assert len(pages) > 1 and "".join(pages) == full
    (hit,) = act_page("search", query="MISSING_MARKER", context_lines=0)["matches"]
    assert hit["line"] == 1 and "MISSING_MARKER" in hit["content"]
    assert "MISSING_MARKER" in act_page("line", start_line=1, end_line=1)["content"]


@pytest.mark.parametrize("ok", [True, False])
def test_search_uses_body_lines_and_literal_hits(ctx, ok):
    text = '头部\r\n\r\n路径 "C:\\log"\r\nE[1].*\r\n结束\r\nE1xxx\r\nE[1].*'
    ref = _store(ctx, text, ok=ok)
    params = dict(query="E[1].*", context_lines=1, max_matches=1)
    first = _read(ctx, ref, **params)
    assert first["field"] == ("content" if ok else "error")
    (hit,) = first["matches"]
    assert hit["line"] == 4 and hit["start_line"] == 3 and not hit["truncated"]
    assert hit["content"].splitlines() == text.splitlines()[2:5]
    second = _read(ctx, ref, **params, start_line=first["next_line"])
    assert [m["line"] for m in second["matches"]] == [7]
    assert second["next_line"] is None
    assert not _read(ctx, ref, **params, start_line=5, end_line=6)["matches"]
    assert not _read(ctx, ref, query="metadata-only")["matches"]
    assert not _read(ctx, ref, query="e[1].*")["matches"]
    assert (
        _read(ctx, ref, start_line=2, end_line=4)["content"].splitlines() == text.splitlines()[1:4]
    )
    assert _read(ctx, ref, start_line=99)["content"] == ""


def test_search_repeated_stacks_and_long_line(ctx):
    frames = "".join(f'Traceback\n  File "worker.py"\n错误 记录-{i:04d}\n' for i in range(1200))
    long_line = "前" * 8000 + "needle" + '后"\\' * 2000
    ref = _store(ctx, frames + long_line, ok=False)
    (hit,) = _read(ctx, ref, query="记录-0917", context_lines=1)["matches"]
    assert hit["line"] == 2754
    assert hit["content"].splitlines() == ['  File "worker.py"', "错误 记录-0917", "Traceback"]
    (hit,) = _read(ctx, ref, query="needle")["matches"]
    assert hit["line"] == 3601 and hit["truncated"] and "needle" in hit["content"]
    window = _read(ctx, ref, start_line=3601, end_line=3601, offset=hit["offset"])
    assert window["content"].startswith(hit["content"])
    result = ""
    while True:
        page = _read(ctx, ref, start_line=3601, end_line=3601, offset=len(result))
        assert page["content"]
        result += page["content"]
        if page["eof"]:
            break
    assert result == long_line


def test_search_response_budget_resumes_at_first_omitted_hit(ctx):
    ref = _store(ctx, ("hit" + '"' * 800 + "\n") * 6)
    lines = []
    start = 1
    while start is not None:
        page = _read(ctx, ref, query="hit", start_line=start, context_lines=0)
        lines.extend(m["line"] for m in page["matches"])
        assert page["next_line"] is None or page["next_line"] > start
        start = page["next_line"]
    assert lines == list(range(1, 7))


@pytest.mark.parametrize("params", [{"query": "secret"}, {"start_line": 1}])
def test_body_views_enforce_authorization_integrity_and_legacy_filtering(ctx, monkeypatch, params):
    with monkeypatch.context() as old:
        old.setattr("agent.context.archive.sanitize_output", lambda data: data)
        ref = _store(ctx, "api_key=secret_sensitive_example\nvisible")
    path = OutputArchive(ctx.settings, ctx.run_id).root / ref.key
    assert b"secret_sensitive_example" in path.read_bytes()
    assert "secret_sensitive_example" not in str(_read(ctx, ref, **params))
    with pytest.raises(ToolError, match="authorized"):
        read_context_source(ctx, ReadContextSource(source_id="out_unknown", **params))
    ctx.scratch["context_sources"]["out_alias"] = ref.model_dump()
    with pytest.raises(ToolError, match="identity"):
        read_context_source(ctx, ReadContextSource(source_id="out_alias", **params))
    with monkeypatch.context() as other:
        other.setattr(ctx, "run_id", "different")
        with pytest.raises(ToolError, match="identity"):
            _read(ctx, ref, **params)
    path.write_bytes(b"wrong")
    with pytest.raises(ToolError, match="corrupted"):
        _read(ctx, ref, **params)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_line": 0},
        {"start_line": 5, "end_line": 2},
        {"query": ""},
        {"query": "a\nb"},
        {"query": "x", "offset": 5},
        {"query": "x", "context_lines": -1},
        {"query": "x", "max_matches": 0},
        {"context_lines": 2},
    ],
)
def test_invalid_read_options(kwargs):
    with pytest.raises(ValidationError):
        ReadContextSource(source_id="out_id", **kwargs)
