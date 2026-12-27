"""Synthetic credentials through the same tool, persistence and model paths."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.context.archive import OutputArchive, OutputRef
from agent.graph.nodes import Deps, Nodes
from agent.graph.state import AgentState, initial_state
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus, EventType
from agent.observability.tracing import TraceWriter, redact, redact_text
from agent.redaction import sanitize_output
from agent.tools import registry, shell
from agent.tools.context import ReadContextSource, read_context_source
from agent.types import ToolResult

BODY = (
    "access_token=Q10_AT\nDB_PASSWORD=Q10_DB\nhttps://demo:Q10_URL@example.invalid/\n"
    "-----BEGIN PRIVATE KEY-----\nQ10_PEM\n-----END PRIVATE KEY-----\n"
    "password=Q10_CTRL\nValueError: missing region\n"
)


@pytest.mark.parametrize("clean", [sanitize_output, redact])
def test_structured_credentials_and_known_metrics(clean):
    fields = {
        "access_token": "Q10_AT",
        "DB_PASSWORD": "Q10_DB",
        "api.key": "Q10_KEY",
        "tool": "password=Q10_CTRL",
        "nested": [{"Authorization": "Q10_AUTH"}],
        "token_count": 42,
        "input_tokens": 12,
        "md5": "b" * 32,
        "git_sha": "c" * 40,
        "workspace_digest": "d" * 64,
        "example": "sk-test",
    }
    result = clean(fields)
    assert "Q10_" not in str(result)
    for key in ("token_count", "input_tokens", "md5", "git_sha", "workspace_digest", "example"):
        assert result[key] == fields[key]
    assert clean(result) == result
    assert clean({"token_count": "Q10_AT", "password": "sk-test"}) == {
        "token_count": "[REDACTED]",
        "password": "[REDACTED]",
    }
    assert clean({"git_sha": "b" * 64, "unlabelled": "a" * 40}) == {
        "git_sha": "[REDACTED]",
        "unlabelled": "[REDACTED]",
    }


@pytest.mark.parametrize(
    "value",
    [
        BODY,
        '{"access_token":"Q10_one \\"word\\" Q10_two","ok":true}',
        "1| -----BEGIN RSA PRIVATE KEY-----\n2| Q10_body\n3| -----END RSA PRIVATE KEY-----",
        "-----BEGIN OPENSSH PRIVATE KEY-----\nQ10_partial",
        "Authorization: Basic Q10_AUTH\n",
        "postgresql://app:Q10_db@localhost/db",
        "api_key=sk-test",
        "api.key=Q10_KEY",
    ],
)
def test_free_text_redaction_is_stable(value):
    safe = redact_text(value)
    assert "Q10_" not in safe and "[REDACTED]" in safe
    assert redact_text(safe) == safe


def test_labelled_text_preserves_only_expected_hash_formats():
    fields = f"md5={'a' * 32} git_sha={'b' * 40} token_count=42 example=sk-test"
    assert redact_text(fields) == fields
    assert "a" * 32 not in redact_text("password=" + "a" * 32)
    assert "a" * 40 not in redact_text("md5=" + "a" * 40)
    assert "b" * 40 not in redact_text("secret_git_sha=" + "b" * 40)
    assert "c" * 40 not in redact_text("c" * 40)


def test_old_archive_is_filtered_before_paging_without_rewriting(ctx, settings, monkeypatch):
    archive = OutputArchive(settings, ctx.run_id)
    original = ToolResult(tool="run_python", call_id="old", ok=True, content=BODY)
    with monkeypatch.context() as legacy:
        legacy.setattr("agent.context.archive.sanitize_output", lambda data: data)
        saved = archive.store(original, force=True)
    ref = OutputRef.model_validate(saved.metadata["context_output"])
    path = archive.root / ref.key
    before = path.read_bytes()
    assert b"Q10_AT" in before
    ctx.scratch["context_sources"] = {ref.source_id: ref.model_dump()}
    start = before.index(b"Q10_AT")
    page = read_context_source(ctx, ReadContextSource(source_id=ref.source_id, offset=start))
    assert "Q10_" not in json.loads(page)["content"]
    assert "Q10_" not in archive.hydrate(saved).content
    assert "Q10_" not in archive.store(saved).content
    assert path.read_bytes() == before


@pytest.mark.parametrize("mode", ["inline", "archived", "disabled"])
def test_tool_result_sinks(ctx, settings, monkeypatch, tmp_path, mode):
    settings.context_output_threshold = 4000 if mode == "inline" else 60
    settings.context_archive_enabled = mode != "disabled"
    llm = ScriptedClient(queue=[])
    bus = EventBus(ctx.run_id)
    nodes = Nodes(
        Deps(
            settings=settings,
            ctx=ctx,
            registry=registry,
            bus=bus,
            llm=llm,
            tool_names=["run_python", "read_context_source"],
        )
    )
    state = initial_state(ctx.run_id, "inspect")
    call = {"name": "run_python", "args": {"code": "pass"}, "id": "c1"}
    state["messages"] = [AIMessage(content="", tool_calls=[call])]
    execution = SimpleNamespace(exit_code=0, stdout=BODY, stderr="", timed_out=False)
    monkeypatch.setattr(shell, "_execute_result", lambda *args, **kwargs: execution)
    with TraceWriter(ctx.run_id, settings.trace_dir) as trace:
        trace.attach(bus)
        update = nodes.tools(state)
    graph = StateGraph(AgentState)
    graph.add_node("save", lambda _: update)
    graph.set_entry_point("save")
    graph.add_edge("save", END)
    config = {"configurable": {"thread_id": ctx.run_id}}
    with closing(sqlite3.connect(tmp_path / "cp.db", check_same_thread=False)) as db:
        compiled = graph.compile(checkpointer=SqliteSaver(db))
        compiled.invoke(state, config, durability="sync")
        restored = compiled.get_state(config).values
    result = restored["last_results"][0]
    assert result.ok and bool(result.metadata.get("context_output")) == (mode == "archived")
    nodes.act(restored)
    preview = next(e.data["preview"] for e in bus.history() if e.type == EventType.TOOL_RESULT)
    outputs = [
        restored,
        restored["messages"][-1].artifact,
        nodes.tools._intent_path().read_text(encoding="utf-8"),
        [m.content for m in llm.calls[-1]["messages"]],
        trace.path.read_text(encoding="utf-8"),
        preview,
    ]
    if mode == "archived":
        ref = OutputRef.model_validate(result.metadata["context_output"])
        ctx.scratch["context_sources"] = restored["context_sources"]
        outputs.append(OutputArchive(settings, ctx.run_id).read(ref))
        page = read_context_source(ctx, ReadContextSource(source_id=ref.source_id))
        outputs.append(json.loads(page)["content"])
    for output in outputs:
        assert "Q10_" not in str(output)
        assert "ValueError: missing region" in str(output)


@pytest.mark.parametrize("force", [True, False])
def test_preserve_identity_and_redact_metadata_and_diagnostics(ctx, settings, force):
    archive = OutputArchive(settings, ctx.run_id)
    original = ToolResult(
        tool="run_tests",
        call_id="a" * 32,
        ok=False,
        error=BODY,
        metadata={
            "access_token": "Q10_meta",
            "read_fingerprint": "b" * 64,
            "source_file_digest": "c" * 64,
            "workspace_before": "d" * 64,
        },
    )
    saved = archive.store(original, force=force)
    assert "Q10_" not in str(saved)
    assert "Q10_meta" in str(original)
    assert "ValueError: missing region" in saved.error
    assert saved.call_id == original.call_id
    for key in ("read_fingerprint", "source_file_digest", "workspace_before"):
        assert saved.metadata[key] == original.metadata[key]
    assert archive.store(saved) == saved
    assert "Q10_" not in str(archive.hydrate(saved))
