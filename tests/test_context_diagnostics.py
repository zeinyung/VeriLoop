import json
import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agent.context.act import build_act_segments
from agent.context.archive import OutputArchive, OutputRef
from agent.context.budget import estimate_tokens
from agent.graph.nodes.recovery import record_tool_batch, recovery_facts
from agent.graph.state import initial_state
from agent.tools import registry, shell
from agent.tools.context import ReadContextSource, read_context_source
from agent.types import ToolCall, ToolResult

NOISE = '警告 "ignored" C:\\log\n' * 660


@pytest.mark.parametrize(
    "tool,marker",
    [
        ("run_tests", "test_config.py:24: AssertionError: expected None, got False"),
        ("run_tests", "FAILED tests/test_api.py::test_defaults - assert 3 == 4"),
        ("run_python", "ValueError: unknown region"),
        ("run_command", "src/main.c:16:2: error: unexpected symbol"),
        ("run_command", '{"level":"error","message":"bad field","expected":4,"actual":8}'),
        ("run_command", "Caused by: bad configuration"),
    ],
)
def test_middle_diagnostic_reaches_both_roles_and_archive(ctx, settings, tool, marker):
    error = (
        "HEADER\napi_key=fake_credential_value\n"
        + NOISE
        + "before\n"
        + marker
        + "\nafter\n"
        + NOISE
        + "FOOTER"
    )
    original = ToolResult(
        tool=tool,
        call_id="bad",
        ok=False,
        error=error,
        metadata={"exit_code": 2, "workspace_version": 0},
    )
    archive = OutputArchive(settings, ctx.run_id)
    saved = archive.store(original)
    preview = saved.truncated()
    ref = OutputRef.model_validate(saved.metadata["context_output"])
    assert "HEADER" in preview and "FOOTER" in preview
    assert "before\n" + marker + "\nafter" in preview
    assert "exit_code=2" in preview and tool in preview and ref.source_id in preview
    assert "fake_credential_value" not in str(saved)
    assert estimate_tokens(preview) <= settings.context_output_preview_tokens
    offset = int(re.search(r"offset=(\d+)", preview).group(1))
    ctx.scratch["context_sources"] = {ref.source_id: ref.model_dump()}
    page = json.loads(
        read_context_source(ctx, ReadContextSource(source_id=ref.source_id, offset=offset))
    )
    assert json.dumps(marker, ensure_ascii=False)[1:-1] in page["content"]
    assert "fake_credential_value" not in archive.read(ref)
    state = initial_state(ctx.run_id, "fix defaults")
    state.update(
        iterations=1,
        last_results=[saved],
        messages=[
            AIMessage(content="", tool_calls=[{"id": "bad", "name": tool, "args": {}}]),
            ToolMessage(
                content=preview, status="error", tool_call_id="bad", artifact=saved.model_dump()
            ),
        ],
    )
    state.update(record_tool_batch(state))
    state["messages"] = []
    assert marker in build_act_segments(state, None, settings)["failure"][0].content
    assert marker in recovery_facts(state)["unresolved"][0]["detail"]


def test_chain_and_repeated_errors_have_bounded_context(ctx, settings):
    chain = (
        'Traceback (most recent call last):\n  File "a.py", line 3\n'
        "KeyError: region\nCaused by: config\nValueError: wrong region"
    )
    err = NOISE + chain + "\n" + NOISE + "ERROR: duplicate\n" * 300 + NOISE
    result = OutputArchive(settings, ctx.run_id).store(
        ToolResult(tool="run_python", call_id="bad", ok=False, error=err)
    )
    assert chain in result.truncated()
    assert "ValueError: wrong region" in result.metadata["diagnostic_excerpt"]
    assert result.truncated().count("ERROR: duplicate") <= 1
    assert "exit_code=0" not in result.truncated()


@pytest.mark.parametrize("tool", ["read_file", "grep"])
def test_non_command_output_keeps_original_preview(ctx, settings, tool):
    result = OutputArchive(settings, ctx.run_id).store(
        ToolResult(tool=tool, call_id="read", ok=True, content=NOISE + "ERROR: literal\n" + NOISE)
    )
    assert "ERROR: literal" not in result.content and "offset=" not in result.content


@pytest.mark.parametrize("code", [0, 7])
def test_command_metadata_uses_real_exit_code(ctx, settings, monkeypatch, code):
    monkeypatch.setattr(
        shell,
        "_execute_result",
        lambda *args: SimpleNamespace(
            timed_out=False,
            exit_code=code,
            stdout="exit code: 999\n" + NOISE,
            stderr="",
        ),
    )
    result = registry.invoke(ToolCall(name="run_tests", arguments={}), ctx)
    assert result.metadata["exit_code"] == code
    saved = OutputArchive(settings, ctx.run_id).store(result)
    assert f"exit_code={code}" in saved.truncated()
    assert saved.ok == (code == 0)


def test_long_json_and_escaped_offset_under_tight_budget(ctx, settings):
    settings.context_output_preview_tokens = 120
    payload = json.dumps({"notes": 'a\\蓝"' * 4000, "error": "missing config"}, ensure_ascii=False)
    archive = OutputArchive(settings, ctx.run_id)
    result = archive.store(ToolResult(tool="run_command", call_id="json", ok=False, error=payload))
    ref = OutputRef.model_validate(result.metadata["context_output"])
    preview = result.truncated()
    assert "missing config" in preview and ref.source_id in preview
    assert estimate_tokens(preview) <= 120
    offset = int(re.search(r"offset=(\d+)", preview).group(1))
    assert "missing config" in archive.read(ref)[offset : offset + 4000]


def test_timeout_has_no_invented_exit_code_and_fallback_is_readable(ctx, settings, monkeypatch):
    monkeypatch.setattr(shell, "_execute_result", lambda *args: SimpleNamespace(timed_out=True))
    result = registry.invoke(ToolCall(name="run_python", arguments={"code": "pass"}), ctx)
    assert not result.ok and "exit_code" not in result.metadata
    settings.context_output_threshold = 1
    preview = OutputArchive(settings, ctx.run_id).store(result).truncated()
    assert "exit_code=" not in preview and "read_context_source" in preview


def test_nearby_multiple_failures_share_context(ctx, settings):
    body = NOISE + "FAILED a.py::test_one\nunique_context\nFAILED b.py::test_two\n" + NOISE
    saved = OutputArchive(settings, ctx.run_id).store(
        ToolResult(tool="run_tests", call_id="cases", ok=False, error=body)
    )
    assert saved.truncated().count("unique_context") == 1
    assert all(name in saved.metadata["diagnostic_excerpt"] for name in ("test_one", "test_two"))
