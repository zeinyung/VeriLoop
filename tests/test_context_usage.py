from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent.context.usage import UsageLedger
from agent.errors import ConfigError
from agent.graph.nodes.common import Deps, ModelNode
from agent.llm.base import LLMResponse
from agent.llm.deepseek_client import DeepSeekClient, _is_context_overflow
from agent.llm.scripted import ScriptedClient
from agent.observability.events import EventBus, EventType
from agent.observability.metrics import RunMetrics
from agent.tools import registry
from agent.types import Usage


def test_usage_capacity_includes_cached_input_and_summary_cost(ctx, settings):
    response = LLMResponse(
        text="report",
        usage=Usage(input_tokens=20, cache_read_tokens=80, output_tokens=3, requests=1, usd=0.001),
        context_measure={
            "counted_input": 90,
            "rough_input": 60,
            "protocol": "chat",
            "counter_version": "fake",
            "counting_mode": "official",
        },
    )
    bus = EventBus(ctx.run_id)
    metrics = RunMetrics(ctx.run_id)
    metrics.attach(bus)
    node = ModelNode(
        Deps(
            settings=settings,
            llm=ScriptedClient(queue=[response]),
            registry=registry,
            ctx=ctx,
            bus=bus,
        )
    )
    node._call(system="system", user="task", label="context_compaction")
    usage_event = next(e for e in bus.history() if e.type is EventType.CONTEXT_USAGE)
    assert usage_event.data["actual_input"] == 100
    assert usage_event.data["delta"] == 10
    assert metrics.snapshot()["context_underestimate_max"] == 10
    assert metrics.snapshot()["phase_usd"]["context_compaction"] == 0.001
    assert metrics.input_tokens + metrics.cache_read_tokens == 100


def test_count_cache_is_invalidated_by_request_or_schema_change(settings, monkeypatch):
    import agent.context.tokenizer as tokenizer

    seen = []

    def count(payload):
        seen.append(payload)
        return 100

    monkeypatch.setattr(
        tokenizer, "official_counter", lambda path: SimpleNamespace(count=count, version="fake")
    )
    client = DeepSeekClient(settings)

    class Chat:
        def invoke(self, messages):
            return AIMessage(content="OK")

    monkeypatch.setattr(client, "_model", lambda *args: Chat())
    first = client.complete(system="system", messages=[HumanMessage(content="hello")])
    second = client.complete(system="system", messages=[HumanMessage(content="hello")])
    client.complete(system="changed", messages=[HumanMessage(content="hello")])
    assert len(seen) == 2
    assert not first.context_measure["counter_cache_hit"]
    assert second.context_measure["counter_cache_hit"]
    assert first.context_measure["request_digest"] == second.context_measure["request_digest"]
    one = {
        "model": settings.model,
        "instructions": "system",
        "input": [],
        "max_output_tokens": 10,
        "reasoning": {"effort": "none"},
        "text": {"format": {"schema": {"type": "object"}}},
    }
    client._verify_context(one)
    two = {**one, "text": {"format": {"schema": {"type": "array"}}}}
    client._verify_context(two)
    assert len(seen) == 4


def test_provider_overflow_uses_explicit_code_not_error_prose():
    request = httpx.Request("POST", "https://example.test/responses")

    def error(code):
        response = httpx.Response(400, request=request, json={"error": {"code": code}})
        return httpx.HTTPStatusError("context window prose", request=request, response=response)

    assert _is_context_overflow(error("context_length_exceeded"))
    assert not _is_context_overflow(error("invalid_api_key"))
    assert not _is_context_overflow(ValueError("context length exceeded"))


def test_custom_transport_does_not_bypass_final_capacity(settings):
    from unittest.mock import Mock

    from agent.errors import ContextBudgetError

    settings.context_counting = "approximate"
    settings.context_window = 4000
    settings.max_tokens = 256
    transport = Mock()
    client = DeepSeekClient(settings, client=transport)
    with pytest.raises(ContextBudgetError):
        client.complete(system="system", messages=[HumanMessage(content="x" * 20000)])
    transport.invoke.assert_not_called()


def test_usage_receipts_reconcile_only_uncheckpointed_calls(tmp_path):
    ledger = UsageLedger(tmp_path, "billing", Usage())
    ledger.record("act", Usage(requests=1, usd=0.01))
    ledger.record("context_compaction", Usage(requests=1, usd=0.03), "attempt")
    restored = UsageLedger(tmp_path, "billing", Usage())
    # The checkpoint also contains a different subsystem's $0.005 charge.
    reconciled = restored.reconcile(Usage(requests=2, usd=0.015), 1)
    assert reconciled.usd == 0.045
    assert reconciled.requests == 3
    assert "attempt" in restored.compaction_attempts
    with ledger.path.open("a", encoding="utf-8") as stream:
        stream.write('{"usage":')
    with pytest.raises(ConfigError, match="reconcile"):
        UsageLedger(tmp_path, "billing", Usage())


def test_resume_accounts_for_receipt_before_resuming_tool_approval(settings, tmp_path):
    import json

    from agent.loop import Agent
    from agent.types import RunStatus, ToolCall
    from server.app import list_approvals

    settings.usd_budget = 0.005
    llm = ScriptedClient(
        queue=[
            LLMResponse(
                text=json.dumps({"steps": [{"description": "inspect"}]}),
                usage=Usage(requests=1, usd=0.001),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(name="run_python", arguments={"code": "print(42)", "timeout": 300})
                ],
                usage=Usage(requests=1, usd=0.002),
            ),
        ]
    )
    workspace = tmp_path / "billing-workspace"
    agent = Agent(settings=settings, llm=llm)
    first = agent.run("exercise budget", workspace=workspace)
    assert first.status is RunStatus.ACTING
    assert first.usage.usd == 0.003
    pending = next(a for a in list_approvals(settings) if a["run_id"] == first.run_id)
    ledger = UsageLedger(settings.trace_dir, first.run_id, Usage())
    ledger.record("context_compaction", Usage(requests=1, usd=0.01), "interrupted")
    resumed = agent.run(
        "exercise budget",
        run_id=first.run_id,
        workspace=workspace,
        resume={
            "approved": False,
            "approval_id": pending["id"],
            "expires_at": pending["expires_at"],
        },
    )
    assert resumed.status is RunStatus.ABORTED
    assert resumed.usage.usd == 0.013
    assert len(llm.calls) == 2
