"""模型适配层的离线契约测试，不发送真实 API 请求。"""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from agent.config import Settings
from agent.errors import LLMError
from agent.llm.base import build_client
from agent.llm.deepseek_client import DeepSeekClient
from agent.llm.pricing import estimate_cost
from agent.llm.scripted import ScriptedClient
from agent.tools.langchain import build_langchain_tools
from agent.tools.registry import registry


@pytest.fixture(autouse=True)
def offline_protocol_counter(settings):
    # This module tests transport contracts without downloading model resources.
    # Official counting has its own pinned-resource integration test.
    settings.context_counting = "approximate"


def test_bind_tools_preserves_message_and_call_ids(settings, ctx):
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "read_file", "args": {"path": "a.py"}, "id": "call_abc", "type": "tool_call"}
        ],
        additional_kwargs={"reasoning_content": "retained provider metadata"},
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 250,
            "total_tokens": 1250,
            "input_token_details": {"cache_read": 600},
        },
    )
    chat = Mock()
    chat.bind_tools.return_value.invoke.return_value = message
    client = DeepSeekClient(settings, client=chat)
    tools = build_langchain_tools(registry, ctx, ["read_file"])
    result = client.complete(system="actor", messages=[HumanMessage(content="read")], tools=tools)

    chat.bind_tools.assert_called_once_with(tools)
    assert result.as_message() is message
    assert result.tool_calls[0].id == "call_abc"
    assert result.tool_calls[0].arguments == {"path": "a.py"}
    assert result.usage.input_tokens == 400
    assert result.usage.cache_read_tokens == 600
    assert result.usage.output_tokens == 250
    assert result.usage.usd == estimate_cost(settings.model, 400, 250, 600)


def test_one_shot_call_does_not_bind_tools(settings):
    chat = Mock()
    chat.invoke.return_value = AIMessage(content="plan")
    result = DeepSeekClient(settings, client=chat).complete(
        system="planner", messages=[HumanMessage(content="plan a task")]
    )
    chat.bind_tools.assert_not_called()
    assert result.text == "plan"


def test_tool_messages_are_passed_back_unchanged(settings):
    response = AIMessage(content="done")
    previous = AIMessage(
        content="",
        tool_calls=[{"name": "read_file", "args": {"path": "a.py"}, "id": "c1"}],
        additional_kwargs={"reasoning_content": "provider data"},
    )
    result = ToolMessage(content="contents", tool_call_id="c1")
    chat = Mock()
    chat.invoke.return_value = response
    DeepSeekClient(settings, client=chat).complete(system="actor", messages=[previous, result])
    sent = chat.invoke.call_args.args[0]
    assert sent[1] is previous
    assert sent[2] is result


def test_provider_error_is_reported_without_exposing_configuration(settings):
    chat = Mock()
    chat.invoke.side_effect = RuntimeError("service unavailable")
    with pytest.raises(LLMError, match="service unavailable"):
        DeepSeekClient(settings, client=chat).complete(system="actor", messages=[])


def test_invalid_tool_arguments_cannot_be_treated_as_completion(settings):
    chat = Mock()
    chat.invoke.return_value = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "read_file",
                "args": "{",
                "id": "broken",
                "error": "invalid JSON",
                "type": "invalid_tool_call",
            }
        ],
    )
    with pytest.raises(LLMError, match="malformed tool arguments"):
        DeepSeekClient(settings, client=chat).complete(system="actor", messages=[])


def test_missing_key_selects_offline_client(settings):
    assert isinstance(build_client(settings), ScriptedClient)


def test_key_selects_deepseek_client():
    settings = Settings(_env_file=None, DEEPSEEK_API_KEY="test-key")
    assert isinstance(build_client(settings), DeepSeekClient)


def test_custom_prices_must_be_configured_together():
    with pytest.raises(ValidationError, match="must be set together"):
        Settings(_env_file=None, DEEPSEEK_API_KEY="", input_price=0.1)


def test_custom_prices_and_cached_tokens_are_counted_once():
    assert estimate_cost("private-model", 400, 250, 600, rates=(1, 2, 0.1)) == 0.00096
