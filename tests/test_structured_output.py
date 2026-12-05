"""Responses API Schema 请求、一次修复重试与本地严格校验。"""

import json

import httpx
import pytest
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from agent import prompts
from agent.context.budget import ContextBudget
from agent.llm.base import LLMResponse
from agent.llm.deepseek_client import DeepSeekClient
from agent.llm.scripted import ScriptedClient
from agent.llm.structured import ObservationOutput, PlanOutput
from agent.loop import Agent
from agent.observability.events import EventBus, EventType
from agent.types import RunStatus, ToolCall, Usage


@pytest.fixture(autouse=True)
def offline_protocol_counter(settings):
    settings.context_counting = "approximate"


def _plan(description: str) -> LLMResponse:
    return LLMResponse(
        text=json.dumps({"assumptions": [], "steps": [{"description": description}]}),
        usage=Usage(requests=1),
    )


def _tool(name: str, **arguments: str) -> LLMResponse:
    return LLMResponse(
        tool_calls=[ToolCall(name=name, arguments=arguments)],
        stop_reason="tool_use",
        usage=Usage(requests=1),
    )


def _observation() -> LLMResponse:
    return LLMResponse(
        text=json.dumps({"summary": "checked", "step_satisfied": True, "verdict": "finish"}),
        usage=Usage(requests=1),
    )


def test_invalid_plan_is_repaired_once_and_execution_continues(settings, tmp_path):
    llm = ScriptedClient(
        queue=[
            LLMResponse(text="not json", usage=Usage(requests=1)),
            _plan("write the file"),
            _tool("write_file", path="answer.py", content="answer = 42\n"),
            _observation(),
            LLMResponse(text="created answer.py", usage=Usage(requests=1)),
        ]
    )
    bus = EventBus()

    result = Agent(settings=settings, llm=llm, retriever=None).run(
        "write the answer", workspace=tmp_path / "ws", bus=bus
    )

    assert result.status is RunStatus.FAILED
    assert (tmp_path / "ws" / "answer.py").read_text(encoding="utf-8") == "answer = 42\n"
    plan_calls = [call for call in llm.calls if call.get("schema_name") == "plan"]
    assert len(plan_calls) == 2
    assert "Validation errors" in plan_calls[1]["messages"][-1].content
    invalid = [e for e in bus.history() if e.type is EventType.STRUCTURED_OUTPUT_INVALID]
    assert len(invalid) == 1
    assert "response" not in invalid[0].data


def test_deepseek_responses_request_carries_pydantic_schema_and_usage(settings):
    settings.deepseek_api_key = "test-key"
    schema = PlanOutput.model_json_schema()

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url.path == "/responses"
        assert request.headers["authorization"] == "Bearer test-key"
        assert payload["instructions"] == "plan system"
        assert payload["input"] == [{"role": "user", "content": "make a plan"}]
        assert payload["text"]["format"] == {
            "type": "json_schema",
            "name": "plan",
            "schema": schema,
        }
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "model": settings.model,
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"steps":[{"description":"inspect"}]}',
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 10,
                    "input_tokens_details": {"cached_tokens": 4},
                    "output_tokens": 5,
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as transport:
        response = DeepSeekClient(settings, responses_client=transport).complete_structured(
            system="plan system",
            messages=[HumanMessage(content="make a plan")],
            schema_name="plan",
            schema=schema,
        )

    assert PlanOutput.model_validate_json(response.text).steps[0].description == "inspect"
    assert response.usage.input_tokens == 6
    assert response.usage.output_tokens == 5
    assert response.usage.cache_read_tokens == 4
    assert response.usage.requests == 1
    assert response.usage.usd > 0


def test_local_validation_is_strict_and_schema_counts_against_context_budget():
    with pytest.raises(ValidationError):
        ObservationOutput.model_validate(
            {"summary": "checked", "step_satisfied": "true", "verdict": "finish"}
        )

    budget = ContextBudget(window=8_000, output_reserve=1_000, safety=100)
    messages = [HumanMessage(content="make a plan")]
    _, plain = budget.fit(messages, system="planner")
    _, structured = budget.fit(
        messages,
        system="planner",
        response_schema=PlanOutput.model_json_schema(),
    )
    assert structured.system_tokens > plain.system_tokens
    assert structured.available < plain.available


def test_plan_schema_matches_prompt_step_bounds():
    steps = PlanOutput.model_json_schema()["properties"]["steps"]

    assert steps["minItems"] == 1
    assert steps["maxItems"] == 8
    assert "Between 1 and 8 steps" in prompts.PLANNER
