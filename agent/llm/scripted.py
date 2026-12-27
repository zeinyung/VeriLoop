"""真实模型的确定性替代实现。

用于三个场景：单元测试、没有 API Key 的 CI，以及 `aca demo`。用户克隆仓库后
无需支付 token 费用，也能看到仪表盘填充数据。它根据系统提示词声明的角色作答。
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from langchain_core.tools import BaseTool

from agent import prompts
from agent.llm.base import LLMResponse, Message
from agent.types import ToolCall, Usage

Responder = Callable[[str, list[Message]], LLMResponse]


class ScriptedClient:
    """优先返回队列中的响应，队列为空后回退到响应函数。"""

    def __init__(
        self,
        queue: list[LLMResponse] | None = None,
        responder: Responder | None = None,
    ) -> None:
        self.queue = list(queue or [])
        self.responder = responder
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[BaseTool] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        self.calls.append({"system": system, "messages": messages, "tools": tools})
        if self.queue:
            return self.queue.pop(0)
        if self.responder:
            return self.responder(system, messages)
        return LLMResponse(text="", stop_reason="end_turn", usage=Usage(requests=1))

    def complete_structured(
        self,
        *,
        system: str,
        messages: list[Message],
        schema_name: str,
        schema: dict[str, Any],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        response = self.complete(
            system=system,
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self.calls[-1].update(schema_name=schema_name, schema=schema)
        return response

    # -- 预设场景 -----------------------------------------------------------

    @classmethod
    def demo(cls) -> ScriptedClient:
        return cls(responder=_demo_responder())


def _role_of(system: str) -> str:
    head = system[:200].upper()
    if "EXTRACT DURABLE MEMORY CANDIDATES" in head:
        return "memory"
    for role in ("PLANNER", "OBSERVER", "SUMMARISER"):
        if role in head:
            return role.lower()
    return "actor"


def _demo_responder() -> Responder:
    seen: dict[str, int] = defaultdict(int)

    def respond(system: str, messages: list[Message]) -> LLMResponse:
        role = _role_of(system)
        n = seen[role]
        seen[role] += 1
        usage = Usage(input_tokens=900, output_tokens=180, requests=1, usd=0.0)

        if role == "planner":
            plan = {
                "assumptions": ["Working inside an empty scratch workspace."],
                "steps": [
                    {
                        "description": "Inspect the workspace to see what already exists",
                        "rationale": "Never write over files I have not looked at.",
                        "expected_tool": "list_dir",
                    },
                    {
                        "description": "Write the module the task asks for",
                        "rationale": "This is the actual deliverable.",
                        "expected_tool": "write_file",
                    },
                    {
                        "description": "Run the tests and confirm they pass",
                        "rationale": "A change is not done until it is verified.",
                        "expected_tool": "run_python",
                    },
                    {
                        "description": "Submit the verified result",
                        "rationale": "Record the evidence and changed artifact.",
                        "expected_tool": "submit_result",
                    },
                ],
            }
            return LLMResponse(text=json.dumps(plan), usage=usage)

        if role == "observer":
            evidence = ["exit code 0"]
            if system == prompts.CITING_OBSERVER:
                # The demo makes one call per turn. Only copy the current result header.
                header = str(messages[0].content).partition("\nTOOL OUTPUT\n")[2].partition("\n")[0]
                evidence = re.findall(r"\[evidence_id=(E[1-9]\d*)\]$", header)
            body = {
                "summary": "Tool call returned cleanly; the step looks satisfied.",
                "step_satisfied": bool(evidence),
                "verdict": "continue",
                "evidence": evidence,
                "concerns": [],
            }
            return LLMResponse(text=json.dumps(body), usage=usage)

        if role == "summariser":
            return LLMResponse(
                text=(
                    "Created solution.py with a fizzbuzz(n) helper covering the three "
                    "divisibility cases, then executed it with run_python: fizzbuzz(15) "
                    "printed FizzBuzz and the process exited 0. Nothing else in the "
                    "workspace was touched. No test file was added, so this is verified "
                    "by execution rather than by a suite."
                ),
                usage=usage,
            )

        if role == "memory":
            return LLMResponse(text='{"candidates":[]}', usage=usage)

        # 执行者
        script: list[ToolCall] = [
            ToolCall(name="list_dir", arguments={"path": "."}),
            ToolCall(
                name="write_file",
                arguments={
                    "path": "solution.py",
                    "content": (
                        "def fizzbuzz(n: int) -> str:\n"
                        '    if n % 15 == 0:\n        return "FizzBuzz"\n'
                        '    if n % 3 == 0:\n        return "Fizz"\n'
                        '    if n % 5 == 0:\n        return "Buzz"\n'
                        "    return str(n)\n"
                    ),
                },
            ),
            ToolCall(
                name="run_python",
                arguments={"code": "from solution import fizzbuzz; print(fizzbuzz(15))"},
            ),
            ToolCall(
                name="submit_result",
                arguments={
                    "summary": "fizzbuzz(15) printed FizzBuzz, exit code 0.",
                    "artifacts": ["solution.py"],
                    "confidence": 0.9,
                },
            ),
        ]
        if n < len(script):
            call = script[n]
            return LLMResponse(
                text=f"Calling {call.name}.",
                tool_calls=[call],
                stop_reason="tool_use",
                usage=usage,
            )
        return LLMResponse(
            text="Wrote solution.py and verified fizzbuzz(15) returns FizzBuzz.",
            stop_reason="end_turn",
            usage=usage,
        )

    return respond
