"""Strict role-specific fixtures and paired strategy reporting."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent import prompts
from agent.llm.base import LLMResponse
from agent.types import ToolCall

if TYPE_CHECKING:
    from evals.runner import Report


class RoleClient:
    """Share actions across strategies. Never borrow a response from a different role."""

    def __init__(self, task: dict[str, Any], strategy: str):
        actions = task["actions"]
        tools = [] if task.get("deny_approval") else [a for a in actions if "tool" in a]
        planned = strategy != "react"
        if strategy == "auto":
            planned = task.get("auto_strategy", "react") == "plan_execute"
        plan = {"steps": [{"description": "Resolve the task using tool evidence"}]}
        observe = {"summary": "Recorded tool result", "step_satisfied": True, "verdict": "continue"}
        self.roles = {
            "act": [
                LLMResponse(tool_calls=[ToolCall(name=a["tool"], arguments=a.get("args", {}))])
                if "tool" in a
                else LLMResponse(text=a["text"])
                for a in actions
            ],
            "plan": [plan] if planned else [],
            "replan": list(task.get("revisions", [])),
            "observation": [observe] * len(tools) if strategy == "legacy" else [],
            "recovery_decision": [
                {"decision": d, "reason": "Use observed evidence"}
                for d in task.get("decisions", [])
            ],
            "checklist_review": list(task.get("reviews", [])),
            "summary": [LLMResponse(text="Finished")] if task.get("expect_summary", True) else [],
        }
        self.error = ""

    def _next(self, role: str) -> LLMResponse:
        if not self.roles.get(role):
            self.error = f"unexpected model call: {role}"
            raise ValueError(self.error)
        item = self.roles[role].pop(0)
        return item if isinstance(item, LLMResponse) else LLMResponse(text=json.dumps(item))

    def complete(self, *, system: str, tools=None, **kwargs) -> LLMResponse:
        if tools:
            return self._next("act")
        return self._next("summary" if system == prompts.SUMMARISER else "unknown")

    def complete_structured(self, *, schema_name: str, system: str, **kwargs) -> LLMResponse:
        if schema_name == "plan" and system == prompts.REPLANNER:
            return self._next("replan")
        return self._next(schema_name)

    def verify(self) -> None:
        if self.error:
            raise ValueError(self.error)
        unused = {role: len(queue) for role, queue in self.roles.items() if queue}
        if unused:
            raise ValueError(f"unused model responses: {unused}")


def phase_costs(report: Report) -> dict[str, dict[str, Any]]:
    phases: dict[str, dict[str, Any]] = {}
    for item in report.outcomes:
        for call in item.facts.calls:
            totals = phases.setdefault(call["phase"], {"requests": 0})
            totals["requests"] += 1
            for key in ("input_tokens", "output_tokens", "cache_read_tokens", "usd", "duration_ms"):
                amount = call.get(key)
                if report.model != "scripted" and amount is not None:
                    totals[key] = totals.get(key, 0) + amount
    return phases


def write_comparison(reports: list[Report], directory: Path, suite: Path) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, check=False)
    data = {
        "dirty": bool(status.stdout) if status.returncode == 0 else None,
        "suite_sha256": hashlib.sha256(suite.read_bytes()).hexdigest(),
        "reports": [dict(report.as_dict(), phase_costs=phase_costs(report)) for report in reports],
    }
    lines = [
        "# Strategy comparison",
        f"Commit {reports[0].commit}, dirty {data['dirty']}, model {reports[0].model}",
        f"Suite SHA256 {data['suite_sha256']}",
        "Scripted runs measure control flow only. Legacy includes the step cursor and Observer.",
        "",
        "| Strategy | Pass | External | False success | Plan | Act | Observe | Judge | Replan |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for report in reports:
        calls = Counter(call["phase"] for item in report.outcomes for call in item.facts.calls)
        lines.append(
            f"| {report.strategy} | {report.completion_rate} | {report.external_resolved_rate} "
            f"| {report.false_success_rate} | {calls['plan']} | {calls['act']} | {calls['observe']}"
            f" | {calls['recovery_judge']} | {calls['replan']} |"
        )
    for report in reports:
        lines.extend(
            [
                "",
                f"## {report.strategy}",
                "Scripted costs and provider usage are unavailable."
                if report.model == "scripted"
                else "Model totals are based on returned usage.",
                "",
                "| Phase | Calls | Input | Output | Cached | USD | ms |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for name, costs in phase_costs(report).items():
            values = [
                str(costs.get(k, "—"))
                for k in (
                    "requests",
                    "input_tokens",
                    "output_tokens",
                    "cache_read_tokens",
                    "usd",
                    "duration_ms",
                )
            ]
            lines.append(f"| {name} | " + " | ".join(values) + " |")
        lines.extend(["", report.as_markdown()])
    (directory / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    (directory / "comparison.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("\n".join(lines[: 7 + len(reports)]))
    print(f"report: {directory / 'comparison.md'}")
