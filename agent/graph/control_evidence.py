"""Run-local references for control requests, derived from the retained message history."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import ValidationError

from agent.graph.strategy import CONTROL_TOOLS
from agent.types import ToolResult

if TYPE_CHECKING:
    from agent.graph.state import AgentState


def current(state: AgentState, result: ToolResult) -> bool:
    """文件按目标内容复核，执行结果按工作区版本和摘要复核。"""
    meta = result.metadata
    if result.ok and meta.get("source_path"):
        digest = meta.get("source_file_digest")
        return bool(digest and digest == state.get("workspace_files", {}).get(meta["source_path"]))
    if result.ok and result.tool == "run_tests" and not meta.get("self_test"):
        return False
    return bool(
        meta.get("workspace_digest")
        and meta["workspace_digest"] == state.get("workspace_digest")
        and meta.get("workspace_version") == state.get("workspace_version")
        and (
            result.tool not in ("run_tests", "run_command", "run_python")
            or meta.get("workspace_before") == meta["workspace_digest"]
        )
    )


@dataclass(frozen=True)
class ControlEvidence:
    records: dict[str, ToolResult]
    labels: dict[str, str]
    aliases: dict[str, str | None]

    def resolve(self, reference: str) -> ToolResult | None:
        # Never guess between a short reference and a different literal protocol ID.
        key = self.aliases.get(reference, reference)
        return self.records.get(key) if key else None

    def label_history(self, history: list[BaseMessage]) -> list[BaseMessage]:
        visible = []
        for message in history:
            if isinstance(message, ToolMessage) and isinstance(message.content, str):
                label = self.labels.get(message.tool_call_id)
                if label:
                    message = message.model_copy(
                        update={"content": f"[evidence_id={label}]\n{message.content}"}
                    )
            visible.append(message)
        return visible


def control_evidence(state: AgentState) -> ControlEvidence:
    calls: dict[str, str] = {}
    results: dict[str, ToolResult] = {}
    positions: dict[str, str] = {}
    ambiguous: set[str] = set()
    aliases: dict[str, str | None] = {}
    for message in state.get("messages", []):
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                key = call.get("id")
                if key:
                    if key in calls or key in positions:
                        ambiguous.add(key)
                    calls[key] = call["name"]
        elif isinstance(message, ToolMessage):
            # Count *all* result slots, including invalidated or non-citable ones.
            # Filtering by freshness or a compressed tail must never renumber later evidence.
            key = message.tool_call_id
            if key in positions:
                ambiguous.add(key)
            label = f"E{len(aliases) + 1}"
            aliases[label] = None
            positions[key] = label
            if calls.get(key) in CONTROL_TOOLS or not isinstance(message.artifact, dict):
                continue
            try:
                result = ToolResult.model_validate(message.artifact)
            except ValidationError:
                continue
            if result.call_id == key and calls.get(key) == result.tool:
                results[key] = result

    records = {k: v for k, v in results.items() if k not in ambiguous}
    labels = {}
    for key in records:
        label = positions[key]
        if label != key and (label in calls or label in positions):
            continue
        aliases[label] = key
        labels[key] = label
    return ControlEvidence(records, labels, aliases)
