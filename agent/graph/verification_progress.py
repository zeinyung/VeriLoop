"""Stable diagnostic fingerprints and graph progress transitions."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING

from agent.graph.verification_types import ProgressSignal, VerificationKind, VerificationResult
from agent.types import Observation, ToolResult

if TYPE_CHECKING:
    from agent.graph.state import AgentState


_TIMESTAMP_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|\d{2}:\d{2}:\d{2}(?:\.\d+)?)\b"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-"
    r"[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}\b"
)
_ADDRESS_RE = re.compile(r"\b0x[0-9a-fA-F]{6,}\b")
_RANDOM_HEX_RE = re.compile(r"\b[0-9a-fA-F]{8,}\b")
_PID_RE = re.compile(r"\b(?:pid|process)\s*(?:=|:)?\s*\d+\b", re.IGNORECASE)
_DURATION_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ms|msec|milliseconds?|s|sec|seconds?)\b",
    re.IGNORECASE,
)
_WINDOWS_PATH_RE = re.compile(r"(?i)(?<![\w])(?:[A-Z]:\\[^\r\n\t\"']+)")
_POSIX_PATH_RE = re.compile(r"(?<![\w])/(?:[^/\s:\"']+/)+[^/\s:\"']+")
_EXCEPTION_RE = re.compile(r"\b([A-Za-z_][\w.]*(?:Error|Exception|Failure))\b")
_PYTHON_FRAME_RE = re.compile(r"File\s+[\"']([^\"']+)[\"'],\s+line\s+(\d+)")
_PYTEST_FRAME_RE = re.compile(r"(?m)(?:^|\s)([\w./\\-]+\.py):(\d+)(?::|\s|$)")


def _stable_fragment(text: str) -> str:
    """移除不稳定值；结构化字段在调用此函数前单独提取。"""
    value = _TIMESTAMP_RE.sub("<timestamp>", text)
    value = _UUID_RE.sub("<uuid>", value)
    value = _ADDRESS_RE.sub("<address>", value)
    value = _RANDOM_HEX_RE.sub("<hex>", value)
    value = _PID_RE.sub("pid=<pid>", value)
    value = _DURATION_RE.sub("<duration>", value)
    value = _WINDOWS_PATH_RE.sub("<path>", value)
    value = _POSIX_PATH_RE.sub("<path>", value)
    return " ".join(value.split())


def _application_frame(text: str) -> str:
    frames = [*_PYTHON_FRAME_RE.findall(text), *_PYTEST_FRAME_RE.findall(text)]
    candidates: list[str] = []
    for path, line in frames:
        normalized = path.replace("\\", "/")
        lowered = normalized.lower()
        if any(part in lowered for part in ("/site-packages/", "/_pytest/", "/python")):
            continue
        filename = normalized.rsplit("/", 1)[-1]
        if filename:
            candidates.append(f"{filename}:{line}")
    return candidates[-1] if candidates else ""


def _failure_components(text: str, failed_tests: list[str]) -> dict[str, object]:
    exceptions = _EXCEPTION_RE.findall(text)
    assertion = ""
    for line in reversed(text.splitlines()):
        if re.search(r"(?:^|\s)(?:E\s+)?(?:assert\b|AssertionError\b)", line):
            assertion = _stable_fragment(line)[:120]
            break
    components: dict[str, object] = {
        "exception": exceptions[-1] if exceptions else "",
        "failed_tests": sorted(dict.fromkeys(failed_tests)),
        "frame": _application_frame(text),
        "assertion": assertion,
    }
    if not any(components.values()):
        stable_lines = [_stable_fragment(line) for line in text.splitlines() if line.strip()]
        components["detail"] = (stable_lines[-1] if stable_lines else "unknown failure")[:120]
    return components


def normalize_failure_signature(text: str, *, failed_tests: list[str] | None = None) -> str:
    """将失败输出压缩为稳定事实后取摘要，避免路径/时间等噪声拆散同一错误。"""
    components = _failure_components(text, failed_tests or [])
    payload = json.dumps(components, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def diagnostic_signature(text: str) -> str:
    """只把带异常类型或应用定位的内容视为诊断，普通 ls/cat 输出不算。"""
    components = _failure_components(text, [])
    if not components.get("exception") and not components.get("frame"):
        return ""
    payload = json.dumps(components, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def progress_from_observation(
    state: AgentState,
    observation: Observation,
    results: list[ToolResult],
) -> AgentState:
    """用本轮真实 Observer/工具事实产生新信号；每次调用都从空信号开始。"""
    from agent.graph.state import AgentState

    diagnostics = list(state.get("diagnostic_signatures", []))
    known = set(diagnostics)
    new_diagnostic = False
    read_only_progress = False
    for result in results:
        text = result.content if result.ok else (result.error or "")
        signature = result.metadata.get("diagnostic_signature") or diagnostic_signature(text)
        if not signature or signature in known:
            continue
        known.add(signature)
        diagnostics.append(signature)
        new_diagnostic = True
        if result.ok and result.metadata.get("mutating") is False:
            read_only_progress = True
    return AgentState(
        progress=ProgressSignal(
            new_diagnostic_evidence=new_diagnostic,
            completed_step=observation.step_satisfied and all(result.ok for result in results),
            read_only_progress=read_only_progress,
        ),
        diagnostic_signatures=diagnostics,
    )
def progress_from_gate(
    state: AgentState,
    *,
    evidence: list[VerificationResult],
    workspace_version: int,
    workspace_digest: str,
    results: list[ToolResult],
) -> AgentState:
    """合并 gate 新证据、测试集合差分与内容回环；所有游标均只前进一次。"""
    from agent.graph.state import AgentState

    signal = state.get("progress", ProgressSignal()).model_copy(deep=True)
    consumed = list(state.get("progress_evidence_ids", []))
    consumed_set = set(consumed)
    diagnostics = list(state.get("diagnostic_signatures", []))
    diagnostic_set = set(diagnostics)
    snapshots = {
        key: {
            "collected": list(value.get("collected", [])),
            "passed": list(value.get("passed", [])),
        }
        for key, value in state.get("progress_test_snapshots", {}).items()
    }
    for item in evidence:
        if item.id in consumed_set:
            continue
        consumed_set.add(item.id)
        consumed.append(item.id)
        if item.failure_signature:
            if item.failure_signature in diagnostic_set:
                if item.status == "failed":
                    signal.repeated_failure_signature = True
            else:
                diagnostic_set.add(item.failure_signature)
                diagnostics.append(item.failure_signature)
                signal.new_diagnostic_evidence = True
        if item.kind is not VerificationKind.TESTS or not item.collected_tests:
            continue
        collected = sorted(dict.fromkeys(item.collected_tests))
        passed = sorted(dict.fromkeys(item.passed_tests))
        previous = snapshots.get(item.check_id)
        if previous is not None and previous["collected"] == collected:
            signal.newly_passing_tests += len(set(passed) - set(previous["passed"]))
        snapshots[item.check_id] = {"collected": collected, "passed": passed}

    history = list(state.get("digest_history", []))
    appended_digest = bool(workspace_digest and (not history or history[-1] != workspace_digest))
    if appended_digest:
        history.append(workspace_digest)
    signal.oscillating_changes = bool(
        appended_digest
        and signal.newly_passing_tests == 0
        and len(history) >= 3
        and history[-3]
        and history[-3] == history[-1]
        and history[-3] != history[-2]
    )

    iteration = state.get("iterations", 0)
    fresh_round = iteration > state.get("progress_round", 0)
    observation = state.get("last_observation")
    step_id = observation.step_id if observation is not None else None
    same_step = step_id == state.get("progress_step_id")
    changed = workspace_version > state.get("workspace_version", 0)
    previous_change = state.get("files_changed_since_step", False) if same_step else False
    files_changed = previous_change or changed
    positive = bool(
        signal.new_diagnostic_evidence
        or signal.completed_step
        or signal.newly_passing_tests > 0
        or signal.read_only_progress
    )
    return AgentState(
        progress=signal,
        progress_evidence_ids=consumed,
        diagnostic_signatures=diagnostics,
        progress_test_snapshots=snapshots,
        digest_history=history,
        progress_round=iteration if fresh_round else state.get("progress_round", 0),
        progress_step_id=step_id,
        files_changed_since_step=files_changed,
        step_progress_version=state.get("step_progress_version", 0) + int(fresh_round and positive),
        last_success_tool_seq=state.get("last_success_tool_seq", 0)
        + (sum(1 for result in results if result.ok) if fresh_round else 0),
    )
