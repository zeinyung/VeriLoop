"""Stable diagnostic fingerprints and graph progress transitions."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import TYPE_CHECKING

from agent.graph.verification_types import ProgressSignal, VerificationKind, VerificationResult
from agent.observability.tracing import redact_text
from agent.types import ToolResult

if TYPE_CHECKING:
    from agent.graph.state import AgentState


FILE_WRITES = frozenset({"write_file", "edit_file", "append_file"})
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


def has_effective_progress(signal: ProgressSignal) -> bool:
    return (
        signal.new_diagnostic_evidence
        or signal.read_only_progress
        or signal.workspace_progress
        or signal.first_self_test_pass
        or signal.newly_passing_tests > 0
    )


def _line_facts(result: ToolResult):
    """The same source line printed by grep and read_file has one identity."""
    path = result.metadata.get("source_path")
    for line in result.content.splitlines()[:512]:
        if result.tool == "read_file" and path:
            match = re.match(r"\s*(\d+)\| (.+)", line)
            if match:
                yield path, match[1], match[2].strip()
        elif result.tool == "grep":
            match = re.match(r"(.+?):(\d+): (.+)", line)
            if match:
                yield match[1], match[2], match[3].strip()


def _related(state: AgentState, path: str) -> bool:
    known = state.get("workspace_files", {})
    if path in known and known[path] != (state.get("initial_workspace_files") or {}).get(path):
        return True
    # A failed lookup (e.g. missing.py) cannot narrow an otherwise open-ended task.
    names = re.findall(r"[\w./-]+\.[a-zA-Z]{1,8}\b", state.get("task", ""))
    if not names:
        return True
    name = os.path.basename(path)
    return any(name == os.path.basename(n) for n in names) or any(
        name in fact["detail"] for fact in state.get("open_failures", {}).values()
    )


def progress_from_tools(state: AgentState, results: list[ToolResult]) -> AgentState:
    """Compute one fresh signal from execution facts before optional model observation."""
    from agent.graph.state import AgentState

    reads = dict.fromkeys(state.get("progress_read_fingerprints", []))
    bounded = state.get("trusted_run", {}).get("progress_version") in (2, 3)
    facts = list(state.get("exploration_facts", []))
    signal = ProgressSignal()
    previous = set(state.get("digest_history", []))
    batch_before = batch_after = None
    diagnostics = list(state.get("diagnostic_signatures", []))
    known = set(diagnostics)
    new_diagnostic = False
    read_only_progress = False
    for result in results:
        if result.metadata.get("execution_attempted") is False:
            continue
        if bounded and result.ok and result.tool in {"read_file", "grep"}:
            for path, number, content in _line_facts(result):
                if not content:
                    continue
                key = hashlib.sha256(
                    f"{os.path.normcase(path)}:{number}:{content[:200]}".encode()
                ).hexdigest()
                if key in reads:
                    if signal.exploration == "none":
                        signal.exploration = "repeat"
                    continue
                reads[key] = None
                if _related(state, path):
                    read_only_progress = True
                    if signal.exploration != "new":
                        facts.append(redact_text(f"{path}:{number}: {content}")[:240])
                    signal.exploration = "new"
                elif signal.exploration != "new":
                    signal.exploration = "unrelated"
        elif bounded and result.ok and result.tool in {"list_dir", "find_files"}:
            if (
                result.content.strip()
                and not any(f.startswith("Located:") for f in facts)
                and "located" not in reads
            ):
                reads["located"] = None
                facts.append("Located: " + redact_text(result.content)[:180])
                signal.exploration = "new"
        elif result.ok and result.tool == "read_file":
            fingerprint = result.metadata.get("read_fingerprint")
            if fingerprint and fingerprint not in reads:
                reads[fingerprint] = None
                read_only_progress = True
        if result.metadata.get("mutating") is True:
            before = result.metadata.get("workspace_before")
            after = result.metadata.get("workspace_digest")
            # Only the net effect of a batch can count, not transient writes.
            if before and after:
                batch_before = batch_before or before
                batch_after = after
        if bounded and result.ok:
            if result.metadata.get("mutating") and result.metadata.get(
                "workspace_digest"
            ) != result.metadata.get("workspace_before"):
                target = result.metadata.get("source_path")
                if signal.exploration != "new":
                    signal.exploration = (
                        "unknown"
                        if not target
                        else "new"
                        if _related(state, target)
                        else "unrelated"
                    )
            if result.tool not in {"run_command", "run_python", "run_tests"}:
                continue
        text = result.content if result.ok else (result.error or "")
        signature = result.metadata.get("diagnostic_signature") or diagnostic_signature(text)
        if not signature or signature in known:
            continue
        known.add(signature)
        diagnostics.append(signature)
        new_diagnostic = True
        if bounded:
            facts.append(redact_text(str(_failure_components(text, [])))[:240])
        if result.ok and result.metadata.get("mutating") is False:
            read_only_progress = True
    signal.new_diagnostic_evidence = new_diagnostic
    signal.workspace_progress = bool(
        batch_after and batch_before != batch_after and batch_after not in previous
    )
    signal.read_only_progress = read_only_progress
    if (
        not signal.workspace_progress
        and not read_only_progress
        and facts == state.get("exploration_facts", [])
        and signal.exploration == "new"
    ):
        signal.exploration = "repeat"
    return AgentState(
        progress=signal,
        exploration_facts=facts[-5:],
        diagnostic_signatures=diagnostics,
        progress_read_fingerprints=list(reads),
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
        if item.agent_initiated:
            continue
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
        if (
            previous is not None
            and previous["collected"] == collected
            and set(previous["passed"]) <= set(passed)
        ):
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
    # Only credit a successful exploration of the final, unchanged snapshot.
    test = state.get("self_test")
    if fresh_round:
        if any(not result.ok for result in results):
            if test:
                test = {**test, "passed": False}
        elif workspace_digest and any(
            r.tool == "run_tests"
            and r.metadata.get("self_test") is True
            and r.metadata.get("execution_attempted") is True
            and r.metadata.get("workspace_version") == workspace_version
            and r.metadata.get("workspace_before") == workspace_digest
            and r.metadata.get("workspace_digest") == workspace_digest
            for r in results
        ):
            signal.first_self_test_pass = not test or test["version"] != workspace_version
            test = {"version": workspace_version, "digest": workspace_digest, "passed": True}
    observation = state.get("last_observation")
    step_id = observation.step_id if observation is not None else None
    same_step = step_id == state.get("progress_step_id")
    changed = workspace_version > state.get("workspace_version", 0)
    previous_change = state.get("files_changed_since_step", False) if same_step else False
    files_changed = previous_change or changed
    positive = has_effective_progress(signal)
    return AgentState(
        progress=signal,
        self_test=test,
        progress_evidence_ids=consumed,
        diagnostic_signatures=diagnostics,
        progress_test_snapshots=snapshots,
        digest_history=history,
        progress_round=iteration if fresh_round else state.get("progress_round", 0),
        progress_step_id=step_id,
        files_changed_since_step=files_changed,
        step_progress_version=state.get("step_progress_version", 0) + int(fresh_round and positive),
        last_success_tool_seq=state.get("last_success_tool_seq", 0)
        + (
            sum(1 for result in results if result.ok and not result.metadata.get("replayed"))
            if fresh_round
            else 0
        ),
    )
