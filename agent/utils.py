"""多个模块都会使用的小型辅助函数。"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from agent.tool_failures import attempt_digest
from agent.types import FailureRecord

FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """尽最大可能从模型响应中提取 JSON 对象。

    模型经常会用说明文字或代码块包裹 JSON。依次尝试完整字符串、任意代码块，
    再尝试最外层的一对花括号。解析失败时返回 None 而不是抛出异常，
    由调用方决定应该重试还是采用回退方案。
    """
    for candidate in _candidates(text):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _candidates(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    out = [text]
    out.extend(m.strip() for m in FENCE_RE.findall(text))
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        out.append(text[start : end + 1])
    return out


def truncate(text: str, limit: int, marker: str = "...") -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[: limit - len(marker)] + marker


def bullet_list(items: list[str], limit: int = 8) -> str:
    if not items:
        return "(none)"
    shown = items[:limit]
    body = "\n".join(f"- {item}" for item in shown)
    if len(items) > limit:
        body += f"\n- ... and {len(items) - limit} more"
    return body


def tail_lines(text: str, limit: int) -> str:
    """截取文本最后 limit 行；行数不足时原样返回。"""
    text = text or ""
    lines = text.splitlines()
    if len(lines) <= limit:
        return text
    return "\n".join(lines[-limit:])


def older_history_summary(history: list[str], keep_recent: int = 3) -> str:
    """对最近窗口之外的历史做规则式摘要并去重，不调用模型。"""
    older = list(dict.fromkeys(history[:-keep_recent])) if len(history) > keep_recent else []
    if not older:
        return ""
    lines = [f"- {item}" for item in older[-3:]]
    if len(older) > 3:
        lines.insert(0, f"- ... {len(older) - 3} earlier round(s) omitted")
    return "\n".join(lines)


def evidence_context_status(item: Any, state: Mapping[str, Any]) -> str:
    """版本变化只让证据成为历史，不表示失败已修复。"""
    return _context_status(
        getattr(item, "workspace_version", None), getattr(item, "files_digest", ""), state
    )


def _context_status(version: Any, digest: str, state: Mapping[str, Any]) -> str:
    current = state.get("workspace_version")
    if version is None or current is None:
        return "version_unknown"
    if version != current:
        return "historical"
    current_digest = state.get("workspace_digest", "")
    if current_digest and not digest:
        return "version_unknown"
    if current_digest and digest != current_digest:
        return "historical"
    return "current"


def unresolved_failures(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Share the same bounded facts between model inputs and recovery decisions."""
    pending = state.get("open_failures", {})
    failures = []
    seen = set()
    for raw in reversed(state.get("failure_history", [])):
        failure = FailureRecord.model_validate(raw)
        key = failure.attempt_digest
        if key in seen or key not in pending:
            continue
        seen.add(key)
        detail = pending[key]
        failures.append(
            {
                **detail,
                "error_type": failure.error_type,
                "attempt": key,
                "failure_digest": failure.failure_digest,
                "needs_recheck": detail["version"] != state.get("workspace_version", 0),
            }
        )
        if len(failures) >= 5:
            break
    return failures


def build_failure_brief(state: Mapping[str, Any]) -> str:
    """从结构化证据与工具结果提取最近失败事实；不读历史字符串或模型文字。"""
    lines: list[str] = []
    completion = state.get("completion")
    accepted_ids = set(completion.evidence_ids) if completion is not None else set()
    evidence = state.get("evidence", [])
    latest_trusted = {
        item.check_id: item
        for item in evidence
        if not item.agent_initiated
        and evidence_context_status(item, state) == "current"
        and state.get("evidence_version", state.get("workspace_version"))
        == state.get("workspace_version")
    }
    for item in evidence[-4:]:
        if getattr(item, "status", None) != "failed":
            continue
        failed = getattr(item, "failed_tests", []) or []
        tests = ", ".join(failed) if failed else "(no failing test)"
        scope = evidence_context_status(item, state)
        latest = latest_trusted.get(item.check_id)
        resolution = (
            f" resolved_by={latest.id}"
            if latest is not None
            and latest.status == "passed"
            and latest.id in accepted_ids
            and latest.produced_at >= item.produced_at
            else ""
        )
        lines.append(
            f"- check {getattr(item, 'check_id', '?')} "
            f"[{scope}] evidence_id={item.id} workspace_version={item.workspace_version} "
            f"exit_code={getattr(item, 'exit_code', '?')} "
            f"failed_tests={tests} "
            f"signature={getattr(item, 'failure_signature', '')}{resolution}"
        )
    pending = {fact["attempt"]: fact for fact in unresolved_failures(state)}
    attempts: dict[tuple[str, str], str] = {}
    if pending:
        for message in reversed(state.get("messages", [])):
            if calls := getattr(message, "tool_calls", None):
                attempts = {
                    (call["id"], call["name"]): attempt_digest(call["name"], call["args"])
                    for call in calls
                }
                break
    for result in state.get("recovery_results", []) or []:
        if getattr(result, "ok", True):
            continue
        error = tail_lines(getattr(result, "error", None) or "", 40)
        version = result.metadata.get("workspace_version")
        scope = _context_status(version, result.metadata.get("workspace_digest", ""), state)
        failure = result.failure
        key = attempts.get((result.call_id, result.tool))
        if (
            key is not None
            and key in pending
            and (
                pending[key]["version"] == version
                or (version is None and pending[key]["iteration"] == state.get("iterations"))
            )
        ):
            fact = pending.pop(key)
            error = fact["detail"] + (" [needs_recheck]" if fact["needs_recheck"] else "")
        lines.append(
            f"- tool {result.tool} failed [{scope}] call_id={result.call_id} "
            f"workspace_version={version} "
            f"error_type={failure.error_type if failure else 'legacy_unknown'} "
            f"execution_attempted={failure.execution_attempted if failure else 'unknown'} "
            f"recoverability={failure.recoverability if failure else 'unknown'}:\n{error}"
        )
    for fact in pending.values():
        status = "needs_recheck" if fact["needs_recheck"] else "unresolved"
        lines.append(
            f"- tool {fact['tool']} [{status}] workspace_version={fact['version']} "
            f"target={fact.get('target', '')} error_type={fact['error_type']}:\n{fact['detail']}"
        )
    return "\n".join(lines)


def fingerprint(name: str, arguments: dict[str, Any]) -> str:
    """为“Agent 是否已经进行过完全相同的尝试”生成稳定键。"""
    try:
        payload = json.dumps(arguments, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = repr(sorted(arguments.items()))
    return f"{name}:{payload}"
