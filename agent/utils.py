"""多个模块都会使用的小型辅助函数。"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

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


def build_failure_brief(state: Mapping[str, Any]) -> str:
    """从结构化证据与工具结果提取最近失败事实；不读历史字符串或模型文字。"""
    lines: list[str] = []
    for item in state.get("evidence", [])[-4:]:
        if getattr(item, "status", None) != "failed":
            continue
        failed = getattr(item, "failed_tests", []) or []
        tests = ", ".join(failed) if failed else "(no failing test)"
        lines.append(
            f"- check {getattr(item, 'check_id', '?')} "
            f"exit_code={getattr(item, 'exit_code', '?')} "
            f"failed_tests={tests} "
            f"signature={getattr(item, 'failure_signature', '')}"
        )
    for result in state.get("recovery_results", []) or []:
        if getattr(result, "ok", True):
            continue
        error = tail_lines(getattr(result, "error", None) or "", 40)
        lines.append(f"- tool {getattr(result, 'tool', '?')} failed:\n{error}")
    return "\n".join(lines)


def fingerprint(name: str, arguments: dict[str, Any]) -> str:
    """为“Agent 是否已经进行过完全相同的尝试”生成稳定键。"""
    try:
        payload = json.dumps(arguments, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = repr(sorted(arguments.items()))
    return f"{name}:{payload}"
