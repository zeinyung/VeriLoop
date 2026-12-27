"""Shared credential filtering for exported tool results and observability."""

from __future__ import annotations

import re
from typing import Any

MAX_TRACE_VALUE = 2000
_MASK = "[REDACTED]"
_CREDENTIAL_NAME = r"api[_. -]?key|secret|password|authorization|token(?!s\b)"
_SENSITIVE_KEY = re.compile(_CREDENTIAL_NAME, re.I)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN ((?:[A-Z0-9-]+ )*PRIVATE KEY)-----.*?(?:-----END \1-----|\Z)",
    re.DOTALL,
)
_URL_PASSWORD = re.compile(r"(?<![a-zA-Z0-9+.-])([a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@?#]*:)[^/\s?#]*@")
_ASSIGNMENT = re.compile(
    rf"""(?P<key>\b\w*(?:{_CREDENTIAL_NAME})\b["']?[ \t]*[:=][ \t]*)"""
    r"""(?P<value>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?:Bearer|Basic)\s+[^\s,;]+|[^\s,;}]+)""",
    re.I,
)
_BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]+=*", re.I)
_CREDENTIAL = re.compile(r"\b(?:sk-[A-Za-z0-9_-]+|ghp_[A-Za-z0-9]+|AKIA[A-Z0-9]{12,})")
_LONG_VALUE = re.compile(
    r"""\b(?P<digest>(?:md5["']?\s*[:=]\s*["']?[a-f0-9]{32}|"""
    r"""git_sha["']?\s*[:=]\s*["']?[a-f0-9]{40}))(?![a-z0-9_+/=-])"""
    r"|[a-z0-9_+/=-]{32,}",
    re.I | re.ASCII,
)
_HEX = re.compile(r"(?<![a-zA-Z0-9_])[a-fA-F0-9]{32,}(?![a-zA-Z0-9_])")
_DIGEST_KEYS = frozenset(
    {
        "attempt_digest",
        "failure_digest",
        "output_digest",
        "files_digest",
        "workspace_digest",
        "snapshot_digest",
        "request_digest",
        "source_digest",
        "view_digest",
        "workspace_before",
        "source_file_digest",
        "read_fingerprint",
        "diagnostic_signature",
        "failure_signature",
    }
)


def _mask_assignment(match: re.Match[str]) -> str:
    value = match["value"]
    quote = value[0] if value[0] in "\"'" else ""
    return match["key"] + quote + _MASK + quote


def _mask_long_value(match: re.Match[str]) -> str:
    if match["digest"]:
        return match[0]
    # Scan each candidate once, including long runs of test-output separators.
    value = match[0]
    if re.search("[a-z]", value) and re.search("[A-Z]", value) and re.search("[0-9]", value):
        return _MASK
    return _HEX.sub(_MASK, value)


def redact_text(value: str) -> str:
    """Filter the complete text before taking excerpts, including multiline keys."""
    if "-----BEGIN " in value:
        value = _PRIVATE_KEY.sub(_MASK, value)
    if "://" in value:
        value = _URL_PASSWORD.sub(r"\1[REDACTED]@", value)
    value = _ASSIGNMENT.sub(_mask_assignment, value)
    value = _BEARER.sub("Bearer [REDACTED]", value)
    # Only the literal example is harmless in isolation. An assignment wins above.
    value = _CREDENTIAL.sub(lambda m: m[0] if m[0] == "sk-test" else _MASK, value)
    return _LONG_VALUE.sub(_mask_long_value, value)


def _clean(value: Any, key: str, *, trace: bool) -> Any:
    if key == "token_count" and type(value) is int:
        return value
    if _SENSITIVE_KEY.search(key):
        return _MASK
    if isinstance(value, dict):
        return {
            _clean(str(name), "", trace=trace): _clean(item, str(name), trace=trace)
            for name, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_clean(item, "", trace=trace) for item in value]
    if not isinstance(value, str):
        return value
    if key in _DIGEST_KEYS and re.fullmatch(r"[a-fA-F0-9]{64}", value):
        return value
    if key == "md5" and re.fullmatch(r"[a-fA-F0-9]{32}", value):
        return value
    if key == "git_sha" and re.fullmatch(r"[a-fA-F0-9]{40}", value):
        return value
    if trace:
        if key == "trigger_key" and re.fullmatch(r"R[1-6]:[A-Za-z0-9_\-:.]+", value):
            return value
        if re.search(r"\bR[1-6]:[A-Za-z0-9_\-:.]+", value):
            return _MASK
    original_length = len(value)
    value = redact_text(value)
    if trace and len(value) > MAX_TRACE_VALUE:
        suffix = f"...[truncated,length={original_length}]"
        value = value[: MAX_TRACE_VALUE - len(suffix)] + suffix
    return value


def redact(value: Any, *, key: str = "") -> Any:
    """Bounded trace and event view."""
    return _clean(value, key, trace=True)


def sanitize_output(value: Any) -> Any:
    """Full result data, without trace-specific truncation."""
    return _clean(value, "", trace=False)
