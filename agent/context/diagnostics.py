"""Select bounded, verbatim diagnostic excerpts from already redacted output."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from itertools import groupby

_PYTEST = re.compile(r"^(?:FAILED|ERROR)\s+\S+::\S+|^E\s+(?:assert|[A-Za-z_.]+Error)\b")
_COMPILER = re.compile(r"^.{1,240}:\d+(?::\d+)?:\s*(?:fatal )?error\b", re.I)
_EXCEPTION = re.compile(
    r"\b(?:AssertionError|[A-Za-z_][\w.]{0,100}(?:Error|Exception)|Caused by:|Traceback\b)"
)
_ERROR = re.compile(r"\b(?:ERROR|FATAL|FAILED|Exception)\b")
_JSON_FIELD = re.compile(r'"(?:error|errors|level|status)"\s*:')


def _classify(line: str) -> tuple[int, int]:
    if _PYTEST.match(line) or _COMPILER.match(line):
        return 3, 0
    if line.startswith("{") and len(line) <= 65536:
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            record = None
        if isinstance(record, dict) and (
            record.get("error")
            or record.get("errors")
            or str(record.get("level", "")).lower() in {"error", "fatal"}
            or record.get("status") in ("failed", "error")
        ):
            field = _JSON_FIELD.search(line)
            return 3, field.start() if field else 0
    if match := _EXCEPTION.search(line):
        return 2, match.start()
    if match := _ERROR.search(line):
        return 1, match.start()
    return 0, 0


def _hits(text: str) -> list[tuple[int, int]]:
    # Keep a bounded set per priority, so repeated warnings cannot crowd out a
    # later assertion. Positions are in the redacted field, not the raw log.
    buckets: dict[int, dict[str, tuple[int, int]]] = {3: {}, 2: {}, 1: {}}
    for match in re.finditer(r"[^\n]+", text):
        raw_line = match.group()
        line = raw_line.lstrip()
        rank, position = _classify(line)
        if rank and len(buckets[rank]) < 4:
            # Keep the actual hit even if the diagnostic follows a long inline prefix.
            skip = max(0, position - 60)
            start = match.start() + len(raw_line) - len(line) + skip
            buckets[rank].setdefault(line[skip : skip + 240], (start, match.end()))
    return [span for bucket in buckets.values() for span in bucket.values()]


def command_preview(
    text: str,
    *,
    field_start: int,
    header: str,
    hint: str,
    count: Callable[[str], int],
    budget: int,
) -> tuple[str, str]:
    """Reserve room for readback. Never let ToolResult.truncated cut off the hint."""

    def fits(body: str) -> bool:
        return len(body) <= 4000 and count(body) <= budget

    if not fits(header + hint):
        return hint, ""
    selected: list[str] = []
    facts: list[str] = []
    ranges: list[tuple[int, int]] = []
    hits = _hits(text)
    for start, end in hits:
        if any(left <= start < right for left, right in ranges):
            continue
        # read_context_source indexes the serialized JSON in Unicode characters.
        offset = field_start + len(json.dumps(text[:start], ensure_ascii=False)) - 2
        label = f"\n[diagnostic offset={offset}]\n"
        for radius in (5, 2, 0):
            left, right = start, min(end, start + 600)
            for _ in range(radius):
                if left:
                    left = text.rfind("\n", 0, left - 1) + 1
                if right < len(text) and text[right] == "\n":
                    stop = text.find("\n", right + 1)
                    right = len(text) if stop < 0 else stop
            for prev_start, prev_end in ranges:
                if prev_end <= start:
                    left = max(left, prev_end)
                elif prev_start > start:
                    right = min(right, prev_start)
            if right - left > 4000:
                continue
            # Collapse consecutive repeats only. Non-adjacent frames may belong to
            # different exceptions in the same chain.
            block = label + "\n".join(line for line, _ in groupby(text[left:right].splitlines()))
            if fits(header + "".join(selected) + block + hint):
                selected.append(block)
                ranges.append((left, right))
                related = [text[a : min(b, a + 180)].strip() for a, b in hits if left <= a < right]
                facts.append(f"offset={offset} " + "\n".join(related))
                break
        if len(selected) == 4:
            break

    diagnostics = "".join(selected)
    # The default is a soft 70/20 split for diagnostics and bookends. The
    # archive reference and the primary error take priority in small windows.
    size = min(400, len(text) // 2)
    while size:
        edges = "\n" + text[:size] + "\n...[archived]...\n" + text[-size:]
        if count(edges) <= budget // 5 and fits(header + diagnostics + edges + hint):
            return header + diagnostics + edges + hint, "\n".join(facts)[:600]
        size //= 2
    return header + diagnostics + hint, "\n".join(facts)[:600]
