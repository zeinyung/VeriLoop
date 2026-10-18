"""文本分块。

按固定字符数切分会从中间截断函数，得到检索效果尚可但可读性很差的文本块。本切分器
逐行遍历文件，只有遇到有意义的边界（空行、顶层 `def`/`class`、Markdown 标题）时
才结束当前块；如果块已经超过硬上限，则会强制结束。

每个文本块都带有行号范围，因此检索上下文可以引用为 `路径:12-48`，方便人工核查。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

CODE_BOUNDARY = re.compile(r"^(def |class |async def |@|export |function |const |type |impl )")
HEADING = re.compile(r"^#{1,6}\s")

# 该估算精度足以进行预算控制；这里只是选择切分点，并不用于实际计费。
CHARS_PER_TOKEN = 4


@dataclass
class Chunk:
    text: str
    ordinal: int
    start_line: int
    end_line: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def lines(self) -> str:
        return f"{self.start_line}-{self.end_line}"


def chunk_text(
    text: str,
    *,
    target_tokens: int = 400,
    overlap_tokens: int = 60,
    hard_ceiling_multiplier: float = 1.6,
) -> list[Chunk]:
    lines = text.splitlines()
    if not lines:
        return []

    target = target_tokens * CHARS_PER_TOKEN
    ceiling = int(target * hard_ceiling_multiplier)
    overlap = overlap_tokens * CHARS_PER_TOKEN

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_chars = 0
    start_line = 1
    ordinal = 0

    def flush(end_line: int) -> None:
        nonlocal buf, buf_chars, start_line, ordinal
        body = "\n".join(buf).strip("\n")
        if body.strip():
            chunks.append(
                Chunk(text=body, ordinal=ordinal, start_line=start_line, end_line=end_line)
            )
            ordinal += 1
        tail = _tail(buf, overlap)
        buf = list(tail)
        buf_chars = sum(len(x) + 1 for x in buf)
        start_line = max(1, end_line - len(tail) + 1)

    for i, line in enumerate(lines, start=1):
        buf.append(line)
        buf_chars += len(line) + 1

        past_target = buf_chars >= target
        at_boundary = (
            not line.strip() or bool(CODE_BOUNDARY.match(line)) or bool(HEADING.match(line))
        )
        if (past_target and at_boundary) or buf_chars >= ceiling:
            flush(i)

    if buf and "\n".join(buf).strip():
        flush(len(lines))
    return chunks


def _tail(buf: list[str], overlap_chars: int) -> list[str]:
    """返回缓冲区末尾若干行，作为下一个文本块的开头。"""
    if overlap_chars <= 0:
        return []
    out: list[str] = []
    total = 0
    for line in reversed(buf):
        total += len(line) + 1
        out.append(line)
        if total >= overlap_chars:
            break
    return list(reversed(out))
