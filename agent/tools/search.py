"""代码搜索：按名称使用 glob，按内容使用正则 grep。两者都有结果上限，
避免过宽的模式淹没上下文窗口。"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterator

from pydantic import BaseModel, Field

from agent.errors import ToolError
from agent.tools.registry import ToolContext, registry
from agent.tools.sandbox import BINARY_SUFFIXES, Workspace
from agent.workspace.protected import ProtectedPaths, is_sensitive_path

MAX_HITS = 60


def _search_paths(workspace: Workspace, *, text_only: bool = False) -> Iterator[str]:
    """在展示文件名或读取正文前，逐项验证实际访问路径。"""
    paths = ProtectedPaths(workspace.root)
    for relative in workspace.walk():
        if is_sensitive_path(relative):
            continue
        path = paths.resolve(relative)
        # Workspace.read 会规范化参数，避免读取与检查时不同的文件或硬链接别名。
        info = path.stat()
        if path != workspace.resolve(relative) or info.st_nlink != 1:
            continue
        if text_only and (
            path.suffix.lower() in BINARY_SUFFIXES or info.st_size > workspace.max_file_bytes
        ):
            continue
        yield relative


class FindFilesArgs(BaseModel):
    pattern: str = Field(description="Glob pattern, e.g. '*.py' or 'src/**/test_*.py'")


@registry.register(FindFilesArgs)
def find_files(ctx: ToolContext, args: FindFilesArgs) -> str:
    """在工作区中查找路径符合 glob 模式的文件。"""
    paths = list(_search_paths(ctx.workspace))
    matches = [
        p
        for p in paths
        if fnmatch.fnmatch(p, args.pattern) or fnmatch.fnmatch(p.rsplit("/", 1)[-1], args.pattern)
    ]
    if not matches:
        return f"no files match {args.pattern!r} (workspace holds {len(paths)} files)"
    shown = matches[:MAX_HITS]
    out = "\n".join(shown)
    if len(matches) > len(shown):
        out += f"\n... {len(matches) - len(shown)} more"
    return out


class GrepArgs(BaseModel):
    pattern: str = Field(description="Python regular expression")
    glob: str = Field(default="*", description="Restrict the search to files matching this glob")
    ignore_case: bool = Field(default=False, description="Case-insensitive match")


@registry.register(GrepArgs)
def grep(ctx: ToolContext, args: GrepArgs) -> str:
    """使用正则表达式搜索文件内容。

    每个匹配项都以 `路径:行号:文本` 的形式返回。面对陌生代码库时，这是成本最低的
    定位方式；读取整个文件之前应优先使用它。
    """
    try:
        rx = re.compile(args.pattern, re.IGNORECASE if args.ignore_case else 0)
    except re.error as exc:
        raise ToolError(f"bad regex: {exc}") from exc

    hits: list[str] = []
    scanned = 0
    for rel in _search_paths(ctx.workspace, text_only=True):
        if not fnmatch.fnmatch(rel, args.glob) and not fnmatch.fnmatch(
            rel.rsplit("/", 1)[-1], args.glob
        ):
            continue
        text = ctx.workspace.read(rel)
        scanned += 1
        for i, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                hits.append(f"{rel}:{i}: {line.strip()[:200]}")
                if len(hits) >= MAX_HITS:
                    hits.append(f"... stopped at {MAX_HITS} hits, narrow the pattern")
                    return "\n".join(hits)
    if not hits:
        return f"no matches for {args.pattern!r} across {scanned} files"
    return "\n".join(hits)
