"""文件工具。所有路径都相对于工作区，并由沙箱强制约束。"""

from __future__ import annotations

import hashlib
import os

from pydantic import BaseModel, Field

from agent.errors import ToolError
from agent.tools.registry import ToolContext, registry


def file_intent(
    ctx: ToolContext, tool: str, args: dict[str, object]
) -> dict[str, str | int | None]:
    """Describe the whole-file state before and after a proposed write."""
    path = str(args["path"])
    target = ctx.workspace.resolve(path)
    before = hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else None
    if tool == "write_file":
        updated = str(args["content"])
    elif tool == "edit_file":
        original = ctx.workspace.read(path)
        find = str(args["find"])
        if original.count(find) != 1:
            raise ToolError("edit precondition is not unique")
        updated = original.replace(find, str(args["replace"]), 1)
    elif tool == "append_file":
        original = ctx.workspace.read(path) if target.exists() else ""
        if original and not original.endswith("\n"):
            original += "\n"
        updated = original + str(args["content"])
    else:
        raise ValueError(f"unsupported file intent: {tool}")
    written = updated.replace("\n", os.linesep).encode("utf-8")
    return {
        "path": path,
        "before_digest": before,
        "expected_after_digest": hashlib.sha256(written).hexdigest(),
        "before_length": target.stat().st_size if target.exists() else None,
        "expected_after_length": len(written),
    }


class ListDirArgs(BaseModel):
    path: str = Field(default=".", description="Directory to list, relative to the workspace")


@registry.register(ListDirArgs)
def list_dir(ctx: ToolContext, args: ListDirArgs) -> str:
    """列出工作区中某个目录的直属内容。

    写入任何内容前先使用此工具，避免覆盖尚未查看过的文件。
    """
    entries = ctx.workspace.tree(args.path)
    if not entries:
        return f"{args.path} is empty"
    return "\n".join(entries)


class ReadFileArgs(BaseModel):
    path: str = Field(description="File to read, relative to the workspace")
    start_line: int | None = Field(default=None, description="1-indexed first line to return")
    end_line: int | None = Field(default=None, description="1-indexed last line to return")


@registry.register(ReadFileArgs)
def read_file(ctx: ToolContext, args: ReadFileArgs) -> str:
    """读取文本文件，并返回带有从 1 开始的行号前缀的内容。

    对于长文件，可以传入 start_line/end_line 分页读取，避免一次性全部放入上下文。
    """
    text = ctx.workspace.read(args.path)
    lines = text.splitlines()
    start = max(1, args.start_line or 1)
    end = min(len(lines), args.end_line or len(lines))
    if start > len(lines):
        return f"{args.path} has {len(lines)} lines; start_line {start} is past the end"
    width = len(str(end))
    body = "\n".join(f"{i:>{width}}| {lines[i - 1]}" for i in range(start, end + 1))
    header = f"{args.path} (lines {start}-{end} of {len(lines)})"
    return f"{header}\n{body}"


class WriteFileArgs(BaseModel):
    path: str = Field(description="File to create or overwrite, relative to the workspace")
    content: str = Field(description="Full file content. This replaces the file entirely.")


@registry.register(WriteFileArgs, mutating=True)
def write_file(ctx: ToolContext, args: WriteFileArgs) -> str:
    """创建文件，或完整替换现有文件。

    只修改现有文件的一部分时应优先使用 edit_file；整体重写只读过一部分的文件，
    很容易破坏已有工作。
    """
    existed = ctx.workspace.exists(args.path)
    ctx.workspace.write(args.path, args.content)
    lines = args.content.count("\n") + 1
    verb = "overwrote" if existed else "created"
    return f"{verb} {args.path} ({lines} lines, {len(args.content)} bytes)"


class EditFileArgs(BaseModel):
    path: str = Field(description="File to edit, relative to the workspace")
    find: str = Field(description="Exact text to replace. Must appear exactly once.")
    replace: str = Field(description="Replacement text")


@registry.register(EditFileArgs, mutating=True)
def edit_file(ctx: ToolContext, args: EditFileArgs) -> str:
    """替换文件中的一个精确片段。

    `find` 字符串（包括缩进）必须恰好匹配一次。匹配零次或多次时都会拒绝修改且不写入
    任何内容；请重新读取文件并扩大片段范围，直至能够唯一匹配。
    """
    original = ctx.workspace.read(args.path)
    hits = original.count(args.find)
    if hits == 0:
        raise ToolError(
            f"`find` text not present in {args.path}; re-read the file",
            error_type="precondition_failed",
            recoverability="change_arguments",
            stable_fields={"tool": "edit_file", "condition": "find_missing"},
        )
    if hits > 1:
        raise ToolError(
            f"`find` text matches {hits} times in {args.path}; include more surrounding "
            "context so it is unique",
            error_type="precondition_failed",
            recoverability="change_arguments",
            stable_fields={"tool": "edit_file", "condition": "find_not_unique"},
        )
    updated = original.replace(args.find, args.replace, 1)
    ctx.workspace.write(args.path, updated)
    delta = updated.count("\n") - original.count("\n")
    return f"edited {args.path} ({delta:+d} lines)"


class AppendFileArgs(BaseModel):
    path: str = Field(description="File to append to, relative to the workspace")
    content: str = Field(description="Text appended verbatim to the end of the file")


@registry.register(AppendFileArgs, mutating=True)
def append_file(ctx: ToolContext, args: AppendFileArgs) -> str:
    """在文件末尾追加文本；文件不存在时则创建文件。"""
    existing = ctx.workspace.read(args.path) if ctx.workspace.exists(args.path) else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    ctx.workspace.write(args.path, existing + args.content)
    return f"appended {len(args.content)} bytes to {args.path}"
