"""文件工具。所有路径都相对于工作区，并由沙箱强制约束。"""

from __future__ import annotations

import hashlib
import os

from pydantic import BaseModel, Field

from agent.errors import ToolError
from agent.tools.registry import ToolContext, registry
from agent.workspace.protected import ProtectedPaths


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
    return _write(ctx, args)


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
    return _write(ctx, args)


class AppendFileArgs(BaseModel):
    path: str = Field(description="File to append to, relative to the workspace")
    content: str = Field(description="Text appended verbatim to the end of the file")


@registry.register(AppendFileArgs, mutating=True)
def append_file(ctx: ToolContext, args: AppendFileArgs) -> str:
    """在文件末尾追加文本；文件不存在时则创建文件。"""
    return _write(ctx, args)


def _edit(original: str, args: EditFileArgs) -> tuple[str, str]:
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
    delta = updated.count("\n") - original.count("\n")
    return updated, f"edited {args.path} ({delta:+d} lines)"


def _prepare(ctx: ToolContext, args: WriteFileArgs | EditFileArgs | AppendFileArgs):
    ws = ctx.workspace
    path = ProtectedPaths(ws.root).resolve(args.path.strip())
    if path.exists() and path.stat().st_size > ws.max_file_bytes:
        raise ToolError("file exceeds the configured tool limit")
    before = path.read_bytes() if path.exists() else None
    if isinstance(args, WriteFileArgs):
        updated = args.content
        verb = "created" if before is None else "overwrote"
        lines = updated.count("\n") + 1
        message = f"{verb} {args.path} ({lines} lines, {len(updated)} bytes)"
    else:
        if before is None and isinstance(args, EditFileArgs):
            raise ToolError(f"no such file: {args.path}")
        original = ws.decode_text(path, before) if before is not None else ""
        if isinstance(args, EditFileArgs):
            updated, message = _edit(original, args)
        else:
            if original and not original.endswith("\n"):
                original += "\n"
            updated = original + args.content
            message = f"appended {len(args.content)} bytes to {args.path}"
    data = updated.replace("\n", os.linesep).encode("utf-8")
    effect = {
        "path": ws.relative(path),
        "before_digest": hashlib.sha256(before).hexdigest() if before is not None else None,
        "before_length": len(before) if before is not None else None,
        "expected_after_digest": hashlib.sha256(data).hexdigest(),
        "expected_after_length": len(data),
    }
    return before, data, effect, message


def prepare_file_change(ctx: ToolContext, tool: str, args: dict[str, object]):
    """Use the very same bytes for the review and the execution precondition."""
    model = registry.get(tool).args_model.model_validate(args)
    before, after, effect, _ = _prepare(ctx, model)
    return before, after, effect


def file_intent(
    ctx: ToolContext, tool: str, args: dict[str, object]
) -> dict[str, str | int | None]:
    return prepare_file_change(ctx, tool, args)[2]


def _write(ctx: ToolContext, args: WriteFileArgs | EditFileArgs | AppendFileArgs) -> str:
    before, data, effect, message = _prepare(ctx, args)
    if ctx.before_file_write:
        ctx.before_file_write(effect)
    ctx.workspace.publish(args.path, data, original=before, check_original=True)
    return message
