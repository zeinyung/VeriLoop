"""稳定的索引文档身份；来源路径仍用于展示。"""

from __future__ import annotations

import hashlib
import json
import ntpath
import posixpath
import re
from typing import Any


def absolute_source_root(root: Any) -> bool:
    return isinstance(root, str) and bool(
        root.startswith("/") or re.match(r"^(?:[A-Za-z]:[/\\]|[/\\]{2})", root)
    )


def document_key(
    source: str, kind: str, metadata: dict[str, Any] | None = None, *, legacy_id: str | None = None
) -> str:
    """按文件工作区和相对路径区分文档；无法归属的旧行保留独立身份。"""
    if kind != "file":
        parts = ["v1", kind, source]
    else:
        root = (metadata or {}).get("source_root")
        if not absolute_source_root(root):
            if legacy_id is None:
                raise ValueError("file document requires an absolute source_root")
            parts = ["v1", "legacy", legacy_id]
        elif isinstance(root, str) and re.match(r"^(?:[A-Za-z]:[/\\]|[/\\]{2})", root):
            parts = [
                "v1",
                "file",
                "windows",
                ntpath.normcase(ntpath.normpath(root)).replace("\\", "/"),
                ntpath.normcase(ntpath.normpath(source)).replace("\\", "/"),
            ]
        else:
            assert isinstance(root, str)
            parts = ["v1", "file", "posix", posixpath.normpath(root), posixpath.normpath(source)]
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return "v1:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
