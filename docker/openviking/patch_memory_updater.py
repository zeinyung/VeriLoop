"""Pinned v0.5.2.1 source patch: validate the entire ACA plan before writes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("openviking.session.memory.memory_updater")
if spec is None or spec.origin is None:
    raise SystemExit("OpenViking memory_updater.py not found")
target = Path(spec.origin)
source = target.read_text(encoding="utf-8")
anchor = "        applicable_upserts: List[ResolvedOperation] = []"
injection = (
    "        from aca_atomic_guard import validate_memory_operations\n"
    "        validate_memory_operations(operations, ctx, isolation_handler)\n"
    + anchor
)
if source.count(anchor) != 1 or "validate_memory_operations(operations, ctx, isolation_handler)" in source:
    raise SystemExit("unexpected OpenViking updater source; refusing to patch")
target.write_text(source.replace(anchor, injection, 1), encoding="utf-8")
