"""Single-host run ownership, shared by execution and explicit cleanup."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from filelock import FileLock


def valid_run_id(run_id: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id) is not None


def run_lock(trace_dir: Path, run_id: str) -> FileLock:
    if not valid_run_id(run_id):
        raise ValueError("run_id must contain only letters, digits, underscore or hyphen")
    root = trace_dir.expanduser().resolve()
    directory = root / "locks"
    if directory.resolve() != directory:
        raise ValueError("run lock directory must not be linked")
    directory.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(run_id.encode()).hexdigest()
    return FileLock(str(directory / f"run-{identity}.lock"), timeout=0)
