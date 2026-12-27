"""EVAL-003: expose only seed files, then grade isolated copies of the stopped run."""

from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent.config import Settings
from agent.tools.sandbox import Workspace
from agent.types import RunResult, RunStatus
from evals.graders import CheckResult, run_check
from evals.runner import INTERNAL_GRADER_TYPES, _external_resolution, load_suite, seed_workspace

TASKS = Path(__file__).parent / "tasks"


def suites(phase2=False):
    pilot, formal = tuple(
        load_suite(TASKS / filename)["tasks"]
        for filename in ("repository-issues.yaml", "strategy-real.yaml")
    )
    if phase2:
        formal.extend(load_suite(TASKS / "strategy-phase2.yaml")["tasks"])
    return pilot, formal


def fingerprint(root: Path) -> str:
    hashes = {}
    for p in sorted(root.rglob("*")):
        info = p.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError("linked grading input")
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("unsafe grading input")
        with p.open("rb") as f:
            hashes[p.relative_to(root).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def grade(task: dict[str, Any], trial: Path, digest: str, settings: Settings):
    import shutil

    if settings.sandbox != "docker":
        raise ValueError("experiment requires Docker")
    source = trial / "workspace"
    if source.resolve(strict=True) != source.absolute() or fingerprint(source) != digest:
        raise ValueError("grading source changed")
    specs = [s for s in task["checks"] if s["type"] not in INTERNAL_GRADER_TYPES]
    if not {"tests_pass", "python", "tests_intact"} <= {s["type"] for s in specs}:
        raise ValueError("incomplete independent rubric")
    checks: list[CheckResult] = []
    # None of these graders consumes internal agent status or summary.
    empty = RunResult(run_id="external", task=task["id"], status=RunStatus.FAILED)
    for spec in specs:
        ws = Workspace(source)
        if spec["type"] in ("tests_pass", "python"):
            copy = trial / "grading" / uuid4().hex[:10]
            shutil.copytree(source, copy, symlinks=True)
            if fingerprint(copy) != digest:
                raise ValueError("grading copy changed")
            ws = Workspace(copy)
        checks.append(run_check(spec, ws, empty, settings=settings))
    return _external_resolution(specs, checks), checks


def self_check(directory: Path, settings: Settings, *, phase2=False):
    """Exercise the actual Docker graders, including public-pass/hidden-fail controls."""
    results = {}
    for task in suites(phase2)[1]:
        variants = {}
        for kind in ("seed", "reference", "mutant"):
            trial = directory / task["id"] / kind
            files = dict(task["files"])
            if kind != "seed":
                files.update(task["reference"])
            if kind == "mutant":
                files.update(task["mutant"])
            ws = Workspace(trial / "workspace")
            seed_workspace(ws, files)
            resolved, checks = grade(task, trial, fingerprint(ws.root), settings)
            variants[kind] = [c.as_dict() for c in checks]
            intact, public, hidden = checks
            if (
                any(c.unavailable for c in checks)
                or not intact.passed
                or public.passed != (kind != "seed")
                or resolved != (kind == "reference")
                or (kind == "mutant" and (hidden.passed or "AssertionError" not in hidden.detail))
                or (kind == "seed" and "failed" not in public.detail)
            ):
                raise ValueError(f"{task['id']} / {kind}: {checks}")
        results[task["id"]] = variants
        print(task["id"], "seed fails, reference passes, mutant rejected", flush=True)
        (directory / "checks.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    return results
