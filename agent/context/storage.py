"""Explicit terminal-run cleanup. No automatic retention, chain pruning or VACUUM."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import typer
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.config import Settings, get_settings
from agent.context.compaction import validate_context_state
from agent.context.ownership import run_lock
from agent.errors import ConfigError

app = typer.Typer(
    no_args_is_help=True, help="Inspect context storage; cleanup is preview-only by default."
)


def cleanup_marker(root: Path, run_id: str) -> Path:
    return root.resolve() / "cleanup" / f"{run_id}.json"


def _safe_run_tree(root: Path, run_id: str) -> Path:
    target = root.resolve() / "context" / run_id
    if target.resolve() != target:
        raise ValueError("refusing cleanup through a linked context directory")
    for child in target.rglob("*"):
        if not child.resolve().is_relative_to(target):
            raise ValueError("refusing context cleanup with an escaping child path")
    return target


def storage_stats(root: Path) -> dict[str, Any]:
    root = root.resolve()
    database = root / "checkpoints.sqlite"
    if database.resolve() != database:
        raise ValueError("checkpoint database must not be linked")
    result: dict[str, Any] = {
        "database_file_bytes": database.stat().st_size if database.exists() else 0,
        "archive_bytes": 0,
        "archive_files": 0,
    }
    wal = root / "checkpoints.sqlite-wal"
    result["database_wal_bytes"] = wal.stat().st_size if wal.exists() else 0
    for path in (root / "context").glob("*/outputs/*.txt"):
        if not path.resolve().is_relative_to(root):
            raise ValueError("archive path escapes trusted storage")
        result["archive_bytes"] += path.stat().st_size
        result["archive_files"] += 1
    if database.exists():
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
            pages = connection.execute("PRAGMA page_count").fetchone()[0]
            free = connection.execute("PRAGMA freelist_count").fetchone()[0]
            size = connection.execute("PRAGMA page_size").fetchone()[0]
            result.update(
                database_logical_bytes=pages * size,
                database_free_bytes=free * size,
                database_live_page_bytes=(pages - free) * size,
            )
            tables = {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if "checkpoints" in tables:
                count, payload = connection.execute(
                    "SELECT count(*), coalesce(sum(length(checkpoint)),0) FROM checkpoints"
                ).fetchone()
                result.update(checkpoint_rows=count, checkpoint_payload_bytes=payload)
    return result


def cleanup_run(settings: Settings, run_id: str, *, execute: bool = False) -> dict[str, Any]:
    root = settings.trace_dir.resolve()
    with run_lock(root, run_id):
        tree = _safe_run_tree(root, run_id)
        marker = cleanup_marker(root, run_id)
        if marker.resolve() != marker:
            raise ValueError("cleanup journal escapes trusted storage")
        journal = json.loads(marker.read_text("utf-8")) if marker.exists() else None
        if journal is not None and (journal.get("version") != 1 or journal.get("run_id") != run_id):
            raise ValueError("invalid cleanup journal")
        database = root / "checkpoints.sqlite"
        if database.resolve() != database:
            raise ValueError("checkpoint database must not be linked")
        if not database.exists() and journal is None:
            return {"run_id": run_id, "eligible": False, "reason": "checkpoint_not_found"}
        with sqlite3.connect(database, check_same_thread=False) as connection:
            saver = SqliteSaver(connection)
            saved = saver.get_tuple({"configurable": {"thread_id": run_id}})
            if journal is None:
                if saved is None:
                    return {"run_id": run_id, "eligible": False, "reason": "checkpoint_not_found"}
                values = saved.checkpoint.get("channel_values", {})
                try:
                    validate_context_state(values.get("context_state", {}))
                except ConfigError:
                    return {"run_id": run_id, "eligible": False, "reason": "unknown_context_format"}
                status = getattr(values.get("status"), "value", values.get("status"))
                pending = any(k.startswith("branch:to:") for k in values)
                if (
                    status not in {"succeeded", "failed", "aborted"}
                    or not (values.get("run_ended") or values.get("finished"))
                    or pending
                    or saved.pending_writes
                ):
                    return {"run_id": run_id, "eligible": False, "reason": "active_or_resumable"}
                trusted = values.get("trusted_run", {})
                workspace = trusted.get("workspace")
                if not isinstance(workspace, str):
                    return {
                        "run_id": run_id,
                        "eligible": False,
                        "reason": "missing_trusted_workspace",
                    }
                settings.assert_trusted_paths_outside_workspace(workspace)
                journal = {
                    "version": 1,
                    "run_id": run_id,
                    "workspace": workspace,
                    "phase": "deleting",
                }
            elif saved is not None and journal.get("phase") == "deleted":
                raise ValueError("deleted run unexpectedly has a new checkpoint")
            identity = hashlib.sha256(f"{run_id}\0{journal['workspace']}".encode()).hexdigest()
            flat = [
                root / f"{run_id}.jsonl",
                root / f"{run_id}.workspace.jsonl",
                root / f"tool-intents-{identity}.jsonl",
            ]
            for path in flat:
                if path.resolve().parent != root:
                    raise ValueError("cleanup file escapes runtime directory")
            report = {
                "run_id": run_id,
                "eligible": True,
                "preview": not execute,
                "archive_bytes": sum(p.stat().st_size for p in tree.rglob("*") if p.is_file()),
                "checkpoint_action": "delete_entire_thread",
                "files": [str(tree), *map(str, flat)],
            }
            if not execute:
                return report

            def save_journal():
                marker.parent.mkdir(parents=True, exist_ok=True)
                descriptor, temporary_name = tempfile.mkstemp(dir=marker.parent, suffix=".tmp")
                temporary = Path(temporary_name)
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    stream.write(json.dumps(journal, ensure_ascii=False))
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(marker)

            save_journal()
            # Public API deletes checkpoints and writes together; never prune chain rows manually.
            saver.delete_thread(run_id)
            if tree.exists():
                shutil.rmtree(tree)
            for path in flat:
                path.unlink(missing_ok=True)
            journal["phase"] = "deleted"
            save_journal()
            return {**report, "preview": False, "deleted": True}


def calibration_report(root: Path, safety: int) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    malformed = 0
    for path in root.glob("*.jsonl"):
        for line in path.read_text("utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if event.get("type") != "context.usage":
                continue
            data = event["data"]
            if data.get("counting_mode") != "official" or data.get("actual_input", 0) <= 0:
                continue
            key = f"{data['model']}:{data['protocol']}:{data['counter_version']}"
            group = groups.setdefault(
                key,
                {"samples": 0, "underestimate_max": 0, "recommended_safety": safety, "deltas": []},
            )
            delta = int(data["actual_input"]) - int(data["counted_input"])
            group["samples"] += 1
            group["deltas"].append(delta)
            group["underestimate_max"] = max(group["underestimate_max"], delta)
            group["recommended_safety"] = max(safety, group["underestimate_max"] + 256)
    return {
        "groups": groups,
        "malformed_lines": malformed,
        "policy": "recommendations only; never automatically reduce safety or expand window",
    }


@app.command("stats")
def stats_command(trace_dir: Path | None = None) -> None:
    settings = get_settings()
    typer.echo(json.dumps(storage_stats(trace_dir or settings.trace_dir), ensure_ascii=False))


@app.command("cleanup")
def cleanup_command(run_id: str, execute: bool = False, trace_dir: Path | None = None) -> None:
    settings = get_settings()
    if trace_dir is not None:
        settings = settings.model_copy(update={"trace_dir": trace_dir.resolve()})
    typer.echo(json.dumps(cleanup_run(settings, run_id, execute=execute), ensure_ascii=False))


@app.command("calibrate")
def calibrate_command(trace_dir: Path | None = None) -> None:
    settings = get_settings()
    typer.echo(
        json.dumps(
            calibration_report(trace_dir or settings.trace_dir, settings.context_safety_tokens),
            ensure_ascii=False,
        )
    )
