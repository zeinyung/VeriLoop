"""Read latest root checkpoints without saver setup or object reconstruction."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ormsgpack

from agent.context.ownership import valid_run_id


class RuntimeUnavailable(RuntimeError):
    """The checkpoint store cannot provide a consistent read."""


def terminal(values: dict[str, Any], has_writes: bool) -> bool:
    return (
        values.get("status") in ("succeeded", "failed", "aborted")
        and bool(values.get("run_ended") or values.get("finished"))
        and not any(k.startswith("branch:to:") for k in values)
        and not has_writes
    )


def trusted_snapshot(values: dict[str, Any], run_id: str, workspace: str) -> dict[str, Any]:
    snapshot = values.get("trusted_run") if isinstance(values, dict) else None
    if (
        not isinstance(snapshot, dict)
        or type(snapshot.get("version")) is not int
        or snapshot.get("version") not in (1, 2, 3)
        or snapshot.get("run_id") != run_id
        or snapshot.get("workspace") != workspace
        or not isinstance(snapshot.get("checks"), list)
        or not isinstance(snapshot.get("protected_tests"), dict)
    ):
        raise ValueError("trusted initial run snapshot is missing or invalid")
    return snapshot


@dataclass(frozen=True)
class Snapshot:
    checkpoint_id: str
    values: dict[str, Any]
    has_writes: bool
    approval: dict[str, Any] | None = None
    invalid: bool = False

    def approval_id(self, run_id: str) -> str | None:
        if self.invalid or not self.approval:
            return None
        return f"{run_id}:{self.approval['call_id']}"


@dataclass(frozen=True)
class _Interrupt:
    value: Any


def _unpack(data: bytes, depth: int = 0) -> Any:
    # JsonPlus constructor tags are data only. Never import a payload-selected
    # module, invoke a constructor/method, or fall back to pickle.
    def extension(code: int, raw: bytes) -> Any:
        if depth >= 32 or code not in (0, 2, 4, 5):
            raise ValueError("unknown extension")
        fields = _unpack(raw, depth + 1)
        if not isinstance(fields, list) or len(fields) not in (3, 4):
            raise ValueError("invalid extension")
        module, name, body = fields[:3]
        if (code, module, name) == (2, "langgraph.types", "Interrupt"):
            return _Interrupt(body["value"])
        if not isinstance(module, str) or not module.startswith(
            ("agent.", "langchain_core.messages.")
        ):
            raise ValueError("unsupported checkpoint type")
        return body

    return ormsgpack.unpackb(data, ext_hook=extension)


def _decode(kind: str, data: bytes) -> Any:
    if kind == "msgpack":
        return _unpack(data)
    if kind == "json":
        return json.loads(data)
    raise ValueError("unsupported checkpoint encoding")


_VIEW_FIELDS = frozenset(
    {
        "trusted_run",
        "task",
        "run_ended",
        "finished",
        "status",
        "summary",
        "iterations",
        "deadline_at",
        "usage",
        "active_strategy",
        "strategy_reason",
        "strategy_switch_count",
        "pending_upgrade",
        "plan",
        "recovery_trigger",
        "recovery_decision",
        "recovery_scope_version",
        "context_state",
    }
)


def _snapshot(cid: str, kind: str, data: bytes, writes: list[tuple[Any, ...]]) -> Snapshot:
    values: dict[str, Any] = {}
    try:
        checkpoint = _decode(kind, data)
        channels = checkpoint["channel_values"]
        if not isinstance(channels, dict) or not all(isinstance(k, str) for k in channels):
            raise ValueError("invalid channels")
        # Keep messages, source bodies and tool output out of a multi-run result.
        values = {
            k: v for k, v in channels.items() if k in _VIEW_FIELDS or k.startswith("branch:to:")
        }
        if (
            checkpoint.get("id") != cid
            or type(checkpoint.get("v")) is not int
            or checkpoint.get("v") not in (1, 2, 3, 4)
        ):
            raise ValueError("unsupported checkpoint")
        approval = None
        for channel, encoding, blob in writes:
            if channel != "__interrupt__":
                continue
            items = _decode(encoding, blob)
            for item in items if isinstance(items, list) else [items]:
                if not isinstance(item, _Interrupt) or approval is not None:
                    raise ValueError("ambiguous interrupt")
                payload = item.value
                if (
                    not isinstance(payload, dict)
                    or not isinstance(payload.get("call_id"), str)
                    or not payload["call_id"]
                ):
                    raise ValueError("invalid interrupt")
                json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
                approval = payload
        return Snapshot(cid, values, bool(writes), approval)
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        return Snapshot(cid, values, bool(writes), invalid=True)


def read_snapshots(root: Path, run_id: str | None = None) -> dict[str, Snapshot]:
    if run_id is not None and not valid_run_id(run_id):
        return {}
    path = root / "checkpoints.sqlite"
    try:
        for suffix in ("", "-wal", "-shm", "-journal"):
            file = path.with_name(path.name + suffix)
            if file.resolve() != file:
                raise RuntimeUnavailable("linked checkpoint database")
        try:
            path.stat()
        except FileNotFoundError:
            return {}
        # Saver.setup sets WAL and may migrate writes.task_path. Only select
        # stable columns shared by both schemas, in one read transaction.
        rows = []
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            tables = {
                row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if not {"checkpoints", "writes"} <= tables:
                raise RuntimeUnavailable("unsupported checkpoint schema")
            # Check both projections even if no root checkpoint exists.
            db.execute(
                "SELECT thread_id,checkpoint_ns,checkpoint_id,channel,type,value "
                "FROM writes LIMIT 0"
            )
            query = (
                "SELECT thread_id,checkpoint_id,type,checkpoint "
                "FROM checkpoints WHERE checkpoint_ns=''"
            )
            if run_id is not None:
                cursor = db.execute(
                    query + " AND thread_id=? ORDER BY checkpoint_id DESC LIMIT 1", (run_id,)
                )
            else:
                cursor = db.execute(
                    query
                    + """ AND (thread_id,checkpoint_id) IN
                    (SELECT thread_id,MAX(checkpoint_id) FROM checkpoints
                     WHERE checkpoint_ns='' GROUP BY thread_id)"""
                )
            for rid, cid, kind, data in cursor:
                if not isinstance(rid, str) or not valid_run_id(rid) or not isinstance(cid, str):
                    continue
                writes = db.execute(
                    """SELECT channel,type,
                    CASE WHEN channel='__interrupt__' THEN value END FROM writes
                    WHERE thread_id=? AND checkpoint_ns='' AND checkpoint_id=?""",
                    (rid, cid),
                ).fetchall()
                rows.append((rid, cid, kind, data, writes))
        result = {}
        while rows:
            rid, cid, kind, data, writes = rows.pop()
            result[rid] = _snapshot(cid, kind, data, writes)
        return result
    except (sqlite3.Error, OSError, RuntimeError) as exc:
        raise RuntimeUnavailable("checkpoint query unavailable") from exc
