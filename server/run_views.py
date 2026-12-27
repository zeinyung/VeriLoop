"""Service-level visibility and transient projections of root checkpoints."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from agent.config import Settings
from agent.context.ownership import valid_run_id
from agent.context.storage import cleanup_marker
from agent.observability.tracing import redact, redact_text
from agent.run_recovery import ResumeConflict, recovery_blocker, sandbox_blocker, supported_snapshot
from agent.runtime_state import Snapshot, read_snapshots, terminal
from agent.types import RunStatus
from agent.workspace.protected import is_sensitive_path
from server.runs import RunManager, RunRecord


def allowed_path(raw: str | Path, settings: Settings, *, index: bool = False) -> Path:
    target = Path(raw).expanduser().resolve()
    roots = [root.expanduser().resolve() for root in settings.effective_allowed_workspace_roots]
    if not any(target == root or root in target.parents for root in roots):
        raise HTTPException(
            status_code=400,
            detail={
                "error": "path outside allowed workspace roots",
                "allowed_roots": [str(root) for root in roots],
            },
        )
    if index and is_sensitive_path(target):
        raise HTTPException(status_code=400, detail="sensitive path cannot be indexed")
    return target


def _visible(settings: Settings, raw: Any, scoped: bool) -> bool:
    if not isinstance(raw, str) or not raw or not Path(raw).is_absolute():
        return False
    try:
        target = allowed_path(raw, settings) if scoped else Path(raw).resolve()
        settings.assert_trusted_paths_outside_workspace(target)
        return str(target) == raw
    except (HTTPException, ValueError, OSError, RuntimeError):
        return False


def _cleanup(settings: Settings, rid: str) -> str | None:
    path = cleanup_marker(settings.trace_dir, rid)
    try:
        if path.resolve() != path:
            return "hidden"
        data = json.loads(path.read_bytes())
        if (
            data["version"] == 1
            and data["run_id"] == rid
            and _visible(settings, data["workspace"], True)
        ):
            return {"deleting": "cleaning", "deleted": "deleted"}.get(data["phase"], "hidden")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return "hidden"
    return "hidden"


def _workspace(snap: Snapshot, rid: str) -> str | None:
    trusted = snap.values.get("trusted_run")
    if isinstance(trusted, dict) and trusted.get("run_id") == rid:
        workspace = trusted.get("workspace")
        if isinstance(workspace, str):
            return workspace
    return None


def resume_target(settings: Settings, rid: str, *, scoped: bool = True) -> dict[str, Any] | None:
    """Return original inputs only to the executor. Never execute redacted UI text."""
    if not valid_run_id(rid) or _cleanup(settings, rid):
        return None
    snap = read_snapshots(settings.trace_dir, rid).get(rid)
    if not snap:
        return None
    workspace = _workspace(snap, rid)
    if not workspace or not _visible(settings, workspace, scoped):
        return None
    if not supported_snapshot(snap, rid, workspace):
        raise ResumeConflict("invalid_snapshot")
    reason = recovery_blocker(snap, settings, time.time())
    if reason:
        raise ResumeConflict(reason)
    return {
        "run_id": rid,
        "workspace": workspace,
        "task": snap.values["task"],
        "project": snap.values["trusted_run"].get("project") or _project(settings, rid, workspace),
        "checkpoint_id": snap.checkpoint_id,
        "memory_enabled": snap.values["trusted_run"].get("memory_enabled", True),
        "retrieval_enabled": snap.values["trusted_run"].get("retrieval_enabled", True),
    }


def _project(settings: Settings, rid: str, workspace: str) -> str | None:
    # Legacy project hint only, after authorization. Never restore task or
    # workspace from a possibly truncated trace.
    path = settings.trace_dir / f"{rid}.jsonl"
    try:
        if path.resolve() == path:
            with path.open("rb") as stream:
                event = json.loads(stream.readline(65536))
            data = event["data"]
            if (
                event.get("run_id", rid) == rid
                and event["type"] == "run.started"
                and data["workspace"] == workspace
                and isinstance(data.get("project"), str)
            ):
                return data["project"]
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None
    return None


def approvals(
    settings: Settings, rid: str | None = None, *, scoped: bool = False
) -> list[dict[str, Any]]:
    items = []
    for key, snap in read_snapshots(settings.trace_dir, rid).items():
        if not snap.approval or _cleanup(settings, key):
            continue
        workspace = _workspace(snap, key)
        if (
            not workspace
            or not _visible(settings, workspace, scoped)
            or not supported_snapshot(snap, key, workspace)
        ):
            continue
        payload = snap.approval
        item: dict[str, Any] = {
            k: redact(payload[k])
            for k in (
                "tool",
                "kind",
                "args",
                "risk",
                "expires_at",
                "wait_started_at",
                "preview",
                "reason",
            )
            if k in payload
        }
        if scoped:
            preview = item.get("preview") or {}
            issue = preview.get("issue") if isinstance(preview, dict) else "unavailable"
            args = item.get("args")
            if isinstance(args, dict) and is_sensitive_path(str(args.get("path", ""))):
                item["preview"] = {}
                issue = "sensitive"
            elif any(item[k] != payload[k] for k in item):
                issue = issue or "redacted"
            # An edit argument can contain just one fragment of a masked credential.
            if issue and isinstance(args, dict) and "path" in args:
                item["args"] = {"path": args["path"]}
            if item.get("kind") == "unknown_side_effect":
                issue = "manual_review"
            expiry = item.get("expires_at")
            if isinstance(expiry, (float, int)) and time.time() >= expiry:
                issue = "expired"
            issue = sandbox_blocker(snap.values["trusted_run"], settings) or issue
            item.update(can_approve=not issue, review_issue=issue)
        item.update(
            id=snap.approval_id(key),
            run_id=key,
            call_id=payload["call_id"],
            workspace=workspace,
            task=redact_text(snap.values["task"]) if scoped else snap.values["task"],
        )
        if rid is not None:
            project = snap.values["trusted_run"].get("project") or _project(
                settings, key, workspace
            )
            if project:
                item["project"] = redact_text(project) if scoped else project
        if not _cleanup(settings, key):
            items.append(item)
    return items


def _events(settings: Settings, rid: str) -> tuple[list[dict[str, Any]], bool]:
    path = settings.trace_dir / f"{rid}.jsonl"
    events = []
    try:
        if path.resolve() != path:
            return [], True
        with path.open("rb") as stream:
            offset = max(0, stream.seek(0, 2) - 262144)
            stream.seek(offset)
            lines = stream.read(262144).splitlines()
        partial = bool(offset or len(lines) > 100)
        for line in lines[-100:]:
            try:
                event = json.loads(line)
                if (
                    isinstance(event, dict)
                    and event.get("run_id") == rid
                    and isinstance(event.get("type"), str)
                    and isinstance(event.get("data"), dict)
                ):
                    json.dumps(event, allow_nan=False, ensure_ascii=False).encode("utf-8")
                    events.append(redact(event))
                else:
                    partial = True
            except (ValueError, RecursionError):
                partial = True
        return events, partial
    except FileNotFoundError:
        return [], False
    except (OSError, RuntimeError):
        return [], True


def _view(
    settings: Settings, rid: str, snap: Snapshot | None, local: RunRecord | None, detail: bool
) -> dict[str, Any] | None:
    marker = _cleanup(settings, rid)
    if marker:
        return _marker_view(rid, marker, detail)
    if snap and "trusted_run" in snap.values:
        workspace = _workspace(snap, rid)
    elif local and not local.restored and (not snap or local.activity):
        workspace = local.workspace or str(settings.workspace_root.resolve() / rid)
    else:
        return None
    if not workspace or not _visible(settings, workspace, True):
        return None
    if local and local.workspace and local.workspace != workspace:
        local = None
    valid = bool(snap and supported_snapshot(snap, rid, workspace))
    values = snap.values if snap and valid else {}
    status = values.get("status")
    if status not in tuple(RunStatus):
        status = None
    pending = snap.approval_id(rid) if snap and valid else None
    activity = local.activity if local else None
    if activity:
        state = "queued" if activity == "local_queued" else "executing"
    elif not valid:
        state = "unavailable"
    elif pending:
        state = "awaiting_approval"
    elif snap and terminal(values, snap.has_writes):
        state = "terminal"
    else:
        state = "indeterminate"
    readiness = "blocked"
    reason = state
    if state == "awaiting_approval":
        expiry = snap.approval.get("expires_at") if snap and snap.approval else None
        if snap and (issue := sandbox_blocker(values["trusted_run"], settings)):
            reason = issue
        elif snap and snap.approval and snap.approval.get("kind") == "unknown_side_effect":
            reason = "manual_review"
        elif isinstance(expiry, (float, int)) and time.time() >= expiry:
            reason = "approval_expired"
        else:
            readiness = "candidate"
    elif state == "indeterminate" and snap:
        issue = recovery_blocker(snap, settings, time.time())
        reason = issue or "interrupted"
        readiness = "blocked" if issue else "candidate"
    attempt = None
    if local and not activity:
        attempt = {"status": local.status.value, "failed": bool(local.error)}
    created = local.created_at if local and not local.restored else None
    task = values.get("task") if valid else local.task if local and not local.restored else None
    dto: dict[str, Any] = dict(
        id=rid,
        view_version=1,
        observed_at=time.time(),
        checkpoint_id=snap.checkpoint_id if snap else None,
        state=state,
        execution=activity or "not_local",
        live=bool(activity),
        status=local.status.value if activity and local else status,
        last_checkpoint_status=status,
        pending_approval_id=pending,
        resume={"readiness": readiness, "reason": reason},
        last_attempt=attempt,
        diagnostics=[] if valid or activity else ["invalid_snapshot" if snap else "no_checkpoint"],
        task=redact_text(task) if task else None,
        created_at=created,
        duration_s=None,
        usd=None,
        iterations=values.get("iterations") if type(values.get("iterations")) is int else None,
        summary=redact_text(values["summary"]) if isinstance(values.get("summary"), str) else None,
        active_strategy=values.get("active_strategy")
        if isinstance(values.get("active_strategy"), str)
        else None,
    )
    if detail and valid and not activity:
        dto["events"], dto["events_truncated"] = _events(settings, rid)
    marker = _cleanup(settings, rid)
    return _marker_view(rid, marker, detail) if marker else dto


def _marker_view(rid: str, marker: str, detail: bool) -> dict[str, Any] | None:
    if not detail or marker == "hidden":
        return None
    return dict(
        id=rid,
        view_version=1,
        state=marker,
        observed_at=time.time(),
        execution="unknown",
        status=None,
        checkpoint_id=None,
        last_checkpoint_status=None,
        live=False,
        pending_approval_id=None,
        resume={"readiness": "blocked", "reason": marker},
        last_attempt=None,
        diagnostics=[],
    )


def views(
    settings: Settings, manager: RunManager, rid: str | None = None, limit: int = 30
) -> list[dict[str, Any]]:
    if rid is not None and not valid_run_id(rid):
        return []
    if rid and (marker := _cleanup(settings, rid)):
        result = _marker_view(rid, marker, True)
        return [result] if result else []
    local = manager.snapshots(rid)
    saved = read_snapshots(settings.trace_dir, rid)
    keys = set(local) | set(saved)
    ordered = sorted(
        keys,
        key=lambda k: (
            bool(k in local and local[k].activity),
            saved[k].checkpoint_id if k in saved else "",
            k,
        ),
        reverse=True,
    )
    result_list = []
    for key in ordered:
        item = _view(settings, key, saved.get(key), local.get(key), rid is not None)
        if item:
            result_list.append(item)
            if len(result_list) == limit:
                break
    return result_list


def cached(settings: Settings, record: RunRecord) -> bool:
    workspace = record.workspace or str(settings.workspace_root.resolve() / record.id)
    return _visible(settings, workspace, True) and not _cleanup(settings, record.id)
