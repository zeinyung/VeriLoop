"""Durable session submission for OpenViking's native memory extraction.

The project owns source capture and job progress. OpenViking owns extraction,
deduplication, conflict resolution, and the resulting memory operations.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from filelock import FileLock

from agent.memory.facts import FACT_TYPES
from agent.memory.openviking_backend import FactScope
from agent.memory.openviking_client import OpenVikingClient, OpenVikingConflict, OpenVikingError

JobStatus = Literal["queued", "appending", "extracting", "done", "failed", "uncertain"]
log = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class SessionMessage:
    role: Literal["user", "assistant"]
    content: str
    source_id: str

    def __post_init__(self) -> None:
        if not self.content.strip() or not self.source_id.strip():
            raise ValueError("session message and source_id must not be blank")


@dataclass(frozen=True, slots=True)
class SessionJob:
    job_id: str
    scope_id: str
    peer_id: str
    session_id: str
    status: JobStatus
    messages: tuple[SessionMessage, ...]
    next_message: int
    task_id: str | None
    error: str | None


class NativeSessionJobs:
    """Persistent outbox; a timed-out append is never replayed blindly."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS native_session_jobs (
                    job_id TEXT PRIMARY KEY, scope_id TEXT NOT NULL,
                    peer_id TEXT NOT NULL, session_id TEXT NOT NULL,
                    status TEXT NOT NULL, messages_json TEXT NOT NULL,
                    next_message INTEGER NOT NULL DEFAULT 0,
                    task_id TEXT, error TEXT, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS native_session_jobs_status
                ON native_session_jobs(status, updated_at)
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            yield db
            db.commit()
        finally:
            db.close()

    def enqueue(
        self, *, scope: FactScope, source_key: str, messages: Sequence[SessionMessage]
    ) -> SessionJob:
        if not messages:
            raise ValueError("cannot commit an empty memory session")
        if not source_key.strip():
            raise ValueError("source_key must not be blank")
        peer_id = f"aca_{scope.key}"
        digest = hashlib.sha256(f"{scope.scope_id}\0{source_key}".encode()).hexdigest()[:32]
        job_id = f"native_{digest}"
        session_id = f"aca-{digest}"
        payload = json.dumps(
            [{"role": m.role, "content": m.content, "source_id": m.source_id} for m in messages],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        with self._connect() as db:
            db.execute("""
                INSERT OR IGNORE INTO native_session_jobs
                (job_id, scope_id, peer_id, session_id, status, messages_json,
                 created_at, updated_at)
                VALUES (?, ?, ?, ?, 'queued', ?, ?, ?)
            """, (job_id, scope.scope_id, peer_id, session_id, payload, _now(), _now()))
        job = self.get(job_id)
        assert job is not None
        if job.scope_id != scope.scope_id or job.messages != tuple(messages):
            raise ValueError("source_key is already bound to a different memory batch")
        return job

    def get(self, job_id: str) -> SessionJob | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM native_session_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        messages = tuple(SessionMessage(**item) for item in json.loads(row["messages_json"]))
        return SessionJob(
            job_id=row["job_id"], scope_id=row["scope_id"],
            peer_id=row["peer_id"], session_id=row["session_id"],
            status=row["status"], messages=messages,
            next_message=row["next_message"], task_id=row["task_id"], error=row["error"],
        )

    def pending(self, *, limit: int = 20) -> list[str]:
        with self._connect() as db:
            rows = db.execute("""
                SELECT job_id FROM native_session_jobs
                WHERE status IN ('queued', 'appending', 'extracting')
                ORDER BY created_at LIMIT ?
            """, (limit,)).fetchall()
        return [row["job_id"] for row in rows]

    def recent(self, *, limit: int = 100) -> list[SessionJob]:
        with self._connect() as db:
            rows = db.execute("""
                SELECT job_id FROM native_session_jobs
                ORDER BY updated_at DESC, created_at DESC LIMIT ?
            """, (limit,)).fetchall()
        return [job for row in rows if (job := self.get(row["job_id"])) is not None]

    def update(
        self, job_id: str, *, status: JobStatus, next_message: int | None = None,
        task_id: str | None = None, error: str | None = None,
    ) -> None:
        with self._connect() as db:
            db.execute("""
                UPDATE native_session_jobs SET status = ?,
                    next_message = COALESCE(?, next_message),
                    task_id = COALESCE(?, task_id), error = ?, updated_at = ?
                WHERE job_id = ?
            """, (status, next_message, task_id, error, _now(), job_id))

    def lock(self, job_id: str) -> FileLock:
        digest = hashlib.sha256(job_id.encode()).hexdigest()[:32]
        root = self.path.with_name(f"{self.path.name}.native-locks")
        root.mkdir(parents=True, exist_ok=True)
        return FileLock(str(root / f"{digest}.lock"))


class NativeSessionCommitter:
    def __init__(self, client: OpenVikingClient, jobs: NativeSessionJobs) -> None:
        self.client = client
        self.jobs = jobs

    def step(self, job_id: str) -> SessionJob:
        """Advance one job. Extraction remains an OpenViking background task."""
        with self.jobs.lock(job_id):
            job = self.jobs.get(job_id)
            if job is None:
                raise ValueError(f"unknown native memory job {job_id}")
            if job.status in {"done", "failed", "uncertain"}:
                return job
            if job.status == "extracting":
                assert job.task_id is not None
                try:
                    task = self.client.get_task(job.task_id)
                except OpenVikingError as exc:
                    self.jobs.update(job_id, status="extracting", error=str(exc))
                    return self.jobs.get(job_id) or job
                status = str(task.get("status") or "").lower()
                if status in {"completed", "done", "success"}:
                    result = task.get("result") or {}
                    if not isinstance(result, dict):
                        result = {}
                    extraction = result.get("memory_extraction") or {}
                    errors = result.get("errors") or (
                        extraction.get("errors") if isinstance(extraction, dict) else None
                    )
                    usage = result.get("token_usage") or {}
                    llm_usage = usage.get("llm") if isinstance(usage, dict) else None
                    tokens = llm_usage.get("total_tokens", 0) if isinstance(llm_usage, dict) else 0
                    if not errors and not isinstance(tokens, (int, float)):
                        tokens = 0
                    if not errors and tokens <= 0:
                        errors = "native extraction did not call the configured VLM"
                    self.jobs.update(
                        job_id, status="failed" if errors else "done",
                        error=str(errors) if errors else None,
                    )
                elif status in {"failed", "error", "cancelled"}:
                    self.jobs.update(
                        job_id, status="failed", error=str(task.get("error") or status)
                    )
                return self.jobs.get(job_id) or job

            if job.status == "queued":
                policy = {
                    "self": {"enabled": False},
                    "peer": {"enabled": True},
                    "memory_types": list(FACT_TYPES),
                }
                try:
                    self.client.create_session(session_id=job.session_id, memory_policy=policy)
                except OpenVikingConflict:
                    # The deterministic session ID can already exist after a prior ACK loss.
                    pass
                except OpenVikingError as exc:
                    self.jobs.update(job_id, status="queued", error=str(exc))
                    return self.jobs.get(job_id) or job
                self.jobs.update(job_id, status="appending", error=None)
                job = self.jobs.get(job_id) or job

            for index in range(job.next_message, len(job.messages)):
                message = job.messages[index]
                try:
                    self.client.add_session_message(
                        job.session_id, role=message.role, content=message.content,
                        peer_id=job.peer_id,
                        options={"source_message_ids": [message.source_id]},
                    )
                except OpenVikingError as exc:
                    # The request may have reached OpenViking. Never append it twice blindly.
                    self.jobs.update(job_id, status="uncertain", error=str(exc))
                    return self.jobs.get(job_id) or job
                self.jobs.update(job_id, status="appending", next_message=index + 1, error=None)

            try:
                committed = self.client.commit_session(job.session_id)
            except OpenVikingError as exc:
                self.jobs.update(job_id, status="uncertain", error=str(exc))
                return self.jobs.get(job_id) or job
            task_id = committed.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                self.jobs.update(job_id, status="uncertain", error="commit returned no task_id")
            else:
                self.jobs.update(job_id, status="extracting", task_id=task_id, error=None)
            return self.jobs.get(job_id) or job


def run_native_worker(
    client: OpenVikingClient,
    jobs: NativeSessionJobs,
    stop: threading.Event,
    *,
    poll_seconds: float = 2.0,
) -> None:
    """Drain the outbox and poll extraction tasks without blocking the Agent."""
    committer = NativeSessionCommitter(client, jobs)
    while not stop.is_set():
        for job_id in jobs.pending():
            if stop.is_set():
                break
            try:
                committer.step(job_id)
            except Exception:
                log.exception("native memory job %s failed unexpectedly", job_id)
        stop.wait(poll_seconds)
