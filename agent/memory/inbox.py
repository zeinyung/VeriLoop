"""自动提取的 inbox：持久化 job 与待确认候选。

自动通道只把候选写进这里，**绝不写 OpenViking active 文件**。用户确认（或明确的批准
策略）后，确认入口重新核对当前版本、scope 和证据，再交 Reconciler/Store 写入。

表放在与墓碑库同一个 SQLite 文件里，但完全是独立表：LangGraph 的 checkpoint 私有表
（`checkpoints`/`writes`）一个都不碰。稳定 `job_id` 与 `(job_id, candidate_index)` 唯一键
保证重启重放不会产生重复候选；`processed_until` 只在该 job 的候选全部落库（或合法空）
时推进。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from filelock import FileLock

JobStatus = Literal["pending", "running", "done", "failed", "blocked"]
CandidateStatus = Literal["inbox", "submitted", "approved", "rejected", "deferred"]
Decision = Literal["ADD", "UPDATE", "NO_OP", "DEFER"]
Relation = Literal["DUPLICATE", "SUPERSEDE", "COEXIST", "CONFLICT"]

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS memory_jobs (
        job_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        scope_id TEXT NOT NULL,
        scope_identity TEXT NOT NULL,
        first_event_id TEXT NOT NULL,
        last_event_id TEXT NOT NULL,
        extractor_schema TEXT NOT NULL,
        status TEXT NOT NULL,
        attempt INTEGER NOT NULL DEFAULT 0,
        processed_until TEXT,
        error_code TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_candidates (
        candidate_id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL,
        candidate_index INTEGER NOT NULL,
        scope_id TEXT NOT NULL,
        scope_identity TEXT NOT NULL,
        fact_type TEXT NOT NULL,
        source_kind TEXT NOT NULL DEFAULT 'tool_observation',
        description TEXT NOT NULL,
        content TEXT NOT NULL,
        why TEXT,
        how_to_apply TEXT,
        evidence_refs TEXT NOT NULL,
        status TEXT NOT NULL,
        relation TEXT,
        decision TEXT,
        reason_code TEXT,
        target_memory_id TEXT,
        memory_id TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE (job_id, candidate_index)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS memory_candidates_scope
    ON memory_candidates (scope_id, status)
    """,
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class JobRecord:
    job_id: str
    run_id: str
    scope_id: str
    scope_identity: str
    first_event_id: str
    last_event_id: str
    extractor_schema: str
    status: JobStatus
    attempt: int
    processed_until: str | None
    error_code: str | None


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    """inbox 里的一条候选；字段与 M5 候选结构一一对应。"""

    candidate_id: str
    job_id: str
    candidate_index: int
    scope_id: str
    scope_identity: str
    fact_type: str
    source_kind: str
    description: str
    content: str
    why: str | None
    how_to_apply: str | None
    evidence_refs: list[str]
    status: CandidateStatus
    relation: Relation | None
    decision: Decision | None
    reason_code: str | None
    target_memory_id: str | None
    memory_id: str | None
    created_at: str
    updated_at: str


class MemoryInbox:
    """job 与候选的持久化 inbox；不含任何 active 事实正文的权威副本。"""

    def __init__(self, path: str | Path, *, max_attempts: int = 2) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_attempts = max(1, max_attempts)
        with self._connect() as conn:
            for statement in _SCHEMA:
                conn.execute(statement)
            columns = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(memory_candidates)").fetchall()
            }
            if "source_kind" not in columns:
                conn.execute(
                    "ALTER TABLE memory_candidates ADD COLUMN source_kind TEXT "
                    "NOT NULL DEFAULT 'tool_observation'"
                )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --- 本机跨进程锁 -------------------------------------------------
    @property
    def lock_root(self) -> Path:
        """锁目录跟着 state 文件走：同一 state 文件的多个实例必须落到同一把锁。"""
        return self.path.with_name(f"{self.path.name}.locks")

    def _id_lock(self, kind: Literal["candidate", "job"], value: str) -> FileLock:
        if not value or not value.strip():
            raise ValueError(f"{kind} id must not be blank")
        digest = hashlib.sha256(value.encode()).hexdigest()[:32]
        directory = self.lock_root / kind
        directory.mkdir(parents=True, exist_ok=True)
        return FileLock(str(directory / f"{digest}.lock"))

    @contextmanager
    def candidate_lock(self, candidate_id: str) -> Iterator[None]:
        """候选确认/拒绝的互斥锁；原始 ID 不进文件名。

        只覆盖候选审批路径（approve/reject）。持锁顺序固定为
        `candidate lock -> operation lock -> scope lock`，不得反向获取。
        """
        with self._id_lock("candidate", candidate_id):
            yield

    @contextmanager
    def job_lock(self, job_id: str) -> Iterator[None]:
        """自动捕获的 job 单飞锁；覆盖 begin → extract → 落库 → finish/fail 整段。

        job 锁不与 candidate lock 嵌套（两条路径互不相干）。
        """
        with self._id_lock("job", job_id):
            yield

    # --- job ---------------------------------------------------------
    def begin_job(
        self,
        *,
        job_id: str,
        run_id: str,
        scope_id: str,
        scope_identity: str,
        first_event_id: str,
        last_event_id: str,
        extractor_schema: str,
    ) -> JobRecord:
        """按 job_id 幂等进入 running；`blocked`/`done` 是终态，不会被重新打开。

        状态机（`max_attempts` 表示模型最多被调用几次，含首次）::

            不存在        -> running(attempt=1)
            failed 有额度 -> running(attempt+1)
            最后一次失败  -> blocked
            blocked/done  -> 原样返回，attempt 不增长
        """
        with self._connect() as conn:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT status, attempt FROM memory_jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        """
                        INSERT INTO memory_jobs (
                            job_id, run_id, scope_id, scope_identity, first_event_id,
                            last_event_id, extractor_schema, status, attempt,
                            processed_until, error_code, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', 1, NULL, NULL, ?, ?)
                        """,
                        (
                            job_id,
                            run_id,
                            scope_id,
                            scope_identity,
                            first_event_id,
                            last_event_id,
                            extractor_schema,
                            _now(),
                            _now(),
                        ),
                    )
                elif str(row["status"]) in {"blocked", "done"}:
                    pass  # 终态：不重开、不增长 attempt
                elif int(row["attempt"]) >= self.max_attempts:
                    # 例如 running 时崩溃：额度已用尽，直接转 blocked。
                    conn.execute(
                        """
                        UPDATE memory_jobs
                        SET status = 'blocked', updated_at = ?
                        WHERE job_id = ?
                        """,
                        (_now(), job_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE memory_jobs
                        SET status = 'running', attempt = attempt + 1, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (_now(), job_id),
                    )
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")
        record = self.get_job(job_id)
        assert record is not None
        return record

    def finish_job(
        self, job_id: str, *, processed_until: str | None, expected_attempt: int
    ) -> bool:
        """只有本 attempt 仍在 running 时才完成并推进水位；返回是否生效。

        条件更新带 attempt 令牌：晚到的 finish 不能改写别的 attempt，也不能把终态
        改回 done。
        """
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE memory_jobs
                SET status = 'done', processed_until = ?, error_code = NULL,
                    updated_at = ?
                WHERE job_id = ? AND status = 'running' AND attempt = ?
                """,
                (processed_until, _now(), job_id, expected_attempt),
            )
            return int(cursor.rowcount or 0) == 1

    def fail_job(
        self, job_id: str, *, error_code: str, expected_attempt: int
    ) -> JobStatus:
        """失败保留范围以便重试；本次 attempt 用尽额度立即 blocked。

        `max_attempts=2` 表示模型最多调用两次，所以第 2 次失败就是 `blocked`。

        只有 `status='running' AND attempt=expected_attempt` 才会被修改：
        晚到的失败不能把 `done` 改回失败，也不能覆盖另一个 attempt。条件不匹配时
        原样返回当前状态；job 不存在时返回 `failed`（不伪装成功）。
        """
        with self._connect() as conn:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT status, attempt FROM memory_jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return "failed"
                current = str(row["status"])
                attempt = int(row["attempt"])
                if current != "running" or attempt != expected_attempt:
                    conn.execute("COMMIT")
                    return current  # type: ignore[return-value]
                status: JobStatus = (
                    "blocked" if attempt >= self.max_attempts else "failed"
                )
                conn.execute(
                    """
                    UPDATE memory_jobs
                    SET status = ?, error_code = ?, updated_at = ?
                    WHERE job_id = ? AND status = 'running' AND attempt = ?
                    """,
                    (status, error_code, _now(), job_id, expected_attempt),
                )
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")
        return status

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memory_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return _job(row) if row is not None else None

    def jobs(self, *, limit: int = 50, scope_id: str | None = None) -> list[JobRecord]:
        query = "SELECT * FROM memory_jobs"
        params: list[Any] = []
        if scope_id is not None:
            query += " WHERE scope_id = ?"
            params.append(scope_id)
        query += " ORDER BY created_at DESC, job_id LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_job(row) for row in rows]

    # --- 候选 ---------------------------------------------------------
    def add_candidates(self, records: Sequence[CandidateRecord]) -> int:
        """按 (job_id, candidate_index) 与 candidate_id 幂等写入；返回新增条数。"""
        added = 0
        with self._connect() as conn:
            for record in records:
                cursor = conn.execute(
                    """
                    INSERT INTO memory_candidates (
                        candidate_id, job_id, candidate_index, scope_id, scope_identity,
                        fact_type, source_kind, description, content, why, how_to_apply,
                        evidence_refs,
                        status, relation, decision, reason_code, target_memory_id,
                        memory_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT DO NOTHING
                    """,
                    (
                        record.candidate_id,
                        record.job_id,
                        record.candidate_index,
                        record.scope_id,
                        record.scope_identity,
                        record.fact_type,
                        record.source_kind,
                        record.description,
                        record.content,
                        record.why,
                        record.how_to_apply,
                        json.dumps(record.evidence_refs, ensure_ascii=False),
                        record.status,
                        record.relation,
                        record.decision,
                        record.reason_code,
                        record.target_memory_id,
                        record.memory_id,
                        record.created_at,
                        record.updated_at,
                    ),
                )
                added += int(cursor.rowcount or 0)
        return added

    def list_candidates(
        self,
        *,
        scope_id: str | None = None,
        status: CandidateStatus | None = None,
        limit: int = 50,
    ) -> list[CandidateRecord]:
        query = "SELECT * FROM memory_candidates"
        conditions: list[str] = []
        params: list[Any] = []
        if scope_id is not None:
            conditions.append("scope_id = ?")
            params.append(scope_id)
        if status is not None:
            conditions.append("status = ?")
            params.append(status)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC, candidate_index LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_candidate(row) for row in rows]

    def get_candidate(self, candidate_id: str) -> CandidateRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memory_candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        return _candidate(row) if row is not None else None

    def settle(
        self,
        candidate_id: str,
        *,
        status: CandidateStatus,
        decision: Decision | None = None,
        relation: Relation | None = None,
        reason_code: str | None = None,
        target_memory_id: str | None = None,
        memory_id: str | None = None,
    ) -> bool:
        """记录确认结果；只有 inbox 中的候选可以被结算，避免重复写入。"""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE memory_candidates
                SET status = ?, decision = ?, relation = ?, reason_code = ?,
                    target_memory_id = ?, memory_id = COALESCE(?, memory_id),
                    updated_at = ?
                WHERE candidate_id = ? AND status = 'inbox'
                """,
                (
                    status,
                    decision,
                    relation,
                    reason_code,
                    target_memory_id,
                    memory_id,
                    _now(),
                    candidate_id,
                ),
            )
            changed = int(cursor.rowcount or 0)
        return changed == 1

    # --- 生命周期 -----------------------------------------------------
    def purge_memory(self, memory_id: str) -> int:
        """删除记忆时清理候选副本（M10）；只按 ID 清理，不做全表重建。"""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM memory_candidates WHERE memory_id = ?", (memory_id,)
            )
            return int(cursor.rowcount or 0)

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            by_status = {
                str(row["status"]): int(row["count"])
                for row in conn.execute(
                    "SELECT status, COUNT(*) AS count FROM memory_candidates GROUP BY status"
                ).fetchall()
            }
            jobs = {
                str(row["status"]): int(row["count"])
                for row in conn.execute(
                    "SELECT status, COUNT(*) AS count FROM memory_jobs GROUP BY status"
                ).fetchall()
            }
        return {"backend": "memory-inbox", "candidates": by_status, "jobs": jobs}


def _job(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        job_id=str(row["job_id"]),
        run_id=str(row["run_id"]),
        scope_id=str(row["scope_id"]),
        scope_identity=str(row["scope_identity"]),
        first_event_id=str(row["first_event_id"]),
        last_event_id=str(row["last_event_id"]),
        extractor_schema=str(row["extractor_schema"]),
        status=str(row["status"]),  # type: ignore[arg-type]
        attempt=int(row["attempt"]),
        processed_until=row["processed_until"],
        error_code=row["error_code"],
    )


def _candidate(row: sqlite3.Row) -> CandidateRecord:
    return CandidateRecord(
        candidate_id=str(row["candidate_id"]),
        job_id=str(row["job_id"]),
        candidate_index=int(row["candidate_index"]),
        scope_id=str(row["scope_id"]),
        scope_identity=str(row["scope_identity"]),
        fact_type=str(row["fact_type"]),
        source_kind=str(row["source_kind"]),
        description=str(row["description"]),
        content=str(row["content"]),
        why=row["why"],
        how_to_apply=row["how_to_apply"],
        evidence_refs=_refs(row["evidence_refs"]),
        status=str(row["status"]),  # type: ignore[arg-type]
        relation=row["relation"],
        decision=row["decision"],
        reason_code=row["reason_code"],
        target_memory_id=row["target_memory_id"],
        memory_id=row["memory_id"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _refs(raw: Any) -> list[str]:
    try:
        value = json.loads(str(raw))
    except (TypeError, ValueError):
        return []
    return [str(item) for item in value] if isinstance(value, list) else []
