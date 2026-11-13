"""OpenViking 后端的最小本地状态：幂等操作结果与墓碑。

SQLite 只保存三类东西，绝不保存第二份 active 事实正文：

* `memory_operations`：一次显式写入/删除的结果，用于重启后重放同一 `operation_id`；
* `memory_tombstones`：物理删除的最小墓碑（ID、scope、操作、时间），用于过滤已删 ID，
  并在备份恢复后重放；
* `memory_scopes`：项目/用户身份到不可读 `scope_key` 的可读映射，便于运维排查。

数据库与 LangGraph checkpoint 私有表完全分离（独立文件）。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS memory_operations (
        operation_id TEXT PRIMARY KEY,
        action TEXT NOT NULL,
        scope_id TEXT NOT NULL,
        memory_id TEXT,
        expected_version INTEGER,
        result TEXT NOT NULL,
        result_version INTEGER,
        error_code TEXT,
        detail TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_tombstones (
        memory_id TEXT PRIMARY KEY,
        scope_id TEXT NOT NULL,
        operation_id TEXT NOT NULL,
        version INTEGER,
        uri TEXT,
        deleted_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_scopes (
        scope_id TEXT PRIMARY KEY,
        identity TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
)


@dataclass(frozen=True, slots=True)
class OperationRecord:
    operation_id: str
    action: str
    scope_id: str
    memory_id: str | None
    expected_version: int | None
    result: str
    result_version: int | None
    error_code: str | None
    detail: str
    created_at: str


@dataclass(frozen=True, slots=True)
class Tombstone:
    memory_id: str
    scope_id: str
    operation_id: str
    version: int | None
    deleted_at: str
    uri: str | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class MemoryStateStore:
    """OpenViking 后端的本地状态库；进程内可共享，跨进程用 SQLite 事务保证一致。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            for statement in _SCHEMA:
                conn.execute(statement)
            columns = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(memory_tombstones)").fetchall()
            }
            if "uri" not in columns:
                conn.execute("ALTER TABLE memory_tombstones ADD COLUMN uri TEXT")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10.0)
        try:
            conn.row_factory = sqlite3.Row
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --- 操作结果 -----------------------------------------------------
    def record_operation(
        self,
        *,
        operation_id: str,
        action: str,
        scope_id: str,
        memory_id: str | None,
        expected_version: int | None,
        result: str,
        result_version: int | None,
        error_code: str | None = None,
        detail: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_operations (
                    operation_id, action, scope_id, memory_id, expected_version,
                    result, result_version, error_code, detail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(operation_id) DO UPDATE SET
                    result = excluded.result,
                    result_version = excluded.result_version,
                    error_code = excluded.error_code,
                    detail = excluded.detail
                """,
                (
                    operation_id,
                    action,
                    scope_id,
                    memory_id,
                    expected_version,
                    result,
                    result_version,
                    error_code,
                    detail,
                    _now(),
                ),
            )

    def get_operation(self, operation_id: str) -> OperationRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memory_operations WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
        if row is None:
            return None
        return OperationRecord(
            operation_id=str(row["operation_id"]),
            action=str(row["action"]),
            scope_id=str(row["scope_id"]),
            memory_id=row["memory_id"],
            expected_version=row["expected_version"],
            result=str(row["result"]),
            result_version=row["result_version"],
            error_code=row["error_code"],
            detail=str(row["detail"] or ""),
            created_at=str(row["created_at"]),
        )

    # --- 墓碑 ---------------------------------------------------------
    def add_tombstone(
        self,
        *,
        memory_id: str,
        scope_id: str,
        operation_id: str,
        version: int | None,
        uri: str | None = None,
    ) -> None:
        """删除前写入最小墓碑；重复写入保持幂等。"""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_tombstones (
                    memory_id, scope_id, operation_id, version, uri, deleted_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO NOTHING
                """,
                (memory_id, scope_id, operation_id, version, uri, _now()),
            )

    def is_tombstoned(self, memory_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM memory_tombstones WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        return row is not None

    def is_tombstoned_in(self, *, memory_id: str, scope_id: str) -> bool:
        """只有同一作用域内的墓碑才算“已经删过”；跨 scope 不能互相顶替。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM memory_tombstones WHERE memory_id = ? AND scope_id = ?",
                (memory_id, scope_id),
            ).fetchone()
        return row is not None

    def tombstoned_ids(self, scope_id: str) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT memory_id FROM memory_tombstones WHERE scope_id = ?", (scope_id,)
            ).fetchall()
        return {str(row["memory_id"]) for row in rows}

    def tombstones(self) -> list[Tombstone]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memory_tombstones ORDER BY deleted_at"
            ).fetchall()
        return [
            Tombstone(
                memory_id=str(row["memory_id"]),
                scope_id=str(row["scope_id"]),
                operation_id=str(row["operation_id"]),
                version=row["version"],
                deleted_at=str(row["deleted_at"]),
                uri=row["uri"],
            )
            for row in rows
        ]

    # --- scope 映射 ---------------------------------------------------
    def remember_scope(self, *, scope_id: str, identity: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_scopes (scope_id, identity, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(scope_id) DO UPDATE SET
                    identity = excluded.identity, updated_at = excluded.updated_at
                """,
                (scope_id, identity, _now()),
            )

    def scope_identity(self, scope_id: str) -> str | None:
        """按 scope_id 取回可读身份，用于从最小墓碑重建 URI。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT identity FROM memory_scopes WHERE scope_id = ?", (scope_id,)
            ).fetchone()
        return str(row["identity"]) if row is not None else None

    def dump(self) -> dict[str, Any]:
        """诊断用快照；不含任何事实正文。"""
        return {
            "path": str(self.path),
            "tombstones": [t.memory_id for t in self.tombstones()],
        }


def parse_detail(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}
