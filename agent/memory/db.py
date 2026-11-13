"""Postgres 连接层。

向量以字面量形式发送并通过 `::vector` 转换，而不是经过适配器。这样既能减少依赖，
更重要的是，日志中记录的 SQL 就是真正执行的 SQL。
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agent.errors import StoreError

log = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def vector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{v:.7g}" for v in vec) + "]"


@contextmanager
def connect(url: str) -> Iterator[Any]:
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover - 依赖已经在项目中声明
        raise StoreError("psycopg is not installed; run `pip install -r requirements.txt`") from exc

    try:
        conn = psycopg.connect(url, autocommit=True, connect_timeout=5)
    except Exception as exc:  # noqa: BLE001 - psycopg 在此可能抛出多种异常
        raise StoreError(f"cannot reach postgres at {_redact(url)}: {exc}") from exc
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def transaction(url: str) -> Iterator[Any]:
    """在同一连接中显式提交或回滚一组写入，并在退出时关闭连接。"""
    with connect(url) as conn, conn.transaction():
        yield conn


def is_available(url: str) -> bool:
    try:
        with connect(url) as conn:
            conn.execute("SELECT 1")
        return True
    except StoreError:
        return False


def migrate(url: str, dim: int) -> list[str]:
    """按 embedder 维度幂等建表；已有列不匹配时先失败，不改动现存数据。"""
    applied: list[str] = []
    with transaction(url) as conn:
        _validate_dimensions(conn, dim, require_tables=False)
        sql = SCHEMA_PATH.read_text(encoding="utf-8").format(dim=dim)
        for statement in _split(sql):
            conn.execute(statement)
            applied.append(_label(statement))
        _migrate_document_keys(conn)
        applied.append("migrate document identity")
        _validate_dimensions(conn, dim, require_tables=True)
    log.info("migration applied %d statements", len(applied))
    return applied


def _migrate_document_keys(conn: Any) -> None:
    """原位回填身份，保留文档主键与 chunk 关联；冲突时回滚整个迁移。"""
    from agent.rag.identity import absolute_source_root, document_key

    rows = conn.execute(
        "SELECT id, source, kind, metadata, document_key FROM documents FOR UPDATE"
    ).fetchall()
    keys: set[str] = set()
    for doc_id, source, kind, metadata, existing in rows:
        key = existing or document_key(source, kind, metadata, legacy_id=doc_id)
        if key in keys:
            raise StoreError(
                "conflicting document identities in existing index; migration rolled back"
            )
        keys.add(key)
        if existing is None:
            legacy_file = kind == "file" and not absolute_source_root(
                (metadata or {}).get("source_root")
            )
            conn.execute(
                "UPDATE documents SET document_key=%s, "
                "stale_at=CASE WHEN %s "
                "THEN COALESCE(stale_at, now()) ELSE stale_at END WHERE id=%s",
                (key, legacy_file, doc_id),
            )
    conn.execute("ALTER TABLE documents ALTER COLUMN document_key SET NOT NULL")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS documents_document_key_idx ON documents (document_key)"
    )
    conn.execute("ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_source_key")


def validate_dimensions(url: str, dim: int) -> None:
    """运行前核对代码块向量列，阻止不匹配的模型写入。"""
    with connect(url) as conn:
        _validate_dimensions(conn, dim, require_tables=True)


def _validate_dimensions(conn: Any, dim: int, *, require_tables: bool) -> None:
    if type(dim) is not int or dim <= 0:
        raise StoreError("Embedding dimension must be a positive integer")
    rows = conn.execute(
        """
        SELECT expected.table_name, c.oid, a.atttypmod, t.typname
        FROM (VALUES ('chunks')) AS expected(table_name)
        LEFT JOIN pg_catalog.pg_class c ON c.oid = to_regclass(expected.table_name)
        LEFT JOIN pg_catalog.pg_attribute a
          ON a.attrelid = c.oid AND a.attname = 'embedding' AND NOT a.attisdropped
        LEFT JOIN pg_catalog.pg_type t ON t.oid = a.atttypid
        ORDER BY expected.table_name
        """
    ).fetchall()
    for table, table_oid, actual_dim, type_name in rows:
        if table_oid is None and not require_tables:
            continue
        if table_oid is None or type_name != "vector":
            raise StoreError(
                f"Missing vector column {table}.embedding; run aca migrate against "
                "the project database."
            )
        if actual_dim != dim:
            raise StoreError(
                f"Vector dimension mismatch for {table}.embedding: "
                f"database={actual_dim}, embedder={dim}. "
                "Select a matching ACA_EMBEDDING_DIM/model, or back up data and "
                "re-embed existing rows before an explicit ALTER TABLE and index rebuild. "
                "No automatic dimension conversion is performed."
            )


def _split(sql: str) -> list[str]:
    lines = [ln for ln in sql.splitlines() if not ln.strip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def _label(statement: str) -> str:
    return " ".join(statement.split()[:4])


def _redact(url: str) -> str:
    if "@" not in url:
        return url
    scheme, _, rest = url.partition("://")
    _, _, host = rest.partition("@")
    return f"{scheme}://***@{host}"
