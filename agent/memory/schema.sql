-- RAG 索引和运行记录的数据库结构。长期记忆由 OpenViking 持有。
-- 向量列的维度不能作为绑定参数传入，因此由 agent.memory.db.migrate() 填入模板。
-- CLI 使用 build_embedder(settings).dim；已有列只校验，不自动改维度或重建表。

CREATE EXTENSION IF NOT EXISTS vector;

-- -------------------------------------------------------------------- 文档 --
CREATE TABLE IF NOT EXISTS documents (
    id         TEXT PRIMARY KEY,
    source     TEXT NOT NULL,
    document_key TEXT,
    title      TEXT NOT NULL DEFAULT '',
    kind       TEXT NOT NULL DEFAULT 'file',
    checksum   TEXT NOT NULL,
    metadata   JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal     INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   vector({dim}) NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

-- 旧来源不具备新鲜度证明，保留数据但要求重新索引。
ALTER TABLE documents ADD COLUMN IF NOT EXISTS source_digest TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS stale_at TIMESTAMPTZ;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS document_key TEXT;
CREATE INDEX IF NOT EXISTS documents_stale_idx ON documents (stale_at);
UPDATE documents SET stale_at = COALESCE(stale_at, now()) WHERE source_digest IS NULL;

CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);

-- -------------------------------------------------------------------- 运行 --
CREATE TABLE IF NOT EXISTS runs (
    id           TEXT PRIMARY KEY,
    task         TEXT NOT NULL,
    status       TEXT NOT NULL,
    summary      TEXT NOT NULL DEFAULT '',
    iterations   INTEGER NOT NULL DEFAULT 0,
    usd          NUMERIC(10, 6) NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    duration_s   NUMERIC(10, 3) NOT NULL DEFAULT 0,
    payload      JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS runs_created_idx ON runs (created_at DESC);
