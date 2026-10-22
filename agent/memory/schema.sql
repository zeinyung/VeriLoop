-- 长期记忆和 RAG 索引的数据库结构。
-- 向量列的维度不能作为绑定参数传入，因此由 agent.memory.db.migrate() 填入模板。
-- CLI 使用 build_embedder(settings).dim；已有列只校验，不自动改维度或重建表。

CREATE EXTENSION IF NOT EXISTS vector;

-- -------------------------------------------------------------------- 记忆 --
CREATE TABLE IF NOT EXISTS memories (
    id           TEXT PRIMARY KEY,
    kind         TEXT NOT NULL DEFAULT 'lesson',
    text         TEXT NOT NULL,
    embedding    vector({dim}) NOT NULL,
    metadata     JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    run_id       TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at TIMESTAMPTZ,
    use_count    INTEGER NOT NULL DEFAULT 0
);

-- 使用 HNSW 而不是 ivfflat：在空表上创建的 ivfflat 索引没有经过训练的质心，
-- 在重建前对其进行索引扫描会返回空结果。这些表最初都是空表，因此不适合使用 ivfflat。
CREATE INDEX IF NOT EXISTS memories_embedding_idx
    ON memories USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS memories_kind_idx ON memories (kind);
CREATE INDEX IF NOT EXISTS memories_run_idx  ON memories (run_id);

-- 记忆治理列（P3-1）：只加列、不删列；Mem0 侧把同样字段放 payload。
ALTER TABLE memories ADD COLUMN IF NOT EXISTS scope JSONB NOT NULL DEFAULT '{{}}'::jsonb;
ALTER TABLE memories ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'active';
ALTER TABLE memories ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'tool';
ALTER TABLE memories ADD COLUMN IF NOT EXISTS content_hash TEXT;
ALTER TABLE memories ADD COLUMN IF NOT EXISTS subject TEXT;
ALTER TABLE memories ADD COLUMN IF NOT EXISTS supersedes_id TEXT;
ALTER TABLE memories ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS memories_content_hash_idx ON memories (content_hash);
CREATE INDEX IF NOT EXISTS memories_status_idx ON memories (status);

-- -------------------------------------------------------------------- 文档 --
CREATE TABLE IF NOT EXISTS documents (
    id         TEXT PRIMARY KEY,
    source     TEXT NOT NULL UNIQUE,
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
