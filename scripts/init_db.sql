-- Creates the broker's tool catalogue table. Conversation tables are created
-- by the app itself (conversation_store.ensure_schema).
-- The column list matches the contract checked in db.py (Database.test_connection),
-- and VECTOR(256) matches DATABASE_VECTOR_DIMENSIONS in settings.py.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS public.mcp_tools (
    id                      BIGSERIAL PRIMARY KEY,
    server_name             TEXT        NOT NULL,
    tool_name               TEXT        NOT NULL,
    description             TEXT        NOT NULL DEFAULT '',
    input_schema            JSONB       NOT NULL DEFAULT '{}'::jsonb,
    searchable_text         TEXT        NOT NULL DEFAULT '',
    content_hash            TEXT,
    is_read_only            BOOLEAN     NOT NULL DEFAULT TRUE,
    embedding               VECTOR(256),
    embedding_model         TEXT,
    embedding_content_hash  TEXT,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT mcp_tools_server_tool_uk UNIQUE (server_name, tool_name)
);

CREATE INDEX IF NOT EXISTS mcp_tools_embedding_hnsw
    ON public.mcp_tools USING hnsw (embedding vector_cosine_ops);
