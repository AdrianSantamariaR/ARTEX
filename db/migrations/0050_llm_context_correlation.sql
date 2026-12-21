-- Session / intent / call-kind / prefix-hash correlation telemetry on
-- llm_context. Only identifiers and a 16-hex-char SHA-256 prefix over the
-- canonical System + Tools bytes are stored — never any prompt or tool content.
-- Metadata-only column additions (no index build inside this transaction, so
-- live llm_context writes are never blocked behind an ACCESS EXCLUSIVE lock).
ALTER TABLE llm_context
    ADD COLUMN IF NOT EXISTS session_id  TEXT NOT NULL DEFAULT '';
ALTER TABLE llm_context
    ADD COLUMN IF NOT EXISTS intent_id   BIGINT;
ALTER TABLE llm_context
    ADD COLUMN IF NOT EXISTS call_kind   TEXT NOT NULL DEFAULT '';
ALTER TABLE llm_context
    ADD COLUMN IF NOT EXISTS prefix_hash TEXT NOT NULL DEFAULT '';
