-- Session / intent / call-kind / prefix-hash correlation telemetry on
-- llm_context. Only identifiers and a 16-hex-char SHA-256 prefix over the
-- canonical System + Tools bytes are stored — never any prompt or tool content.
ALTER TABLE llm_context
    ADD COLUMN IF NOT EXISTS session_id  TEXT NOT NULL DEFAULT '';
ALTER TABLE llm_context
    ADD COLUMN IF NOT EXISTS intent_id   BIGINT;
ALTER TABLE llm_context
    ADD COLUMN IF NOT EXISTS call_kind   TEXT NOT NULL DEFAULT '';
ALTER TABLE llm_context
    ADD COLUMN IF NOT EXISTS prefix_hash TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS idx_llm_context_task_session_ts ON llm_context (task_id, session_id, ts);
