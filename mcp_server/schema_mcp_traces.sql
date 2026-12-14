-- Trace table for Agent Bricks MCP tool calls (alpaca_mcp_server.py)
-- Every tool call is recorded here with the agent session ID, the end
-- user, the arguments, the result, and the call duration.
--
-- Session IDs come from the Mcp-Session-Id header that MCP clients (e.g.
-- Agent Bricks) send on every request after the initialize handshake - one
-- unique ID per agent session. When that header is absent (e.g. local
-- runs), the server generates a synthetic "gen-<uuid>" session ID.
--
-- The server also runs this DDL lazily on its first traced call, so the
-- table self-heals if it is dropped.

CREATE TABLE IF NOT EXISTS mcp_traces (
    trace_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id VARCHAR(64) NOT NULL,
    user_email VARCHAR(255),
    tool_name VARCHAR(100) NOT NULL,
    arguments JSONB,
    result JSONB,
    status VARCHAR(20) NOT NULL,  -- 'success' | 'error'
    error_message TEXT,
    duration_ms INTEGER,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- One agent session's full call timeline, newest first
CREATE INDEX IF NOT EXISTS idx_mcp_traces_session ON mcp_traces(session_id, created_at DESC);

-- Usage / latency per tool
CREATE INDEX IF NOT EXISTS idx_mcp_traces_tool ON mcp_traces(tool_name, created_at DESC);
