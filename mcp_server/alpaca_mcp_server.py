"""
Alpaca Markets paper-trading MCP server.

Exposes paper-trading tools over MCP (Model Context Protocol) so a
Databricks Agent Bricks agent can call them like any other tool:
    - get_quote(symbol)
    - stage_trade(account_id, symbol, side, quantity) - look up the cost of a
      proposed trade, summarize it, and return a one-time 5-digit
      confirmation code. Does NOT place an order.
    - execute_trade(account_id, symbol, side, quantity, confirmation_code) -
      place the order, but only if a valid confirmation code from stage_trade
      for the exact same trade is supplied back.
    - get_positions(account_id)
    - get_account_summary(account_id)
    - get_order_history(account_id, limit)
    - get_balance(account_id)
    - get_current_user()

Every tool call is traced to the mcp_traces Lakebase table (session ID
from the Mcp-Session-Id header, end user email, arguments, result, and
duration) - see schema_mcp_traces.sql and the tracing section below.

These tools are backed by Alpaca Markets' real, hosted paper-trading
account (see alpaca_broker.py), so students can safely wire an Agent
Bricks agent to place real (but fake-money) trades without a real
brokerage account or risk of real money moving. account_id is accepted
for signature compatibility but is not used to select an account - Alpaca
paper trading is one account per API key pair.

Swap-in-a-real-broker note: to point this at a different broker instead,
keep the same 5 tool signatures below and replace the alpaca_broker.*
calls inside each tool with calls to that broker's SDK/API - the MCP
surface for the agent does not need to change. The original Lakebase-
simulated engine is preserved in paper_broker.py for reference.

Deploy this as its own Databricks App (same app.yaml + FastMCP entrypoint
pattern documented at
https://docs.databricks.com/aws/en/agents/mcp-tools/custom-mcp), separate
from the dashboard app, so an Agent Bricks agent (or any MCP client) can
register its URL as an external MCP server.

Run locally:
    python alpaca_mcp_server.py
"""

import functools
import inspect
import json
import logging
import os
import random
import time
import uuid
from contextvars import ContextVar
from threading import Lock

from fastmcp import FastMCP
from sentence_transformers import SentenceTransformer
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

import alpaca_broker
import massive_broker
import lakebase

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("alpaca-mcp-server")

# Load embedding model once at startup
_embedding_model = None

def get_embedding_model():
    """Lazy-load the embedding model (expensive operation, only on first use)."""
    global _embedding_model
    if _embedding_model is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model

# Table names from environment variables
NEWS_TABLE_NAME = os.environ.get("NEWS_TABLE_NAME", "ticker_news_documents")
EMBEDDINGS_TABLE_NAME = os.environ.get("EMBEDDINGS_TABLE_NAME", "ticker_news_embeddings")
CHUNK_EMBEDDINGS_TABLE_NAME = os.environ.get("CHUNK_EMBEDDINGS_TABLE_NAME", "ticker_news_chunk_embeddings")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Context variable to store request headers for accessing end-user identity
_request_context: ContextVar[dict] = ContextVar('request_context', default={})


def _get_end_user_email() -> str:
    """Get the actual end user's email from request headers, or fallback to service principal."""
    # Try to get from X-Forwarded-User header (Databricks App context)
    headers = _request_context.get()
    forwarded_user = headers.get('x-forwarded-user')
    if forwarded_user:
        return forwarded_user
    
    # Fallback: use service principal (local development or non-App contexts)
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    return w.current_user.me().user_name or 'zach@dataexpert.io'


mcp = FastMCP("alpaca-paper-trading")


# --- MCP call tracing --------------------------------------------------------
# Every tool call is recorded to the mcp_traces Lakebase table with the agent
# session ID, the end user, the tool name, the arguments, the result, and
# the duration. Sessions are identified by the Mcp-Session-Id header that
# MCP clients (e.g. Agent Bricks) send on every request after the initialize
# handshake - one unique ID per agent session. When the header is absent
# (e.g. local runs), a synthetic session ID is generated instead.
# Trace failures are logged but never break the tool call itself.

TRACE_TABLE_NAME = os.environ.get("TRACE_TABLE_NAME", "mcp_traces")
_MAX_TRACE_JSON_CHARS = 16000
_trace_table_ready = False


def _get_session_id() -> str:
    """Unique ID for the current agent session.

    Prefers the Mcp-Session-Id header (issued once per agent session during
    the MCP initialize handshake and echoed on every subsequent request);
    falls back to a generated unique ID when the header is not available.
    """
    session_id = _request_context.get().get('mcp-session-id')
    if session_id:
        return session_id
    return f"gen-{uuid.uuid4().hex[:12]}"


def _get_end_user_email_safe() -> str | None:
    """End user email from request headers, or None. Never raises."""
    headers = _request_context.get()
    return headers.get('x-forwarded-user') or headers.get('x-forwarded-email')


def _ensure_trace_table() -> None:
    """Create the mcp_traces table on first use (idempotent, self-healing)."""
    global _trace_table_ready
    if _trace_table_ready:
        return
    lakebase.run_write(f"""
        CREATE TABLE IF NOT EXISTS {TRACE_TABLE_NAME} (
            trace_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            session_id VARCHAR(64) NOT NULL,
            user_email VARCHAR(255),
            tool_name VARCHAR(100) NOT NULL,
            arguments JSONB,
            result JSONB,
            status VARCHAR(20) NOT NULL,
            error_message TEXT,
            duration_ms INTEGER,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    lakebase.run_write(
        f"CREATE INDEX IF NOT EXISTS idx_{TRACE_TABLE_NAME}_session "
        f"ON {TRACE_TABLE_NAME}(session_id, created_at DESC)"
    )
    lakebase.run_write(
        f"CREATE INDEX IF NOT EXISTS idx_{TRACE_TABLE_NAME}_tool "
        f"ON {TRACE_TABLE_NAME}(tool_name, created_at DESC)"
    )
    _trace_table_ready = True


def _record_trace(
    session_id: str,
    user_email: str | None,
    tool_name: str,
    arguments: dict,
    result,
    status: str,
    error_message: str | None,
    duration_ms: int,
) -> None:
    """Persist one trace row. Failures are logged, never raised."""
    try:
        _ensure_trace_table()
        arguments_json = json.dumps(arguments, default=str)[:_MAX_TRACE_JSON_CHARS]
        result_json = (
            json.dumps(result, default=str)[:_MAX_TRACE_JSON_CHARS]
            if result is not None
            else None
        )
        lakebase.run_write(
            f"""
            INSERT INTO {TRACE_TABLE_NAME}
                (session_id, user_email, tool_name, arguments, result,
                 status, error_message, duration_ms)
            VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s)
            """,
            (
                session_id,
                user_email,
                tool_name,
                arguments_json,
                result_json,
                status,
                error_message,
                duration_ms,
            ),
        )
    except Exception:
        logger.exception(f"Failed to record MCP trace for tool {tool_name}")


def trace_calls(fn):
    """Decorator that traces an MCP tool call into Lakebase.

    Stack it directly under @mcp.tool:
        @mcp.tool
        @trace_calls
        def my_tool(...): ...

    Preserves the wrapped function's signature (so the MCP tool schema is
    built from the original parameters, not the wrapper's *args/**kwargs)
    and records arguments, result, status, and duration per call.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        session_id = _get_session_id()
        user_email = _get_end_user_email_safe()
        call_args = {"args": list(args), "kwargs": kwargs}
        started = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        except Exception as e:
            _record_trace(
                session_id, user_email, fn.__name__, call_args,
                None, "error", str(e),
                round((time.perf_counter() - started) * 1000),
            )
            raise
        status = "success"
        error_message = None
        if isinstance(result, dict) and result.get("status") == "error":
            status = "error"
            error_message = result.get("message")
        _record_trace(
            session_id, user_email, fn.__name__, call_args,
            result, status, error_message,
            round((time.perf_counter() - started) * 1000),
        )
        return result

    # Keep the MCP tool schema identical to the undecorated function's
    wrapper.__signature__ = inspect.signature(fn)
    return wrapper


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Middleware to capture HTTP headers containing end-user identity."""
    async def dispatch(self, request: Request, call_next):
        # Capture headers that Databricks injects with user identity, plus
        # the MCP session header (one unique ID per agent session, issued
        # during the MCP initialize handshake and sent on every call after)
        headers = {
            'x-forwarded-user': request.headers.get('x-forwarded-user'),
            'x-forwarded-email': request.headers.get('x-forwarded-email'),
            'mcp-session-id': request.headers.get('mcp-session-id'),
        }
        _request_context.set(headers)
        response = await call_next(request)
        return response


@mcp.tool
@trace_calls
def get_quote(symbol: str) -> dict:
    """
    Get the latest real quote for a stock ticker symbol from Massive.com.

    Args:
        symbol: Stock ticker symbol, e.g. "AAPL".

    Returns:
        A dict with symbol, price, as_of (ISO timestamp), volume, change, and change_percent.
    """
    return massive_broker.get_quote(symbol)


# --- Two-step trade confirmation ------------------------------------------
# stage_trade() looks up the live cost of a proposed trade and returns a
# summary plus a random 5-digit confirmation code. execute_trade() refuses to
# submit anything unless the user supplies back a code that was issued by a
# stage_trade() call for the exact same trade. Codes are single-use and expire
# after 10 minutes. State is in-memory (this server runs as a single
# Databricks App process); it resets on restart.

_STAGED_TRADE_TTL_SECONDS = 600
_staged_trades: dict = {}
_staged_trades_lock = Lock()


def _validate_trade_params(symbol: str, side: str, quantity: float) -> tuple[str, str, float]:
    """Normalize and validate the trade parameters shared by both tools."""
    symbol = symbol.strip().upper()
    side = side.strip().upper()
    quantity = float(quantity)
    if side not in ("BUY", "SELL"):
        raise ValueError(f"side must be 'BUY' or 'SELL', got {side!r}")
    if quantity <= 0:
        raise ValueError(f"quantity must be positive, got {quantity!r}")
    return symbol, side, quantity


def _consume_staged_trade(confirmation_code: str, symbol: str, side: str, quantity: float) -> dict:
    """Pop and validate the staged trade matching this confirmation code."""
    code = confirmation_code.strip()
    with _staged_trades_lock:
        staged = _staged_trades.pop(code, None)
    if staged is None:
        raise ValueError(
            "Unknown or already-used confirmation code. Call stage_trade first, "
            "then pass back the 5-digit confirmation_code it returned."
        )
    if time.time() - staged["staged_at"] > _STAGED_TRADE_TTL_SECONDS:
        raise ValueError(
            "Confirmation code has expired (older than 10 minutes). "
            "Call stage_trade again to get a fresh code."
        )
    if (symbol, side, quantity) != (staged["symbol"], staged["side"], staged["quantity"]):
        raise ValueError(
            "Confirmation code does not match this trade - it was issued for "
            f"{staged['side']} {staged['quantity']} {staged['symbol']}. "
            "Call stage_trade again for the new trade."
        )
    return staged


@mcp.tool
@trace_calls
def stage_trade(account_id: str, symbol: str, side: str, quantity: float) -> dict:
    """
    Stage a proposed paper trade WITHOUT executing it: look up the live
    quote, estimate the total cost, and return a summary plus a one-time
    5-digit confirmation code.

    No order is placed by this tool. To actually place the trade, the user
    must call execute_trade with the exact same account_id, symbol, side,
    and quantity, plus the confirmation_code returned here.

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account (Alpaca paper trading is one account per
            API key pair).
        symbol: Stock ticker symbol, e.g. "AAPL".
        side: "BUY" or "SELL".
        quantity: Number of shares to trade (must be positive).

    Returns:
        A dict with the trade summary (symbol, side, quantity, quote,
        estimated_cost) and a one-time 5-digit confirmation_code.
    """
    try:
        symbol, side, quantity = _validate_trade_params(symbol, side, quantity)

        quote = massive_broker.get_quote(symbol)
        price = quote.get("price")
        estimated_cost = round(price * quantity, 2) if price is not None else None

        confirmation_code = f"{random.randint(0, 99999):05d}"
        with _staged_trades_lock:
            _staged_trades[confirmation_code] = {
                "account_id": account_id,
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "staged_at": time.time(),
            }

        return {
            "status": "staged",
            "message": (
                f"Proposed trade: {side} {quantity} {symbol} at ~${price}/share "
                f"= ~${estimated_cost:,} total. NOT yet placed."
            ),
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "quote": quote,
            "estimated_cost": estimated_cost,
            "confirmation_code": confirmation_code,
            "instructions": (
                "Trade NOT executed. Review the summary above. To place it, call "
                "execute_trade with these exact parameters and this confirmation_code. "
                "The code is single-use and expires in 10 minutes."
            ),
        }
    except ValueError as e:
        return {"status": "error", "message": str(e)}


@mcp.tool
@trace_calls
def execute_trade(
    account_id: str,
    symbol: str,
    side: str,
    quantity: float,
    confirmation_code: str,
) -> dict:
    """
    Place a real market order (paper trade) - BUY or SELL - against the
    configured Alpaca paper trading account, but ONLY if a valid one-time
    confirmation code is supplied. Codes are issued by stage_trade for the
    exact same trade (same symbol, side, and quantity) and expire after
    10 minutes.

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account (Alpaca paper trading is one account per
            API key pair).
        symbol: Stock ticker symbol, e.g. "AAPL". Must match the staged trade.
        side: "BUY" or "SELL". Must match the staged trade.
        quantity: Number of shares to trade (must be positive). Must match
            the staged trade.
        confirmation_code: The 5-digit code returned by stage_trade for
            this trade.

    Returns:
        A dict describing the order (id, symbol, side, quantity,
        price, notional, status, created_at), or an error dict if the
        code is missing, expired, already used, or does not match.
    """
    try:
        symbol, side, quantity = _validate_trade_params(symbol, side, quantity)
        _consume_staged_trade(confirmation_code, symbol, side, quantity)
        return alpaca_broker.place_order(account_id, symbol, side, quantity)
    except ValueError as e:
        return {"status": "error", "message": str(e)}


@mcp.tool
@trace_calls
def get_positions(account_id: str) -> list[dict]:
    """
    Get all open positions for the Alpaca paper trading account.

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account.

    Returns:
        A list of dicts, each with symbol, quantity, avg_cost, updated_at.
    """
    return alpaca_broker.get_positions(account_id)


@mcp.tool
@trace_calls
def get_account_summary(account_id: str) -> dict:
    """
    Get a full account summary for the Alpaca paper trading account: cash
    balance, open positions marked-to-market, total market value, and
    total equity (cash + market value).

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account.

    Returns:
        A dict with account_id, cash_balance, positions, market_value,
        total_equity.
    """
    return alpaca_broker.get_account_summary(account_id)


@mcp.tool
@trace_calls
def get_order_history(account_id: str, limit: int = 50) -> list[dict]:
    """
    Get recent orders for the Alpaca paper trading account, most recent first.

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account.
        limit: Max number of orders to return (default 50).

    Returns:
        A list of dicts, each with id, symbol, side, quantity, price,
        notional, status, created_at.
    """
    return alpaca_broker.get_order_history(account_id, limit)


@mcp.tool
@trace_calls
def get_balance(account_id: str) -> dict:
    """
    Get the current cash balance and buying power for the Alpaca paper 
    trading account.

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account.

    Returns:
        A dict with account_id, cash_balance, buying_power, and currency.
    """
    return alpaca_broker.get_account_summary(account_id)


@mcp.tool
@trace_calls
def get_current_user() -> dict:
    """
    Get information about the currently authenticated end user accessing the MCP server.
    
    When running as a Databricks App, this returns the actual end user making the
    request (from X-Forwarded-User header), not the service principal running the app.

    Returns:
        A dict with user_name (email from X-Forwarded-User header), 
        forwarded_email, and source ("request_header" or "service_principal").
    """
    try:
        # First, try to get the end user from the request headers
        # Databricks injects X-Forwarded-User with the actual user's email
        headers = _request_context.get()
        forwarded_user = headers.get('x-forwarded-user')
        forwarded_email = headers.get('x-forwarded-email')
        
        if forwarded_user:
            return {
                "status": "success",
                "user_name": forwarded_user,
                "forwarded_email": forwarded_email,
                "source": "request_header",
            }
        
        # Fallback: return the service principal if headers aren't available
        # (e.g., when running locally or in non-App contexts)
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        user = w.current_user.me()
        return {
            "status": "success",
            "user_name": user.user_name,
            "display_name": user.display_name,
            "active": user.active,
            "source": "service_principal",
        }
    except Exception as e:
        logger.exception("Failed to get current user")
        return {
            "status": "error",
            "message": f"Failed to get current user: {str(e)}",
        }


@mcp.tool
@trace_calls
def add_to_watchlist(symbol: str, email: str) -> dict:
    """
    Add a stock to the watchlist by fetching its current quote from Massive.com
    and storing it in the Lakebase watchlist table.
    
    Args:
        symbol: Stock ticker symbol, e.g. "AAPL".
        email: End user's email to associate the watchlist entry with.
    
    Returns:
        A dict with the quote data and confirmation that it was added to the watchlist.
    """
    try:
        user_email = email
        
        # Get quote from Massive.com
        quote = massive_broker.get_quote(symbol)
        
        # Store in Lakebase watchlist table
        sql = """
        INSERT INTO watchlist (email, symbol, latest_price, updated_at)
        VALUES (%s, %s, %s, NOW())
        ON CONFLICT (email, symbol) 
        DO UPDATE SET 
            latest_price = EXCLUDED.latest_price,
            updated_at = NOW()
        """
        
        lakebase.run_write(
            sql,
            (
                user_email,
                quote["symbol"],
                quote["price"]
            ),
        )
        
        return {
            "status": "success",
            "message": f"Added {symbol} to watchlist for {user_email}",
            "user_email": user_email,
            "quote": quote,
        }
    except Exception as e:
        logger.exception(f"Failed to add {symbol} to watchlist")
        return {
            "status": "error",
            "message": f"Failed to add {symbol} to watchlist: {str(e)}",
        }


@mcp.tool
@trace_calls
def get_watchlist(email: str, limit: int = 100) -> dict:
    """
    Retrieve all stocks in the given user's watchlist from Lakebase.
    
    Args:
        email: End user's email whose watchlist to retrieve.
        limit: Maximum number of entries to return (default: 100).
    
    Returns:
        A dict with watchlist entries sorted by most recently added.
    """
    try:
        sql = """
        SELECT 
            symbol,
            latest_price,
            updated_at
        FROM watchlist
        WHERE email = %s
        LIMIT %s
        """
        
        rows = lakebase.run_query(sql, (email, limit))
        
        return {
            "status": "success",
            "user_email": email,
            "count": len(rows),
            "watchlist": rows,
        }
    except Exception as e:
        logger.exception(f"Failed to retrieve watchlist")
        return {
            "status": "error",
            "message": f"Failed to retrieve watchlist: {str(e)}",
        }


@mcp.tool
@trace_calls
def remove_from_watchlist(symbol: str) -> dict:
    """
    Remove a stock from the authenticated user's watchlist.
    
    Uses the authenticated user's email as the user_id.
    
    Args:
        symbol: Stock ticker symbol to remove, e.g. "AAPL".
    
    Returns:
        A dict with status and confirmation message.
    """
    try:
        # Get the actual end user's email (not the service principal)
        user_email = _get_end_user_email()
        
        symbol = symbol.strip().upper()
        
        sql = """
        DELETE FROM watchlist
        WHERE email = %s AND symbol = %s
        """
        
        rows_affected = lakebase.run_write(sql, (user_email, symbol))
        
        if rows_affected > 0:
            return {
                "status": "success",
                "message": f"Removed {symbol} from watchlist",
                "symbol": symbol,
                "user_email": user_email,
            }
        else:
            return {
                "status": "not_found",
                "message": f"{symbol} was not in the watchlist",
                "symbol": symbol,
                "user_email": user_email,
            }
    except Exception as e:
        logger.exception(f"Failed to remove {symbol} from watchlist")
        return {
            "status": "error",
            "message": f"Failed to remove {symbol} from watchlist: {str(e)}",
        }


@mcp.tool
@trace_calls
def vector_search(query: str, limit: int = 10, search_chunks: bool = True) -> dict:
    """
    Semantic search over ticker news using vector embeddings.
    
    Accepts a text query, computes its embedding, and returns the most similar
    documents and chunks from Lakebase using pgvector's cosine similarity.
    
    Args:
        query: Natural language search query (e.g. "tech company earnings")
        limit: Maximum number of results to return (default 10)
        search_chunks: Whether to search chunk-level embeddings in addition to documents
    
    Returns:
        A dict with query, documents, chunks, and model name
    """
    if not query or not query.strip():
        return {"error": "Query text is required"}
    
    try:
        # Compute embedding for the query
        model = get_embedding_model()
        query_embedding = model.encode(query)
        
        # Convert to list for JSON serialization and postgres array format
        embedding_list = query_embedding.tolist()
        
        # Search document-level embeddings
        doc_results = lakebase.run_query(
            f"""
            SELECT 
                e.id,
                e.ticker,
                e.title,
                e.published_utc,
                e.model_name,
                1 - (e.embedding <=> %s::vector) as similarity,
                d.description,
                d.article_url,
                d.sentiment
            FROM {EMBEDDINGS_TABLE_NAME} e
            LEFT JOIN {NEWS_TABLE_NAME} d ON e.id = d.id
            ORDER BY e.embedding <=> %s::vector
            LIMIT %s
            """,
            (str(embedding_list), str(embedding_list), limit),
        )
        
        chunk_results = []
        if search_chunks:
            # Search chunk-level embeddings
            chunk_results = lakebase.run_query(
                f"""
                SELECT 
                    c.id,
                    c.article_id,
                    c.ticker,
                    c.chunk_index,
                    c.chunk_text,
                    c.model_name,
                    1 - (c.embedding <=> %s::vector) as similarity,
                    d.title,
                    d.article_url,
                    d.published_utc
                FROM {CHUNK_EMBEDDINGS_TABLE_NAME} c
                LEFT JOIN {NEWS_TABLE_NAME} d ON c.article_id = d.id
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (str(embedding_list), str(embedding_list), limit),
            )
        
        return {
            "query": query,
            "documents": doc_results,
            "chunks": chunk_results,
            "model": EMBEDDING_MODEL
        }
        
    except Exception as e:
        logger.exception("Vector search failed")
        return {"error": str(e)}


if __name__ == "__main__":
    # Add middleware to capture request headers for end-user identity
    # This must be done before mcp.run() is called
    if hasattr(mcp, 'app') and mcp.app is not None:
        mcp.app.add_middleware(RequestContextMiddleware)
    
    # Databricks Apps route external HTTP traffic to this port via app.yaml;
    # streamable-http is the transport Databricks' MCP client/gateway expects
    # (see the "Host your own MCP" doc linked in the module docstring above).
    port = int(os.getenv("DATABRICKS_APP_PORT", os.getenv("PORT", 8000)))
    mcp.run(transport="http", host="0.0.0.0", port=port)
