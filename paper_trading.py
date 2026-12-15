"""SQLite-backed paper trading ledger. This module never connects to a broker."""
import os
import sqlite3
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from decimal import Decimal, InvalidOperation

MAX_RISK_PER_TRADE = Decimal("50")
MAX_DAILY_LOSS = Decimal("150")
MAX_TRADES_PER_DAY = 2
MAX_CONSECUTIVE_LOSSES = 2


def _decimal(value, name):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"{name} must be numeric")
    if not result.is_finite():
        raise ValueError(f"{name} must be finite")
    return result


def _connect(db_path):
    conn = sqlite3.connect(db_path, timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def initialize(db_path=None):
    path = db_path or os.getenv("FAYAZ_PAPER_DB_PATH", "fayaz_paper.sqlite3")
    with _connect(path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_order_id TEXT NOT NULL UNIQUE,
                symbol TEXT NOT NULL,
                option_type TEXT NOT NULL CHECK(option_type IN ('CE','PE')),
                quantity INTEGER NOT NULL CHECK(quantity > 0),
                entry_price TEXT NOT NULL,
                stop_price TEXT NOT NULL,
                target_price TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('OPEN','CLOSED')),
                exit_price TEXT,
                realized_pnl TEXT,
                trade_date TEXT NOT NULL,
                created_at TEXT NOT NULL,
                closed_at TEXT
            )
        """)
    return path


def _stats(conn, trade_day):
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM paper_trades WHERE trade_date=?", (trade_day,)
    ).fetchone()
    pnl_rows = conn.execute(
        "SELECT realized_pnl FROM paper_trades WHERE trade_date=? AND status='CLOSED'",
        (trade_day,)
    ).fetchall()
    daily_pnl = sum((Decimal(item["realized_pnl"]) for item in pnl_rows), Decimal("0"))
    losses = conn.execute(
        "SELECT realized_pnl FROM paper_trades WHERE status='CLOSED' ORDER BY closed_at DESC, id DESC LIMIT 20"
    ).fetchall()
    streak = 0
    for item in losses:
        if Decimal(item["realized_pnl"]) < 0:
            streak += 1
        else:
            break
    return int(row["n"]), daily_pnl, streak


def create_paper_trade(*, client_order_id, symbol, option_type, quantity,
                       entry_price, stop_price, target_price, db_path=None,
                       trade_day=None):
    """Create a simulated OPEN trade after risk checks; no broker API is called."""
    path = initialize(db_path)
    day = trade_day or datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()
    if not isinstance(client_order_id, str) or not client_order_id.strip():
        raise ValueError("client_order_id is required")
    if not isinstance(symbol, str) or not symbol.startswith("NSE:") or not symbol.endswith(option_type):
        raise ValueError("NSE symbol must match CE/PE option type")
    if option_type not in ("CE", "PE"):
        raise ValueError("Only CE and PE paper trades are supported")
    if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
        raise ValueError("quantity must be a positive integer")
    entry = _decimal(entry_price, "entry_price")
    stop = _decimal(stop_price, "stop_price")
    target = _decimal(target_price, "target_price")
    if entry <= 0 or stop <= 0 or target <= entry or stop >= entry:
        raise ValueError("Require positive prices with stop < entry < target")
    risk = (entry - stop) * quantity
    if risk <= 0 or risk > MAX_RISK_PER_TRADE:
        raise ValueError("Paper trade risk must be between ₹0 and ₹50")
    conn = _connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        trades, pnl, streak = _stats(conn, day)
        if trades >= MAX_TRADES_PER_DAY:
            raise ValueError("Daily paper trade limit of 2 reached")
        if pnl <= -MAX_DAILY_LOSS or -pnl + risk > MAX_DAILY_LOSS:
            raise ValueError("Paper trade would breach ₹150 daily loss limit")
        if streak >= MAX_CONSECUTIVE_LOSSES:
            raise ValueError("Paper trading stopped after 2 consecutive losses")
        created = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO paper_trades(client_order_id,symbol,option_type,quantity,entry_price,stop_price,target_price,status,trade_date,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (client_order_id.strip(), symbol, option_type, quantity, str(entry), str(stop),
             str(target), "OPEN", day, created)
        )
        row = conn.execute("SELECT * FROM paper_trades WHERE client_order_id=?", (client_order_id.strip(),)).fetchone()
        conn.commit()
        return dict(row)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def close_paper_trade(*, client_order_id, exit_price, db_path=None):
    """Close a simulated trade and record realized P&L."""
    path = initialize(db_path)
    exit_value = _decimal(exit_price, "exit_price")
    if exit_value <= 0:
        raise ValueError("exit_price must be positive")
    conn = _connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM paper_trades WHERE client_order_id=?", (client_order_id,)).fetchone()
        if row is None:
            raise ValueError("Paper trade not found")
        if row["status"] != "OPEN":
            raise ValueError("Paper trade is already closed")
        pnl = (exit_value - Decimal(row["entry_price"])) * int(row["quantity"])
        closed = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "UPDATE paper_trades SET status='CLOSED', exit_price=?, realized_pnl=?, closed_at=? WHERE client_order_id=?",
            (str(exit_value), str(pnl), closed, client_order_id)
        )
        result = conn.execute("SELECT * FROM paper_trades WHERE client_order_id=?", (client_order_id,)).fetchone()
        conn.commit()
        return dict(result)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_paper_trades(db_path=None):
    path = initialize(db_path)
    with _connect(path) as conn:
        rows = conn.execute("SELECT * FROM paper_trades ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]
