"""Authenticated paper-only HTTP API; never imports or calls FYERS order methods."""
import hmac
import os
from flask import Blueprint, jsonify, request
from paper_trading import create_paper_trade, close_paper_trade, list_paper_trades

paper_api = Blueprint("paper_api", __name__)


def _authorized():
    expected = os.getenv("FAYAZ_PAPER_TOKEN", "").strip()
    supplied = request.headers.get("X-FAYAZ-PAPER-TOKEN", "")
    return bool(expected) and hmac.compare_digest(supplied, expected)


@paper_api.before_request
def require_paper_token():
    if not _authorized():
        return jsonify({"ok": False, "error": "Paper API locked. Configure FAYAZ_PAPER_TOKEN in private server environment."}), 403


@paper_api.get("/api/paper/status")
def paper_status():
    trades = list_paper_trades()
    return jsonify({"ok": True, "mode": "PAPER", "orders_enabled": False,
                    "broker_connected": False, "trade_count": len(trades),
                    "open_count": sum(t["status"] == "OPEN" for t in trades)})


@paper_api.get("/api/paper/trades")
def paper_trades():
    return jsonify({"ok": True, "mode": "PAPER", "trades": list_paper_trades(),
                    "orders_enabled": False})


@paper_api.post("/api/paper/trades")
def paper_create():
    data = request.get_json(silent=True) or {}
    try:
        trade = create_paper_trade(
            client_order_id=data.get("client_order_id"),
            symbol=data.get("symbol"),
            option_type=data.get("option_type"),
            quantity=data.get("quantity"),
            entry_price=data.get("entry_price"),
            stop_price=data.get("stop_price"),
            target_price=data.get("target_price"),
        )
        return jsonify({"ok": True, "mode": "PAPER", "trade": trade,
                        "orders_enabled": False}), 201
    except (ValueError, TypeError) as exc:
        return jsonify({"ok": False, "mode": "PAPER", "error": str(exc),
                        "orders_enabled": False}), 400


@paper_api.post("/api/paper/trades/<client_order_id>/close")
def paper_close(client_order_id):
    data = request.get_json(silent=True) or {}
    try:
        trade = close_paper_trade(client_order_id=client_order_id,
                                  exit_price=data.get("exit_price"))
        return jsonify({"ok": True, "mode": "PAPER", "trade": trade,
                        "orders_enabled": False})
    except (ValueError, TypeError) as exc:
        return jsonify({"ok": False, "mode": "PAPER", "error": str(exc),
                        "orders_enabled": False}), 400
