import os, secrets, threading
from datetime import datetime, timezone
from urllib.parse import urlencode
from flask import Flask, jsonify, redirect, request, send_from_directory
from fyers_apiv3 import fyersModel
from fyers_apiv3.FyersWebsocket import data_ws

app = Flask(__name__)
APP_ID = os.getenv("FYERS_APP_ID", "").strip()
APP_SECRET = os.getenv("FYERS_APP_SECRET", "").strip()
REDIRECT_URI = os.getenv("FYERS_REDIRECT_URI", "").strip()
API_HOST = os.getenv("FYERS_API_HOST", "https://api-t1.fyers.in").rstrip("/")
SYMBOLS = ["NSE:NIFTY50-INDEX", "NSE:NIFTYBANK-INDEX"]
lock = threading.RLock()
oauth_state = None
access_token = None
socket = None
ticks = {}
socket_status = {"connected": False, "message": "FYERS login required", "last_error": None}

def now():
    return datetime.now(timezone.utc).isoformat()

def on_message(msg):
    if not isinstance(msg, dict) or msg.get("type") not in ("if", "sf"):
        return
    symbol = msg.get("symbol")
    try:
        ltp = float(msg.get("ltp"))
    except (TypeError, ValueError):
        return
    if symbol not in SYMBOLS or ltp <= 0:
        return
    with lock:
        ticks[symbol] = {"symbol": symbol, "ltp": ltp, "received_at": now(), "source": "FYERS Data Socket"}

def on_error(msg):
    with lock:
        socket_status.update(connected=False, message="FYERS socket error", last_error=str(msg)[:400])

def on_close(msg):
    with lock:
        socket_status.update(connected=False, message="FYERS socket disconnected")

def on_connect():
    with lock:
        socket_status.update(connected=True, message="Connected; subscribing to indices", last_error=None)
    socket.subscribe(symbols=SYMBOLS, data_type="SymbolUpdate")
    socket.keep_running()

def start_socket(token):
    global socket
    if socket:
        try:
            socket.close_connection()
        except Exception:
            pass
    socket = data_ws.FyersDataSocket(
        access_token=f"{APP_ID}:{token}", log_path="", litemode=False,
        write_to_file=False, reconnect=True, reconnect_retry=10,
        on_connect=on_connect, on_close=on_close,
        on_error=on_error, on_message=on_message
    )
    threading.Thread(target=socket.connect, daemon=True).start()

@app.get("/")
def home():
    return send_from_directory(".", "index.html")

@app.get("/health")
def health():
    return jsonify({"ok": True, "service": "FAYAZ PRO FYERS", "time": now()})

@app.get("/fyers/login")
def fyers_login():
    global oauth_state
    if not (APP_ID and APP_SECRET and REDIRECT_URI):
        return jsonify({"ok": False, "error": "FYERS environment variables missing"}), 503
    oauth_state = secrets.token_urlsafe(24)
    params = {"client_id": APP_ID, "redirect_uri": REDIRECT_URI, "response_type": "code", "state": oauth_state}
    return redirect(f"{API_HOST}/api/v3/generate-authcode?{urlencode(params)}")

@app.get("/fyers/callback")
def fyers_callback():
    global access_token, oauth_state
    code = request.args.get("auth_code", "")
    state = request.args.get("state", "")
    if not code or not oauth_state or not secrets.compare_digest(state, oauth_state):
        return jsonify({"ok": False, "error": "Missing auth_code or OAuth state mismatch. Start again at /fyers/login."}), 400
    try:
        session = fyersModel.SessionModel(
            client_id=APP_ID, secret_key=APP_SECRET,
            redirect_uri=REDIRECT_URI, response_type="code",
            grant_type="authorization_code"
        )
        session.set_token(code)
        result = session.generate_token()
        if not isinstance(result, dict) or result.get("s") != "ok" or not result.get("access_token"):
            app.logger.error("FYERS token exchange rejected: %s", (result or {}).get("message", "unknown"))
            return jsonify({"ok": False, "error": "FYERS token exchange failed. Check app settings and Render logs."}), 401
        access_token = result["access_token"]
        oauth_state = None
        with lock:
            socket_status.update(connected=False, message="Token received; starting live data socket", last_error=None)
        start_socket(access_token)
        return redirect("/?fyers=login_success")
    except Exception:
        app.logger.exception("FYERS authentication failed")
        return jsonify({"ok": False, "error": "FYERS login failed. Check Render logs; do not share your App Secret."}), 401

@app.get("/api/fyers/status")
def fyers_status():
    with lock:
        last = max((x["received_at"] for x in ticks.values()), default=None)
        fresh = False
        if last:
            try:
                fresh = (datetime.now(timezone.utc) - datetime.fromisoformat(last)).total_seconds() < 20
            except Exception:
                pass
        return jsonify({
            "provider": "FYERS", "configured": bool(APP_ID and APP_SECRET and REDIRECT_URI),
            "authenticated": bool(access_token), "connected": socket_status["connected"],
            "live": fresh, "message": socket_status["message"],
            "last_tick_at": last, "last_error": socket_status["last_error"],
            "symbols": SYMBOLS, "orders_enabled": False
        })

@app.get("/api/fyers/quotes")
def fyers_quotes():
    with lock:
        return jsonify({"quotes": dict(ticks), "status": dict(socket_status),
                        "server_time": now(), "orders_enabled": False})

@app.get("/api/status")
def api_status():
    return fyers_status()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
