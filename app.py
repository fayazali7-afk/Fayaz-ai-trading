import os, secrets, threading, time, hmac, hashlib
from datetime import datetime, timedelta, timezone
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
access_token = None
socket = None
ticks = {}
socket_status = {"connected": False, "message": "FYERS login required", "last_error": None}

def now():
    return datetime.now(timezone.utc).isoformat()

def make_oauth_state():
    # Signed, self-contained state works across Render instances during rolling deploys.
    stamp = str(int(time.time()))
    nonce = secrets.token_urlsafe(24)
    payload = f"{stamp}.{nonce}"
    signature = hmac.new(APP_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"

def valid_oauth_state(state):
    try:
        stamp, nonce, signature = state.split(".", 2)
        payload = f"{stamp}.{nonce}"
        expected = hmac.new(APP_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
        age = int(time.time()) - int(stamp)
        return 0 <= age <= 600 and secrets.compare_digest(signature, expected)
    except (ValueError, TypeError):
        return False

def fyers_client():
    if not (APP_ID and access_token):
        raise RuntimeError("FYERS login required")
    return fyersModel.FyersModel(client_id=APP_ID, is_async=False, token=access_token, log_path="")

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
        ticks[symbol] = {"symbol": symbol, "ltp": ltp, "received_at": now(),
                         "source": "FYERS Data Socket", "change": msg.get("ch"),
                         "change_pct": msg.get("chp"), "open": msg.get("open_price"),
                         "high": msg.get("high_price"), "low": msg.get("low_price"),
                         "prev_close": msg.get("prev_close_price"), "volume": msg.get("vol_traded_today")}

def on_error(msg):
    with lock:
        socket_status.update(connected=False, message="FYERS socket error", last_error=str(msg)[:400])

def on_close(msg):
    with lock:
        socket_status.update(connected=False, message="FYERS socket disconnected")

def on_connect():
    with lock:
        socket_status.update(connected=True, message="Socket connected; subscribing to indices", last_error=None)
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

def history(symbol, resolution, minutes_back):
    client = fyers_client()
    end = int(time.time()) - (int(resolution) * 60 if str(resolution).isdigit() else 86400)
    start = end - minutes_back * 60
    payload = {"symbol": symbol, "resolution": str(resolution), "date_format": "0",
               "range_from": str(start), "range_to": str(end), "cont_flag": "1"}
    result = client.history(data=payload)
    if not isinstance(result, dict) or result.get("s") != "ok":
        raise RuntimeError((result or {}).get("message", "FYERS history request failed"))
    return result.get("candles", [])

def ema(values, period=20):
    if len(values) < period:
        return None
    k = 2 / (period + 1)
    value = sum(values[:period]) / period
    out = [None] * (period - 1) + [value]
    for item in values[period:]:
        value = item * k + value * (1 - k)
        out.append(value)
    return out

@app.get("/")
def home():
    return send_from_directory(".", "index.html")

@app.get("/health")
def health():
    return jsonify({"ok": True, "service": "FAYAZ PRO FYERS", "time": now()})

@app.get("/fyers/login")
def fyers_login():
    if not (APP_ID and APP_SECRET and REDIRECT_URI):
        return jsonify({"ok": False, "error": "FYERS environment variables missing"}), 503
    state = make_oauth_state()
    params = {"client_id": APP_ID, "redirect_uri": REDIRECT_URI, "response_type": "code", "state": state}
    return redirect(f"{API_HOST}/api/v3/generate-authcode?{urlencode(params)}")

@app.get("/fyers/callback")
def fyers_callback():
    global access_token
    code = request.args.get("auth_code", "")
    state = request.args.get("state", "")
    if not code or not valid_oauth_state(state):
        return jsonify({"ok": False, "error": "OAuth state invalid or expired. Start again at /fyers/login."}), 400
    try:
        session = fyersModel.SessionModel(client_id=APP_ID, secret_key=APP_SECRET,
            redirect_uri=REDIRECT_URI, response_type="code", grant_type="authorization_code")
        session.set_token(code)
        result = session.generate_token()
        if not isinstance(result, dict) or result.get("s") != "ok" or not result.get("access_token"):
            app.logger.error("FYERS token exchange rejected: %s", (result or {}).get("message", "unknown"))
            return jsonify({"ok": False, "error": "FYERS token exchange failed. Check app settings and Render logs."}), 401
        access_token = result["access_token"]
        with lock:
            ticks.clear()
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
        return jsonify({"provider": "FYERS", "configured": bool(APP_ID and APP_SECRET and REDIRECT_URI),
            "authenticated": bool(access_token), "connected": socket_status["connected"], "live": fresh,
            "message": socket_status["message"], "last_tick_at": last, "last_error": socket_status["last_error"],
            "symbols": SYMBOLS, "orders_enabled": False})

@app.get("/api/fyers/quotes")
def fyers_quotes():
    with lock:
        return jsonify({"quotes": dict(ticks), "status": dict(socket_status), "server_time": now(), "orders_enabled": False})

@app.get("/api/fyers/candles")
def fyers_candles():
    if not access_token:
        return jsonify({"ok": False, "error": "FYERS login required"}), 401
    symbol = request.args.get("symbol", SYMBOLS[0])
    resolution = request.args.get("resolution", "5")
    if symbol not in SYMBOLS or resolution not in ("1", "5", "15", "D"):
        return jsonify({"ok": False, "error": "Unsupported symbol or timeframe"}), 400
    try:
        bars = history(symbol, resolution, 12 * 24 * 60 if resolution != "D" else 15 * 24 * 60)
        return jsonify({"ok": True, "symbol": symbol, "resolution": resolution,
                        "candles": bars[-300:], "source": "FYERS historical market data"})
    except Exception as exc:
        app.logger.exception("FYERS candles failed")
        return jsonify({"ok": False, "error": str(exc)[:250]}), 502

@app.get("/api/fyers/strategy")
def fyers_strategy():
    if not access_token:
        return jsonify({"ok": False, "signal": "WAIT", "reason": "FYERS login required"}), 401
    symbol = request.args.get("symbol", SYMBOLS[0])
    if symbol not in SYMBOLS:
        return jsonify({"ok": False, "signal": "WAIT", "reason": "Unsupported symbol"}), 400
    try:
        five = history(symbol, "5", 12 * 24 * 60)
        fifteen = history(symbol, "15", 12 * 24 * 60)
        daily = history(symbol, "D", 15 * 24 * 60)
        if len(five) < 22 or len(fifteen) < 22 or len(daily) < 2:
            return jsonify({"ok": True, "signal": "WAIT", "reason": "Not enough completed candles yet",
                            "orders_enabled": False})
        # FYERS candles: [epoch, open, high, low, close, volume]
        closes5 = [float(x[4]) for x in five]
        closes15 = [float(x[4]) for x in fifteen]
        e5, e15 = ema(closes5), ema(closes15)
        if not e5 or not e15 or e5[-1] is None or e15[-1] is None:
            return jsonify({"ok": True, "signal": "WAIT", "reason": "EMA20 history incomplete", "orders_enabled": False})
        prev_day = daily[-2]
        dh, dl, dc = float(prev_day[2]), float(prev_day[3]), float(prev_day[4])
        pivot = (dh + dl + dc) / 3
        bc = (dh + dl) / 2
        tc = 2 * pivot - bc
        lower, upper = min(bc, tc), max(bc, tc)
        last, prior = five[-1], five[-2]
        c, pc = float(last[4]), float(prior[4])
        trend_up = closes15[-1] > e15[-1] and e15[-1] > e15[-2]
        trend_down = closes15[-1] < e15[-1] and e15[-1] < e15[-2]
        signal, reason, sl, target = "WAIT", "CPR breakout + EMA20 + 15m trend confirmation not aligned", None, None
        if pc <= upper and c > upper and c > e5[-1] and trend_up:
            signal, reason = "BUY CE", "5m CPR upper breakout + EMA20; 15m EMA20 trend bullish"
            sl = float(last[3]); target = c + (c - sl) * 1.5
        elif pc >= lower and c < lower and c < e5[-1] and trend_down:
            signal, reason = "BUY PE", "5m CPR lower breakdown + EMA20; 15m EMA20 trend bearish"
            sl = float(last[2]); target = c - (sl - c) * 1.5
        return jsonify({"ok": True, "symbol": symbol, "signal": signal, "reason": reason,
            "trend": "BULLISH" if trend_up else ("BEARISH" if trend_down else "SIDEWAYS"),
            "last_close": c, "ema20_5m": round(e5[-1], 2), "ema20_15m": round(e15[-1], 2),
            "cpr": {"pivot": round(pivot, 2), "lower": round(lower, 2), "upper": round(upper, 2)},
            "stop_loss_reference": round(sl, 2) if sl is not None else None,
            "target_1_5r_reference": round(target, 2) if target is not None else None,
            "candle_time": int(last[0]), "orders_enabled": False})
    except Exception as exc:
        app.logger.exception("FYERS strategy calculation failed")
        return jsonify({"ok": False, "signal": "WAIT", "reason": str(exc)[:250], "orders_enabled": False}), 502

@app.get("/api/status")
def api_status():
    return fyers_status()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
