import os, secrets, threading, time, hmac, hashlib
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from flask import Flask, jsonify, redirect, request, send_from_directory
from fyers_apiv3 import fyersModel
from fyers_apiv3.FyersWebsocket import data_ws
import fayaz_ml
from paper_api import paper_api

app = Flask(__name__)
app.register_blueprint(paper_api)
APP_ID = os.getenv("FYERS_APP_ID", "").strip()
APP_SECRET = os.getenv("FYERS_APP_SECRET", "").strip()
TRAIN_TOKEN = os.getenv("AI_ENDPOINT_TOKEN", "").strip()
REDIRECT_URI = os.getenv("FYERS_REDIRECT_URI", "").strip()
API_HOST = os.getenv("FYERS_API_HOST", "https://api-t1.fyers.in").rstrip("/")
SYMBOLS = ["NSE:NIFTY50-INDEX", "NSE:NIFTYBANK-INDEX", "BSE:SENSEX-INDEX"]
lock = threading.RLock()
access_token = None
socket = None
ticks = {}
active_symbols = set(SYMBOLS)
socket_status = {"connected": False, "message": "FYERS login required", "last_error": None}
history_cache = {}
history_cache_lock = threading.Lock()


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
    if symbol not in active_symbols or ltp <= 0:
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
    socket.subscribe(symbols=list(active_symbols), data_type="SymbolUpdate")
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
    key = (symbol, str(resolution), int(minutes_back))
    ttl = 900 if str(resolution) == "D" else (90 if str(resolution) == "15" else 60)
    current = time.time()
    # Serialize cache misses so concurrent dashboard panels share one FYERS request.
    with history_cache_lock:
        cached = history_cache.get(key)
        if cached and current - cached["at"] < ttl:
            return cached["candles"]
        client = fyers_client()
        end = int(current) - (int(resolution) * 60 if str(resolution).isdigit() else 86400)
        start = end - minutes_back * 60
        payload = {"symbol": symbol, "resolution": str(resolution), "date_format": "0",
                   "range_from": str(start), "range_to": str(end), "cont_flag": "1"}
        result = client.history(data=payload)
        if not isinstance(result, dict) or result.get("s") != "ok":
            raise RuntimeError((result or {}).get("message", "FYERS history request failed"))
        candles = result.get("candles", [])
        history_cache[key] = {"at": current, "candles": candles}
        if len(history_cache) > 24:
            oldest = min(history_cache, key=lambda k: history_cache[k]["at"])
            history_cache.pop(oldest, None)
        return candles

def history_range(symbol, resolution, days_back):
    """Fetch intraday history in bounded 60-day windows to avoid provider range limits."""
    if resolution not in ("1", "5", "15"):
        raise ValueError("Chunked history supports intraday resolutions only")
    client = fyers_client()
    end = int(time.time()) - int(resolution) * 60
    start = end - int(days_back) * 86400
    chunk_seconds = 60 * 86400
    all_rows = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + chunk_seconds, end)
        payload = {"symbol": symbol, "resolution": str(resolution), "date_format": "0",
                   "range_from": str(cursor), "range_to": str(chunk_end), "cont_flag": "1"}
        result = client.history(data=payload)
        if not isinstance(result, dict) or result.get("s") != "ok":
            raise RuntimeError((result or {}).get("message", "FYERS historical chunk request failed"))
        all_rows.extend(result.get("candles", []))
        cursor = chunk_end
    # Deduplicate overlapping boundary candles and preserve chronological order.
    by_time = {int(row[0]): row for row in all_rows if isinstance(row, (list, tuple)) and len(row) >= 6}
    return [by_time[k] for k in sorted(by_time)]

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
    response = send_from_directory(".", "index.html")
    # Dashboard HTML contains inline CSS; prevent stale mobile browser/CDN copies.
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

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


def sma(values, period):
    return [None] * (period - 1) + [sum(values[i-period+1:i+1]) / period for i in range(period-1, len(values))] if len(values) >= period else []

def rsi_series(values, period=14):
    if len(values) <= period: return []
    gains=[]; losses=[]
    for i in range(1,len(values)):
        d=values[i]-values[i-1]; gains.append(max(d,0)); losses.append(max(-d,0))
    ag=sum(gains[:period])/period; al=sum(losses[:period])/period
    out=[None]*period+[100 if al==0 else 100-100/(1+ag/al)]
    for i in range(period,len(gains)):
        ag=(ag*(period-1)+gains[i])/period; al=(al*(period-1)+losses[i])/period
        out.append(100 if al==0 else 100-100/(1+ag/al))
    return out

def macd_series(values):
    a,b=ema(values,12),ema(values,26)
    if not a or not b: return None
    line=[(x-y) if x is not None and y is not None else None for x,y in zip(a,b)]
    valid=[x for x in line if x is not None]
    sig=ema(valid,9)
    return {"line":line[-1],"signal":sig[-1] if sig else None,"hist":(valid[-1]-sig[-1]) if sig else None}

def true_ranges(rows):
    out=[]
    for i,r in enumerate(rows):
        prev=float(rows[i-1][4]) if i else float(r[4])
        out.append(max(float(r[2])-float(r[3]),abs(float(r[2])-prev),abs(float(r[3])-prev)))
    return out

def atr_value(rows, period=14):
    tr=true_ranges(rows)
    return sum(tr[-period:])/period if len(tr)>=period else None

def adx_value(rows, period=14):
    if len(rows)<period*2+1:return None
    tr=[]; plus=[]; minus=[]
    for i in range(1,len(rows)):
        h,l,ph,pl,pc=map(float,(rows[i][2],rows[i][3],rows[i-1][2],rows[i-1][3],rows[i-1][4]))
        up=h-ph; down=pl-l
        tr.append(max(h-l,abs(h-pc),abs(l-pc)))
        plus.append(up if up>down and up>0 else 0)
        minus.append(down if down>up and down>0 else 0)
    dx=[]
    for i in range(period-1,len(tr)):
        atr=sum(tr[i-period+1:i+1]); p=100*sum(plus[i-period+1:i+1])/(atr or 1); m=100*sum(minus[i-period+1:i+1])/(atr or 1)
        dx.append(100*abs(p-m)/((p+m) or 1))
    return sum(dx[-period:])/min(period,len(dx)) if dx else None

def vwap_value(rows):
    pv=vol=0.0
    today=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=5,minutes=30))).date()
    for r in rows:
        dt=datetime.fromtimestamp(int(r[0]),timezone.utc).astimezone(timezone(timedelta(hours=5,minutes=30)))
        if dt.date()!=today: continue
        typical=(float(r[2])+float(r[3])+float(r[4]))/3
        volume=max(0,float(r[5] or 0)); pv+=typical*volume; vol+=volume
    return pv/vol if vol else None

def supertrend_state(rows, period=10, multiplier=3):
    atr=atr_value(rows,period)
    if atr is None:return None
    last=rows[-1]; mid=(float(last[2])+float(last[3]))/2
    return {"direction":"BULLISH" if float(last[4])>=mid else "BEARISH","band":mid-multiplier*atr,"atr":atr}

def candle_pattern(row):
    o,h,l,c=map(float,row[1:5]); body=abs(c-o); span=max(h-l,1e-9)
    upper=h-max(o,c); lower=min(o,c)-l
    return {"bullish_rejection":lower>body*1.5 and lower/span>0.35 and c>o,
            "bearish_rejection":upper>body*1.5 and upper/span>0.35 and c<o,
            "bullish_body":c>o,"bearish_body":c<o}

def completed(rows, minutes):
    cutoff=int(time.time())-minutes*60
    return [r for r in rows if int(r[0])+minutes*60<=cutoff]

def advanced_analysis(symbol):
    five=completed(history(symbol,"5",12*24*60),5)
    fifteen=completed(history(symbol,"15",12*24*60),15)
    daily=history(symbol,"D",20*24*60)
    if len(five)<40 or len(fifteen)<30 or len(daily)<2:
        return {"ok":True,"signal":"WAIT","score":0,"reason":"Completed 5m/15m candles or previous session data not sufficient.","orders_enabled":False}
    c5=[float(x[4]) for x in five]; c15=[float(x[4]) for x in fifteen]
    e9=ema(c5,9); e20=ema(c5,20); e15=ema(c15,20); rs=rsi_series(c5); mc=macd_series(c5)
    atr=atr_value(five); adx=adx_value(five); st=supertrend_state(five); vw=vwap_value(five)
    if not e9 or not e20 or not e15 or not rs or atr is None or st is None:
        return {"ok":True,"signal":"WAIT","score":0,"reason":"Indicator history incomplete.","orders_enabled":False}
    last,prev=five[-1],five[-2]; close=float(last[4]); prevclose=float(prev[4])
    high,low=float(last[2]),float(last[3]); volume=float(last[5] or 0)
    recent_vol=[float(x[5] or 0) for x in five[-21:-1]]
    avgvol=sum(recent_vol)/len(recent_vol) if recent_vol else 0
    relvol=volume/avgvol if avgvol>0 else None
    # Prior completed session CPR and pivot
    prevday=daily[-2]; dh,dl,dc=float(prevday[2]),float(prevday[3]),float(prevday[4])
    pivot=(dh+dl+dc)/3; bc=(dh+dl)/2; tc=2*pivot-bc; cpr_low=min(bc,tc); cpr_high=max(bc,tc)
    # Recent swing levels; exclude signal candle to avoid self-referencing
    lookback=five[-21:-1]; resistance=max(float(x[2]) for x in lookback); support=min(float(x[3]) for x in lookback)
    trend_up=c15[-1]>e15[-1] and e15[-1]>e15[-2]
    trend_down=c15[-1]<e15[-1] and e15[-1]<e15[-2]
    pattern=candle_pattern(last)
    macd_bull=bool(mc and mc["hist"] is not None and mc["hist"]>0)
    macd_bear=bool(mc and mc["hist"] is not None and mc["hist"]<0)
    rsi=rs[-1]; rsi_prev=rs[-2] if len(rs)>1 else rsi
    vol_ok=(relvol is None or relvol>=1.15)
    # Score is transparent: trend 25, EMA/VWAP 20, breakout 20, momentum 15, volume 10, candle 10.
    bull=0; bear=0; why_b=[]; why_s=[]
    if trend_up: bull+=25; why_b.append("15m EMA20 trend bullish")
    if trend_down: bear+=25; why_s.append("15m EMA20 trend bearish")
    if close>e20[-1] and e9[-1]>e20[-1]: bull+=12; why_b.append("5m EMA9 above EMA20")
    if close<e20[-1] and e9[-1]<e20[-1]: bear+=12; why_s.append("5m EMA9 below EMA20")
    if vw is not None and close>vw: bull+=8; why_b.append("Price above session VWAP")
    if vw is not None and close<vw: bear+=8; why_s.append("Price below session VWAP")
    if close>cpr_high and prevclose<=cpr_high: bull+=12; why_b.append("CPR upper breakout")
    elif close>cpr_high: bull+=5
    if close<cpr_low and prevclose>=cpr_low: bear+=12; why_s.append("CPR lower breakdown")
    elif close<cpr_low: bear+=5
    if close>resistance: bull+=8; why_b.append("20-candle resistance breakout")
    if close<support: bear+=8; why_s.append("20-candle support breakdown")
    if macd_bull: bull+=8; why_b.append("MACD histogram positive")
    if macd_bear: bear+=8; why_s.append("MACD histogram negative")
    if 50<rsi<70 and rsi>=rsi_prev: bull+=7; why_b.append("RSI bullish momentum")
    if 30<rsi<50 and rsi<=rsi_prev: bear+=7; why_s.append("RSI bearish momentum")
    if vol_ok and relvol is not None:
        if bull>bear: bull+=10; why_b.append("Relative volume confirmed")
        elif bear>bull: bear+=10; why_s.append("Relative volume confirmed")
    if pattern["bullish_rejection"] or pattern["bullish_body"]: bull+=5; why_b.append("Bullish signal candle")
    if pattern["bearish_rejection"] or pattern["bearish_body"]: bear+=5; why_s.append("Bearish signal candle")
    if adx is not None and adx<18:
        bull=min(bull,69); bear=min(bear,69)
    direction="BULLISH" if bull>bear else "BEARISH" if bear>bull else "SIDEWAYS"
    score=max(bull,bear); signal="WAIT"; entry=None; sl=None; target1=None; target2=None
    # Require completed candle, 15m alignment, 75+ score, trend strength and breakout.
    if bull>=75 and trend_up and close>e20[-1] and adx is not None and adx>=18 and (close>cpr_high or close>resistance):
        signal="BUY CE"; entry=close; sl=min(low,close-atr); risk=max(entry-sl,atr*0.5); target1=entry+risk; target2=entry+risk*1.5
    elif bear>=75 and trend_down and close<e20[-1] and adx is not None and adx>=18 and (close<cpr_low or close<support):
        signal="BUY PE"; entry=close; sl=max(high,close+atr); risk=max(sl-entry,atr*0.5); target1=entry-risk; target2=entry-risk*1.5
    # Capital guardrails: 1% risk/trade, 6% daily stop; index-point SL is a reference, not option premium.
    return {"ok":True,"symbol":symbol,"signal":signal,"score":score,"bull_score":bull,"bear_score":bear,
        "trend":direction,"entry_index_reference":round(entry,2) if entry else None,
        "stop_loss_index_reference":round(sl,2) if sl else None,
        "target1_index_reference":round(target1,2) if target1 else None,
        "target2_index_reference":round(target2,2) if target2 else None,
        "indicators":{"ema9_5m":round(e9[-1],2),"ema20_5m":round(e20[-1],2),"ema20_15m":round(e15[-1],2),
            "rsi14":round(rsi,2),"macd_hist":round(mc["hist"],4) if mc and mc["hist"] is not None else None,
            "adx14":round(adx,2) if adx is not None else None,"atr14":round(atr,2),
            "supertrend":st["direction"],"vwap":round(vw,2) if vw is not None else None,
            "relative_volume":round(relvol,2) if relvol is not None else None},
        "levels":{"cpr_pivot":round(pivot,2),"cpr_low":round(cpr_low,2),"cpr_high":round(cpr_high,2),
            "support_20bar":round(support,2),"resistance_20bar":round(resistance,2)},
        "bull_reasons":why_b,"bear_reasons":why_s,
        "reason":" | ".join(why_b if signal=="BUY CE" else why_s if signal=="BUY PE" else ["Confirmation incomplete; wait for a completed 5m candle and aligned 15m trend."]),
        "risk_rules":{"capital_inr":10000,"max_risk_per_trade_inr":100,"daily_loss_limit_inr":600,"reward_risk_target":1.5},
        "candle_time":int(last[0]),"orders_enabled":False}

@app.get("/api/fyers/advanced-strategy")
def fyers_advanced_strategy():
    if not access_token:
        return jsonify({"ok":False,"signal":"WAIT","reason":"FYERS login required","orders_enabled":False}),401
    symbol=request.args.get("symbol",SYMBOLS[0])
    if symbol not in SYMBOLS:return jsonify({"ok":False,"error":"Unsupported symbol"}),400
    try:return jsonify(advanced_analysis(symbol))
    except Exception as exc:
        app.logger.exception("Advanced strategy failed")
        return jsonify({"ok":False,"signal":"WAIT","reason":str(exc)[:250],"orders_enabled":False}),502


@app.get("/api/fyers/options")
def fyers_option_recommendation():
    if not access_token:
        return jsonify({"ok":False,"signal":"WAIT","reason":"FYERS login required","orders_enabled":False}),401
    underlying=request.args.get("symbol",SYMBOLS[0])
    requested=request.args.get("side","BOTH").upper()
    if underlying not in SYMBOLS or requested not in ("CE","PE","BOTH"):
        return jsonify({"ok":False,"signal":"WAIT","reason":"Valid NIFTY/BANKNIFTY/SENSEX symbol and CE/PE/BOTH side required","orders_enabled":False}),400
    try:
        from zoneinfo import ZoneInfo
        ist=datetime.now(ZoneInfo("Asia/Kolkata"))
        market_open=ist.weekday()<5 and (ist.hour*60+ist.minute)>=555 and (ist.hour*60+ist.minute)<930
        client=fyers_client()
        raw=client.optionchain(data={"symbol":underlying,"strikecount":20,"timestamp":"","greeks":"1"})
        if not isinstance(raw,dict) or raw.get("s")!="ok":
            raise RuntimeError((raw or {}).get("message","FYERS option-chain request failed"))
        data=raw.get("data") or {}
        expiry_rows=data.get("expiryData") or []
        chain=data.get("optionsChain") or []
        expiry=expiry_rows[0] if expiry_rows else {}
        sides=("CE","PE") if requested=="BOTH" else (requested,)
        contracts={}
        diagnostics={}
        for side in sides:
            candidates=[]
            stats={"rows":0,"missing_fields":0,"bad_quote":0,"low_volume":0,"low_oi":0,"wide_spread":0,"missing_delta":0}
            for item in chain:
                if str(item.get("option_type","")).upper()!=side:
                    continue
                stats["rows"]+=1
                try:
                    ltp=float(item.get("ltp") or 0); bid=float(item.get("bid") or 0); ask=float(item.get("ask") or 0)
                    volume=float(item.get("volume") or 0); oi=float(item.get("oi") or 0)
                    strike=float(item.get("strike_price"))
                except (TypeError,ValueError):
                    stats["missing_fields"]+=1
                    continue
                if ltp<=0 or bid<=0 or ask<=0 or ask<bid:
                    stats["bad_quote"]+=1
                    continue
                if volume<1000:
                    stats["low_volume"]+=1
                    continue
                if oi<5000:
                    stats["low_oi"]+=1
                    continue
                mid=(bid+ask)/2
                spread_pct=((ask-bid)/mid)*100 if mid>0 else 100
                if spread_pct>3.0:
                    stats["wide_spread"]+=1
                    continue
                greeks=item.get("greeks") or {}
                try:
                    delta=float(greeks.get("delta"))
                except (TypeError,ValueError):
                    stats["missing_delta"]+=1
                    continue
                target_delta=0.50 if side=="CE" else -0.50
                score=abs(delta-target_delta)*100 + spread_pct*2 - min(volume/100000,5)*0.5
                candidates.append((score,item,spread_pct,delta,strike,ltp,bid,ask,volume,oi))
            diagnostics[side]=stats
            if not candidates:
                if stats["rows"]==0:
                    reason="FYERS option chain returned no "+side+" rows for this index/expiry."
                elif stats["missing_delta"]==stats["rows"]:
                    reason="FYERS returned "+side+" rows but Delta Greeks are missing; safe selection withheld."
                else:
                    reason="No "+side+" contract passed quote, volume, OI, spread and Delta checks."
                contracts[side]={"ok":False,"side":side,"reason":reason}
                continue
            candidates.sort(key=lambda x:x[0])
            _,item,spread_pct,delta,strike,ltp,bid,ask,volume,oi=candidates[0]
            contracts[side]={"ok":True,"side":side,"contract":item.get("symbol"),
                "strike":strike,"expiry":expiry.get("date"),"expiry_timestamp":expiry.get("expiry"),
                "premium_ltp":round(ltp,2),"bid":round(bid,2),"ask":round(ask,2),
                "spread_pct":round(spread_pct,2),"delta":round(delta,3),"iv":(item.get("greeks") or {}).get("iv"),
                "volume":int(volume),"open_interest":int(oi),
                "selection":"Nearest expiry; liquid strike nearest 0.50 absolute delta with spread <=3%."}
        new_symbols=[v.get("contract") for v in contracts.values() if v.get("ok") and v.get("contract")]
        if new_symbols:
            with lock:
                to_add=[s for s in new_symbols if s not in active_symbols]
                active_symbols.update(new_symbols)
                ws=socket
            if ws and to_add:
                try:
                    ws.subscribe(symbols=to_add,data_type="SymbolUpdate")
                except Exception as sub_exc:
                    app.logger.warning("FYERS option subscription failed: %s",str(sub_exc)[:200])
        with lock:
            live_quotes={s:dict(ticks[s]) for s in new_symbols if s in ticks}
        return jsonify({"ok":True,"symbol":underlying,"expiry":expiry.get("date"),
            "contracts":contracts,"diagnostics":diagnostics,"chain_rows":len(chain),
            "expiry_count":len(expiry_rows),"market_open":market_open,
            "live_quotes":live_quotes,"server_time":now(),
            "warning":"Option-chain bid/ask/LTP are snapshots. A quote is LIVE only with a fresh option WebSocket tick under 20 seconds during market hours. No broker order is sent.",
            "orders_enabled":False})
    except Exception as exc:
        app.logger.exception("FYERS option-chain selection failed")
        return jsonify({"ok":False,"signal":"WAIT","reason":str(exc)[:250],"orders_enabled":False}),502


@app.get("/api/fyers/option-candles")
def fyers_option_candles():
    if not access_token:
        return jsonify({"ok":False,"error":"FYERS login required"}),401
    symbol=request.args.get("symbol","").strip()
    resolution=request.args.get("resolution","5")
    # Only NSE option contracts returned by the option-chain endpoint are accepted.
    if not (symbol.startswith(("NSE:","BSE:")) and (symbol.endswith("CE") or symbol.endswith("PE")) ) or resolution not in ("1","5","15"):
        return jsonify({"ok":False,"error":"Valid NSE CE/PE contract and 1/5/15 minute interval required"}),400
    try:
        rows=completed(history(symbol,resolution,5*24*60),int(resolution))
        return jsonify({"ok":True,"symbol":symbol,"resolution":resolution,"candles":rows[-120:],"source":"FYERS option contract historical candles","orders_enabled":False})
    except Exception as exc:
        app.logger.exception("FYERS option candles failed")
        return jsonify({"ok":False,"error":str(exc)[:200]}),502

@app.get("/api/fayaz-ai/status")
def fayaz_ai_status():
    symbol=request.args.get("symbol",SYMBOLS[0])
    if symbol not in SYMBOLS:
        return jsonify({"ready":False,"error":"Unsupported symbol","orders_enabled":False}),400
    # Internal FAYAZ AI Core v1 is served by this app; this is deterministic analysis,
    # not a trained neural model or a third-party LLM.
    return jsonify({
        "name": "FAYAZ AI CORE",
        "connected": True,
        "ready": True,
        "mode": "internal_rule_engine_plus_optional_ml",
        "model_type": "explainable_rules_and_logistic_ml",
        "trained_ml_model": bool(fayaz_ml.load_model(symbol)),
        "ml_model": (lambda m: {"version":m.get("version"),"trained_at":m.get("created_at"),
            "test_accuracy":m.get("test_accuracy"),"balanced_accuracy":m.get("balanced_accuracy"),
            "train_samples":m.get("train_samples"),"test_samples":m.get("test_samples")} if m else None)(fayaz_ml.load_model(symbol)),
        "analysis_endpoint": "/api/fayaz-ai/analyze",
        "training_endpoint": "/api/fayaz-ai/train",
        "model_status_endpoint": "/api/fayaz-ai/model",
        "model_storage": "ephemeral filesystem unless persistent disk is mounted",
        "market_data_provider": "FYERS",
        "orders_enabled": False,
        "message": "FAYAZ AI Core online. Explainable rules plus optional locally trained ML classifier; model training is not a guarantee of predictive performance."
    })

@app.get("/api/fayaz-ai/analyze")
def fayaz_ai_analyze():
    if not access_token:
        return jsonify({"ok": False, "name": "FAYAZ AI CORE", "signal": "WAIT",
                        "error": "FYERS login required", "orders_enabled": False}), 401
    symbol = request.args.get("symbol", SYMBOLS[0])
    if symbol not in SYMBOLS:
        return jsonify({"ok": False, "name": "FAYAZ AI CORE", "signal": "WAIT",
                        "error": "Unsupported symbol", "orders_enabled": False}), 400
    try:
        result = advanced_analysis(symbol)
        ml_rows = completed(history(symbol, "5", 12 * 24 * 60), 5)
        result.update({
            "engine": "FAYAZ AI CORE v2",
            "model_type": "rule_engine_plus_optional_logistic_ml",
            "trained_ml_model": bool(fayaz_ml.load_model(symbol)),
            "ml_prediction": fayaz_ml.predict(ml_rows, symbol),
            "data_source": "FYERS completed historical candles",
            "orders_enabled": False
        })
        return jsonify(result)
    except Exception as exc:
        app.logger.exception("FAYAZ AI Core analysis failed")
        return jsonify({"ok": False, "name": "FAYAZ AI CORE", "signal": "WAIT",
                        "error": str(exc)[:250], "orders_enabled": False}), 502

_last_ml_train = {}

@app.get("/api/fayaz-ai/model")
def fayaz_ai_model_status():
    symbol=request.args.get("symbol",SYMBOLS[0])
    if symbol not in SYMBOLS:
        return jsonify({"ok":False,"error":"Unsupported symbol","orders_enabled":False}),400
    model = fayaz_ml.load_model(symbol)
    if not model:
        return jsonify({"ok":True,"trained":False,"model_type":"multinomial_logistic_regression",
            "reason":"Train the model using authenticated FYERS historical candles.",
            "symbol":symbol,"storage":"persistent when FAYAZ_MODEL_DIR points to a mounted Render disk; otherwise ephemeral","orders_enabled":False})
    return jsonify({"ok":True,"trained":True,"symbol":symbol,"version":model.get("version"),
        "created_at":model.get("created_at"),"train_samples":model.get("train_samples"),
        "test_samples":model.get("test_samples"),"test_accuracy":model.get("test_accuracy"),
        "balanced_accuracy":model.get("balanced_accuracy"),"class_counts":model.get("class_counts"),
        "storage":"ephemeral unless Render persistent disk is configured","orders_enabled":False})

@app.post("/api/fayaz-ai/train")
def fayaz_ai_train():
    global _last_ml_train
    if not access_token:
        return jsonify({"ok":False,"error":"FYERS login required before training","orders_enabled":False}),401
    if not TRAIN_TOKEN:
        return jsonify({"ok":False,"error":"Training is locked: configure a non-empty AI_ENDPOINT_TOKEN in Render Environment first.","orders_enabled":False}),503
    supplied=request.headers.get("X-FAYAZ-TRAIN-TOKEN","")
    if not hmac.compare_digest(supplied,TRAIN_TOKEN):
        return jsonify({"ok":False,"error":"Training authorization required. Enter the AI_ENDPOINT_TOKEN from your private Render settings.","orders_enabled":False}),403
    symbol=request.args.get("symbol",SYMBOLS[0])
    if symbol not in SYMBOLS:
        return jsonify({"ok":False,"error":"Unsupported symbol","orders_enabled":False}),400
    if time.time() - _last_ml_train.get(symbol,0) < 300:
        return jsonify({"ok":False,"error":"This index model was trained recently. Wait 5 minutes before retraining it.","orders_enabled":False}),429
    _last_ml_train[symbol]=time.time()
    try:
        # Six months of 5-minute candles, fetched in 60-day provider-safe chunks.
        rows=completed(history_range(symbol,"5",180),5)
        metrics=fayaz_ml.train(rows,symbol=symbol,epochs=100)
        metrics["history_days_requested"]=180
        metrics["historical_candles"]=len(rows)
        return jsonify({"ok":True,"trained":True,"symbol":symbol,"model_type":"multinomial_logistic_regression",
            "metrics":metrics,"validation":"chronological holdout; not a live-profit guarantee",
            "storage":"ephemeral unless Render persistent disk is configured","orders_enabled":False})
    except Exception as exc:
        app.logger.exception("FAYAZ ML training failed")
        return jsonify({"ok":False,"trained":False,"error":str(exc)[:250],"orders_enabled":False}),502

@app.get("/api/status")
def api_status():
    return fyers_status()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
