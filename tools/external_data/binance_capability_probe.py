"""Enumerate which Binance data modalities are actually obtainable, and their
HISTORICAL reach, for the BTCUSDT research period (2017–2025).

SECURITY: keys are loaded ONLY via python-dotenv and used to sign requests.
Key VALUES are never printed/logged. The signed call prints HTTP status only
(no balances/account data).

For each endpoint we report: reachable? needs auth? earliest data available
(probe an early startTime), granularity, and whether it covers the research
period or is recent-only (e.g. 30-day retention).

Run:
  uv run --active python tools/external_data/binance_capability_probe.py
"""
from __future__ import annotations

import hashlib
import hmac
import os
import time
import urllib.parse

import requests
from dotenv import load_dotenv

load_dotenv()


def _getkey(*names):
    for n in names:
        v = os.getenv(n)
        if v:
            return v
    return None


API_KEY = _getkey("binance_api_key", "BINANCE_API_KEY")
SECRET = _getkey("binance_secret_key", "BINANCE_SECRET_KEY")
print(f"keys loaded: api_key={'yes' if API_KEY else 'NO'} secret={'yes' if SECRET else 'NO'}")

FAPI = "https://fapi.binance.com"
SPOT = "https://api.binance.com"
S = requests.Session()
S.headers.update({"User-Agent": "RLHF-Quant-capability-probe/1.0"})
if API_KEY:
    S.headers.update({"X-MBX-APIKEY": API_KEY})

EARLY = 1502928000000  # 2017-08-17 00:00 UTC (research start)
Y2020 = 1577836800000  # 2020-01-01


def _get(base, path, params=None, timeout=15):
    try:
        r = S.get(base + path, params=params or {}, timeout=timeout)
        return r.status_code, r
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def _signed_status(base, path):
    """Hit a signed endpoint; return HTTP status ONLY (no body printed)."""
    if not (API_KEY and SECRET):
        return "no-keys"
    q = urllib.parse.urlencode({"timestamp": int(time.time() * 1000), "recvWindow": 5000})
    sig = hmac.new(SECRET.encode(), q.encode(), hashlib.sha256).hexdigest()
    try:
        r = S.get(f"{base}{path}?{q}&signature={sig}", timeout=15)
        return r.status_code
    except Exception as e:  # noqa: BLE001
        return f"err:{e}"


def _earliest_kline(base, path, extra=None):
    """Return earliest available openTime by requesting startTime=EARLY."""
    params = {"symbol": "BTCUSDT", "interval": "1d", "startTime": EARLY, "limit": 1}
    if extra:
        params.update(extra)
    code, r = _get(base, path, params)
    if code == 200 and isinstance(r.json(), list) and r.json():
        ot = r.json()[0][0]
        import datetime as dt
        return code, dt.datetime.utcfromtimestamp(ot / 1000).strftime("%Y-%m-%d")
    return code, "-"


def _futures_data_reach(path):
    """OI/LS-style endpoints: probe earliest by startTime=2020-01-01."""
    code, r = _get(FAPI, path, {"symbol": "BTCUSDT", "period": "5m",
                                "startTime": Y2020, "limit": 30})
    if code == 200 and isinstance(r.json(), list) and r.json():
        import datetime as dt
        ts0 = int(r.json()[0]["timestamp"])
        got = dt.datetime.utcfromtimestamp(ts0 / 1000).strftime("%Y-%m-%d")
        # did it honor 2020 start, or clamp to recent?
        recent = ts0 > (time.time() - 40 * 86400) * 1000
        return code, got, ("RECENT-ONLY(~30d)" if recent else "historical")
    return code, "-", "-"


print("\n=== 1) 全歷史 klines 類（covers research period）===")
for name, base, path, extra in [
    ("perp klines (含 taker buy vol 第9欄)", FAPI, "/fapi/v1/klines", None),
    ("premium index klines (=basis)", FAPI, "/fapi/v1/premiumIndexKlines", None),
    ("mark price klines", FAPI, "/fapi/v1/markPriceKlines", None),
    ("index price klines", FAPI, "/fapi/v1/indexPriceKlines", {"pair": "BTCUSDT"}),
    ("SPOT klines (含 taker buy vol)", SPOT, "/api/v3/klines", None),
]:
    code, earliest = _earliest_kline(base, path, extra)
    print(f"  [{code}] {name:42s} earliest≈{earliest}")

print("\n=== 2) /futures/data/* （多為 ~30 天 retention）===")
for name, path in [
    ("Open Interest hist", "/futures/data/openInterestHist"),
    ("Global Long/Short account ratio", "/futures/data/globalLongShortAccountRatio"),
    ("Top trader L/S position ratio", "/futures/data/topLongShortPositionRatio"),
    ("Top trader L/S account ratio", "/futures/data/topLongShortAccountRatio"),
    ("Taker buy/sell volume ratio", "/futures/data/takerlongshortRatio"),
]:
    code, got, kind = _futures_data_reach(path)
    print(f"  [{code}] {name:36s} startTime=2020 → got {got}  [{kind}]")

print("\n=== 3) 其他 ===")
code, _ = _get(FAPI, "/fapi/v1/fundingRate", {"symbol": "BTCUSDT", "startTime": EARLY, "limit": 1})
print(f"  [{code}] funding rate hist (already have; L-MO10 redundant)")
code, r = _get(FAPI, "/fapi/v1/depth", {"symbol": "BTCUSDT", "limit": 5})
print(f"  [{code}] L2 depth snapshot = LIVE only（無 startTime 參數 → 無歷史）")
code, _ = _get(FAPI, "/fapi/v1/aggTrades", {"symbol": "BTCUSDT", "startTime": Y2020, "endTime": Y2020 + 60000, "limit": 5})
print(f"  [{code}] aggTrades = 可用 startTime 回填（可重建 order-flow，但 tick 級巨量）")

print("\n=== 4) 簽章/權限測試（只印狀態碼，不取資料）===")
print(f"  futures balance signed call → HTTP {_signed_status(FAPI, '/fapi/v2/balance')}")
print(f"  spot account  signed call → HTTP {_signed_status(SPOT, '/api/v3/account')}")
print("\n注：data 模態端點多數免簽章；auth 主要影響 rate limit 與帳戶端點，"
      "\n    不會解鎖 OI/LS/L2 的歷史（端點層級限制）。")
