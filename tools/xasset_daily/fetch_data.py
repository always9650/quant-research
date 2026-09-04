"""Phase 0 data landing for xasset_daily_attention.

Sources (all free, no key):
  * Binance spot 1d klines   → crypto pool (9 USDT pairs) + PAXGUSDT (24/7 gold proxy)
  * Binance USDT-M fapi      → funding rate per perp (carry, real series)
  * yfinance 1d              → tradable macro carriers (ETF total-return via auto_adjust) + indices
  * FRED fredgraph CSV       → DGS10 / DGS2 / DFII10 / WALCL / M2SL (conditioning)
  * Dukascopy (best effort)  → 1h candles; logged as unavailable if throttled

Output: Datas/external/xasset_daily/{name}.parquet + fetch_log.tsv
Every series is stored with a UTC tz-aware 'ts' column = bar *open* time (crypto)
or calendar date at 00:00 UTC (daily macro/FRED). Alignment/shift is done in build_panel.py.
"""
from __future__ import annotations
import argparse, io, sys, time, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Datas" / "external" / "xasset_daily"
CRYPTO = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "TRXUSDT",
          "DOGEUSDT", "SOLUSDT", "AVAXUSDT"]
GOLD_247 = "PAXGUSDT"
# role → yfinance tickers. ETFs are tradable carriers; ^ tickers are conditioning-only.
YF = {
    "risk_on":   ["SPY", "QQQ", "ACWI"],
    "safe":      ["GLD", "TLT", "IEF", "UUP"],
    "real":      ["USO", "CL=F", "GC=F"],
    "cond":      ["^VIX", "^TNX"],
}
FRED = {"DGS10": 1, "DGS2": 1, "DFII10": 1, "WALCL": 2, "M2SL": 30}  # publication lag (days)

LOG = []
def log(name, src, ok, n, start, end, note=""):
    LOG.append(dict(name=name, source=src, ok=ok, n=n, start=str(start)[:10], end=str(end)[:10], note=note))
    print(f"[{'OK' if ok else 'FAIL'}] {name:12s} {src:9s} n={n:6d} {str(start)[:10]}→{str(end)[:10]} {note}")

def binance_klines(symbol, base="https://api.binance.com/api/v3/klines", interval="1d"):
    rows, start = [], 0
    while True:
        r = requests.get(base, params=dict(symbol=symbol, interval=interval, startTime=start, limit=1000), timeout=30)
        r.raise_for_status(); js = r.json()
        if not js: break
        rows += js
        if len(js) < 1000: break
        start = js[-1][0] + 1; time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["open_ms","Open","High","Low","Close","Volume","close_ms","qv","trades","tbb","tbq","x"])
    df = df.astype({c: float for c in ["Open","High","Low","Close","Volume","qv"]})
    df["ts"] = pd.to_datetime(df.open_ms, unit="ms", utc=True)
    return df[["ts","Open","High","Low","Close","Volume","qv","trades"]].drop_duplicates("ts")

def binance_funding(symbol):
    """fapi caps at 1000 rows and ignores startTime=0 → page with explicit [start,end] windows (1000×8h)."""
    rows = []
    start = int(pd.Timestamp("2019-09-01", tz="UTC").timestamp() * 1000)
    now = int(time.time() * 1000)
    step = 1000 * 8 * 3600 * 1000
    while start < now:
        end = min(start + step, now)
        r = requests.get("https://fapi.binance.com/fapi/v1/fundingRate",
                         params=dict(symbol=symbol, startTime=start, endTime=end, limit=1000), timeout=30)
        r.raise_for_status(); rows += r.json(); start = end + 1; time.sleep(0.12)
    df = pd.DataFrame(rows)
    if df.empty: return df
    df["ts"] = pd.to_datetime(df.fundingTime, unit="ms", utc=True)
    df["funding_rate"] = df.fundingRate.astype(float)
    return df.sort_values("ts")[["ts","funding_rate"]].drop_duplicates("ts")

def fred(series):
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", timeout=30); r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text)); df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df.value, errors="coerce")
    df["ts"] = pd.to_datetime(df.date, utc=True)
    return df.dropna()[["ts","value"]]

def yf_daily(ticker):
    import yfinance as yf
    df = yf.download(ticker, start="2010-01-01", interval="1d", auto_adjust=False, progress=False, threads=False)
    if df is None or df.empty: return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df = df.rename_axis("date").reset_index()
    df["ts"] = pd.to_datetime(df.date).dt.tz_localize("UTC")
    keep = [c for c in ["Open","High","Low","Close","Adj Close","Volume"] if c in df.columns]
    return df[["ts"] + keep].rename(columns={"Adj Close": "AdjClose"})

def dukascopy_probe():
    """Best-effort: one hourly-candle file. Returns note string."""
    u = "https://datafeed.dukascopy.com/datafeed/XAUUSD/2024/00/02/BID_candles_hour_1.bi5"
    try:
        r = requests.get(u, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        return f"http {r.status_code} bytes {len(r.content)}"
    except Exception as e:
        return f"unreachable: {type(e).__name__}"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-yf", action="store_true"); ap.add_argument("--skip-duka", action="store_true"); ap.add_argument("--only-funding", action="store_true")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    for s in ([] if a.only_funding else CRYPTO + [GOLD_247]):
        try:
            df = binance_klines(s); df.to_parquet(OUT / f"{s}_1d.parquet"); log(s, "binance", True, len(df), df.ts.min(), df.ts.max())
        except Exception as e: log(s, "binance", False, 0, "", "", repr(e)[:80])
    for s in CRYPTO:
        try:
            df = binance_funding(s)
            if df.empty: log(s+"_fund", "fapi", False, 0, "", "", "empty"); continue
            df.to_parquet(OUT / f"{s}_funding.parquet"); log(s+"_fund", "fapi", True, len(df), df.ts.min(), df.ts.max())
        except Exception as e: log(s+"_fund", "fapi", False, 0, "", "", repr(e)[:80])
    if a.only_funding:
        pd.DataFrame(LOG).to_csv(OUT / "fetch_log_funding.tsv", sep="\t", index=False); return
    for s, lag in FRED.items():
        try:
            df = fred(s); df.to_parquet(OUT / f"FRED_{s}.parquet"); log(s, "fred", True, len(df), df.ts.min(), df.ts.max(), f"pub_lag={lag}d")
        except Exception as e: log(s, "fred", False, 0, "", "", repr(e)[:80])
    if not a.skip_yf:
        for role, tks in YF.items():
            for t in tks:
                try:
                    df = yf_daily(t)
                    if df.empty: log(t, "yfinance", False, 0, "", "", "empty"); continue
                    name = t.replace("^", "").replace("=F", "_F")
                    df.to_parquet(OUT / f"YF_{name}.parquet"); log(t, "yfinance", True, len(df), df.ts.min(), df.ts.max(), f"role={role}")
                except Exception as e: log(t, "yfinance", False, 0, "", "", repr(e)[:80])
    if not a.skip_duka:
        log("XAUUSD_1h", "dukascopy", False, 0, "", "", dukascopy_probe())
    pd.DataFrame(LOG).assign(fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")).to_csv(OUT / "fetch_log.tsv", sep="\t", index=False)

if __name__ == "__main__":
    main()
