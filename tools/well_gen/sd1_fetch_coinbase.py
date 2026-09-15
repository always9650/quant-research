"""session_drift1 P0a — fetch Coinbase Exchange public hourly candles for BTC-USD (2017-09 -> 2024-12-10, dev only).
Endpoint: GET https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=3600&start=..&end=..  (<=300 rows, newest first)
Cache: Datas/universal/coinbase_BTCUSD_1h.csv (time_utc, open, high, low, close, volume). Idempotent (resumes from last cached hour)."""
from __future__ import annotations
import json, subprocess, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Datas" / "universal" / "coinbase_BTCUSD_1h.csv"
START = pd.Timestamp("2017-09-01"); END = pd.Timestamp("2024-12-11")
URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"


def fetch(start: pd.Timestamp, end: pd.Timestamp):
    q = f"{URL}?granularity=3600&start={start.strftime('%Y-%m-%dT%H:%M:%SZ')}&end={end.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    for attempt in range(4):
        r = subprocess.run(["curl", "-s", "--max-time", "60", "-H", "User-Agent: rlhf-quant-research", q], capture_output=True, check=False)
        try:
            d = json.loads(r.stdout)
            if isinstance(d, list):
                return d
        except Exception:
            pass
        time.sleep(2.0 * (attempt + 1))
    return []


def main():
    have = pd.read_csv(OUT, parse_dates=["time_utc"]) if OUT.exists() else pd.DataFrame(columns=["time_utc", "open", "high", "low", "close", "volume"])
    cur = (pd.to_datetime(have.time_utc).max() + pd.Timedelta(hours=1)) if len(have) else START
    rows = []; n_req = 0
    while cur < END:
        nxt = min(cur + pd.Timedelta(hours=300), END)
        d = fetch(cur, nxt); n_req += 1
        for t, lo, hi, op, cl, vol in d:
            rows.append((pd.Timestamp(int(t), unit="s"), op, hi, lo, cl, vol))
        cur = nxt
        time.sleep(0.15)
        if n_req % 25 == 0:
            print(f"  {n_req} requests, up to {cur.date()}, rows {len(rows)}", flush=True)
    new = pd.DataFrame(rows, columns=["time_utc", "open", "high", "low", "close", "volume"])
    allr = pd.concat([have, new], ignore_index=True).drop_duplicates("time_utc").sort_values("time_utc")
    allr = allr[(allr.time_utc >= START) & (allr.time_utc < END)]
    allr.to_csv(OUT, index=False)
    print(f"coinbase BTC-USD 1h: rows {len(allr)} {allr.time_utc.min()} -> {allr.time_utc.max()} (requests {n_req})")


if __name__ == "__main__":
    main()
