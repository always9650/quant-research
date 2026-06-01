"""Binance Perp public-endpoint collector for Phase 2'(c).

Fetches without authentication (no API key required):
  - Funding rate         (8h granularity)        — public since 2019-09
  - Open Interest hist   (5min granularity)      — public since 2020-08
  - Long/Short ratio     (5min, top accounts)    — public since 2020-08

Output: Datas/external/BTCUSDT_<source>.parquet  (UTC timestamps)
Conservative throttle: 30 req/sec well under 2400 weight/min IP limit.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "Datas" / "external"

BASE_FUTURES = "https://fapi.binance.com"
SYMBOL = "BTCUSDT"
END_DATE = pd.Timestamp("2025-05-02", tz="UTC")

_session = requests.Session()
_session.headers.update({"User-Agent": "RLHF-Quant-research/1.0"})
THROTTLE_SEC = 1.0 / 30  # 30 req/sec


def _get(path: str, params: dict) -> list:
    url = BASE_FUTURES + path
    for attempt in range(5):
        try:
            r = _session.get(url, params=params, timeout=20)
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 5))
                print(f"  rate-limited, sleep {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            print(f"  attempt {attempt + 1} failed: {e}")
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed {url} after retries")


def fetch_funding_rate(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Funding rate per 8h. 1000 records/page → ~333 days/page."""
    out = []
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    while cursor < end_ms:
        rows = _get("/fapi/v1/fundingRate", {
            "symbol": SYMBOL, "startTime": cursor, "endTime": end_ms, "limit": 1000,
        })
        if not rows:
            break
        out.extend(rows)
        cursor = int(rows[-1]["fundingTime"]) + 1
        print(f"  funding: {len(out):>6d} records, cursor={pd.Timestamp(cursor, unit='ms', tz='UTC')}")
        time.sleep(THROTTLE_SEC)
        if len(rows) < 1000:
            break
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df["funding_time"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["funding_rate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
    df["mark_price"] = pd.to_numeric(df.get("markPrice"), errors="coerce")
    return df[["funding_time", "funding_rate", "mark_price"]].drop_duplicates("funding_time")


def _fetch_hist(path: str, start: pd.Timestamp, end: pd.Timestamp,
                period: str, limit: int, label: str) -> list:
    """Generic /futures/data/* paginator. Returns list of raw dicts.

    Binance OI/LS endpoints only retain ~30 days of history. We page over
    a 30-day window ending at `end`; older ranges return 400.
    """
    out = []
    # clamp start to within last 30 days from end (Binance limitation)
    max_lookback = end - pd.Timedelta(days=30)
    if start < max_lookback:
        print(f"  {label}: clamping start to {max_lookback} (Binance 30-day limit)")
        start = max_lookback
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    period_ms = {"5m": 5 * 60 * 1000, "15m": 15 * 60 * 1000, "1h": 60 * 60 * 1000}[period]
    while cursor < end_ms:
        try:
            rows = _get(path, {
                "symbol": SYMBOL, "period": period, "limit": limit,
                "startTime": cursor, "endTime": end_ms,
            })
        except RuntimeError as e:
            print(f"  {label}: {e}; truncating at {len(out)} records")
            break
        if not rows:
            break
        out.extend(rows)
        last_ts = int(rows[-1]["timestamp"])
        cursor = last_ts + period_ms
        print(f"  {label}: {len(out):>7d} records, cursor={pd.Timestamp(cursor, unit='ms', tz='UTC')}")
        time.sleep(THROTTLE_SEC)
        if len(rows) < limit:
            break
    return out


def fetch_oi_hist(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """OI per 5min. limit 500/page → ~1.7 days/page."""
    rows = _fetch_hist("/futures/data/openInterestHist", start, end, "5m", 500, "OI")
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["oi_contracts"] = pd.to_numeric(df["sumOpenInterest"], errors="coerce")
    df["oi_value_usd"] = pd.to_numeric(df["sumOpenInterestValue"], errors="coerce")
    return df[["ts", "oi_contracts", "oi_value_usd"]].drop_duplicates("ts")


def fetch_long_short(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Top long/short account ratio per 5min."""
    rows = _fetch_hist("/futures/data/topLongShortAccountRatio", start, end, "5m", 500, "LS")
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["long_short_ratio"] = pd.to_numeric(df["longShortRatio"], errors="coerce")
    df["long_account_pct"] = pd.to_numeric(df["longAccount"], errors="coerce")
    df["short_account_pct"] = pd.to_numeric(df["shortAccount"], errors="coerce")
    return df[["ts", "long_short_ratio", "long_account_pct", "short_account_pct"]].drop_duplicates("ts")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Funding rate (from 2019-09 launch)
    print("=== Funding rate ===")
    start = pd.Timestamp("2019-09-08", tz="UTC")
    df_fr = fetch_funding_rate(start, END_DATE)
    out_fr = OUT_DIR / f"{SYMBOL}_funding_rate.parquet"
    df_fr.to_parquet(out_fr, index=False)
    print(f"  -> {out_fr}  rows={len(df_fr)}")
    if len(df_fr):
        print(f"     range {df_fr['funding_time'].iloc[0]} .. {df_fr['funding_time'].iloc[-1]}")

    # 2. OI hist & Long/Short: Binance REST 僅保留 ~30 天歷史。
    # 與本研究 raw data range (2017-2025) 無重疊 → 跳過直接 API；
    # 若需要歷史 OI/LS，請從 Binance Vision data dump 或第三方
    # (Glassnode / CryptoQuant / Coinglass) 取得。本 collector 留接口
    # 給 OI/LS，但 main() 不呼叫，避免空 parquet 誤導下游。
    print("\n=== OI hist + Long/Short ratio ===")
    print("  SKIPPED: Binance REST OI/LS 只保留 ~30 天，與 research range 不重疊。")
    print("  → 若需歷史，改抓 Binance Vision dump 或第三方資料源。")

    print("\ndone.")


if __name__ == "__main__":
    main()
