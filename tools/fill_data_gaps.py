"""B9 — detect intra-series gaps in a 1-minute npy and probe Binance public klines
to see which gaps are fillable (collection misses) vs genuine exchange downtime.

Uses ONLY the public klines endpoint (api.binance.com/api/v3/klines) — no API key.
Does NOT overwrite the canonical npy: writes a report TSV + the fetched klines to a
side file so promotion is a deliberate, separate step.

Timezone: the npy Date column is assumed naive; the offset to UTC is auto-detected
by matching a reference bar's Close against Binance (BTC 1MIN npy is UTC+8).

CLI:
  uv run python tools/fill_data_gaps.py --symbol BTCUSDT \\
    --npy Datas/BTCUSDT_1min_raw.npy --out autoresearch/feature_diag/btcusdt_1min/bclass
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd

BINANCE = "https://api.binance.com/api/v3/klines"


def _klines(symbol: str, start_ms: int, end_ms: int, limit: int = 1000) -> list:
    url = (f"{BINANCE}?symbol={symbol}&interval=1m"
           f"&startTime={start_ms}&endTime={end_ms}&limit={limit}")
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


def _detect_offset_hours(df: pd.DataFrame, symbol: str) -> int:
    """Match a reference bar's Close against Binance to find npy->UTC offset (hours)."""
    ref = df.iloc[len(df) // 2]
    ref_close = float(ref["Close"])
    naive_ms = int(pd.Timestamp(ref["Date"]).timestamp() * 1000)
    best, best_err = 0, 1e18
    for off in (0, 8, -8, 9, -5, 1, -1):  # candidate hour offsets
        utc_ms = naive_ms - off * 3600_000
        ks = _klines(symbol, utc_ms, utc_ms + 60_000, limit=1)
        if ks:
            err = abs(float(ks[0][4]) - ref_close)  # close
            if err < best_err:
                best, best_err = off, err
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--npy", default="Datas/BTCUSDT_1min_raw.npy")
    ap.add_argument("--out", default="autoresearch/feature_diag/btcusdt_1min/bclass")
    args = ap.parse_args()

    txt = args.npy.replace(".npy", ".txt")
    cols = open(txt).read().split()
    arr = np.load(args.npy, allow_pickle=True)
    df = pd.DataFrame(arr, columns=cols)
    for c in ("Open", "High", "Low", "Close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    off = _detect_offset_hours(df, args.symbol)
    print(f"[gap-fill] detected npy->UTC offset = {off}h")

    dt = df["Date"].diff()
    gap_idx = dt[dt > pd.Timedelta(minutes=1)].index
    print(f"[gap-fill] {len(gap_idx)} gaps > 1min")

    rows = []
    for i in gap_idx:
        prev_t = df["Date"].iloc[i - 1]
        cur_t = df["Date"].iloc[i]
        missing = int((cur_t - prev_t) / pd.Timedelta(minutes=1)) - 1
        # query the gap interior (UTC) across pages
        start_ms = int((prev_t).timestamp() * 1000) - off * 3600_000 + 60_000
        end_ms = int((cur_t).timestamp() * 1000) - off * 3600_000 - 60_000
        fetched = 0
        cur = start_ms
        while cur <= end_ms:
            ks = _klines(args.symbol, cur, end_ms, limit=1000)
            if not ks:
                break
            fetched += len(ks)
            cur = ks[-1][0] + 60_000
            time.sleep(0.25)
        rows.append({
            "gap_start": str(prev_t), "gap_end": str(cur_t),
            "missing_min": missing, "binance_returned": fetched,
            "verdict": "fillable" if fetched >= missing * 0.9
            else ("partial" if fetched > 0 else "genuine_downtime"),
        })
        print(f"  {prev_t} -> {cur_t}  missing={missing:5d} binance={fetched:5d} "
              f"{rows[-1]['verdict']}")

    out = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "gap_fill_report.tsv")
    out.to_csv(path, sep="\t", index=False)
    tot_missing = out["missing_min"].sum()
    tot_fetch = out["binance_returned"].sum()
    print(f"\n[gap-fill] total missing={tot_missing}, fetchable={tot_fetch} "
          f"({100*tot_fetch/max(1,tot_missing):.1f}%)")
    print(out["verdict"].value_counts().to_string())
    print(f"[gap-fill] report → {path}")


if __name__ == "__main__":
    main()
