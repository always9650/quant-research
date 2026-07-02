"""L4 Stage 0 — materialize session-aware intraday raw OHLCV npy per frequency.

The frequency-ladder axis of the distribution-stable campaign. For each symbol in
the daily∩min basis it pulls native 1-min bars from ``tw_min.klines`` (via the
bug-fixed ``DataLoader`` 1MIN path — see ``.two`` suffix fix), then writes one
canonical raw store per frequency:

    Datas/{SYMBOL}_{FREQ}_OHLCV.npy   FREQ ∈ {1min, 5min, 15min, 60min}

Design (locked with user 2026-07-01):
* **session-aware resampling (叉路 A)**: buckets reset every trading day — bars are
  grouped by (date, ordinal_within_day // k) so no bucket ever straddles the
  overnight/close gap. TW is a continuous 09:00–13:30 session (no lunch break), so
  a 60-min bucket yields 09:00–10:00 … 13:00–13:30 (a 30-min partial tail bar).
  Ordinal-based bucketing (not clock-based) is robust to missing minutes and
  half-day sessions. OHLCV aggregation: O=first, H=max, L=min, C=last, V=sum.
* **daily-gap back-adjust**: corporate actions (ex-div/split/減資) show up as an
  overnight gap between day D close and day D+1 open. We build the per-day close
  series, run the daily total-return back-adjust (same detector as
  ``build_universe.back_adjust_ohlcv``, simple-return >10.5%), and multiply every
  intraday O/H/L/C of a day by that day's factor. Intraday within-day returns are
  untouched; only the overnight corp-action jump is removed. Consistent with the
  daily campaign's canonical store.
* **fixed v3 feature definitions (叉路 B)**: this builder only stores raw OHLCV;
  the SAME v3 window_sizes/feature set is applied downstream at every frequency
  (single-variable = frequency only). The *_1440 warmup-scale caveat (PAPER §5.5)
  is expected to shift with frequency and is itself a finding.

DB access goes through ``DataLoader._get_engine()`` (python-dotenv) — never reads
``.env`` directly (saga rule).

Example
-------
    uv run python tools/feature_diagnostics/dist_stable/build_intraday.py \
        --manifest autoresearch/feature_diag/tw_dist_stable/universe_manifest.csv \
        --freqs 1,5,15,60 --datas-dir Datas --limit 40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import numpy as np
import pandas as pd

from modules.params import Hyperparameters
from modules.load_data import DataLoader
from tools.feature_diagnostics.dist_stable.build_universe import (
    back_adjust_ohlcv, CORP_ACTION_THR,
)

FREQ_TAG = {1: "1min", 5: "5min", 15: "15min", 60: "60min"}
OHLCV = ["Date", "Open", "High", "Low", "Close", "Volume"]


def build_hp(datapath: str) -> Hyperparameters:
    hp = Hyperparameters()
    hp.datapath = datapath
    hp.data.kline_freq = "1MIN"
    hp.data.processor_version = "v3"
    hp.data.enable_data_process = False   # raw export path
    hp.data.enable_data_volume = True     # keep Volume
    return hp


def daily_back_adjust_intraday(df: pd.DataFrame, thr: float = CORP_ACTION_THR):
    """Back-adjust intraday O/H/L/C by per-DAY corporate-action factors.

    Corporate actions are overnight events → detected on the daily last-close
    series (reusing the daily detector), then broadcast to every intraday bar of
    that day. Returns (adjusted_df, n_events). Volume left raw.
    """
    df = df.sort_values("Date").reset_index(drop=True)
    day = df["Date"].dt.normalize()
    # per-day last close, in chronological day order
    daily_close = df.groupby(day)["Close"].last()
    daily = pd.DataFrame({"Date": daily_close.index, "Close": daily_close.values})
    _, n_events = back_adjust_ohlcv(daily, thr)   # for the event count
    # recompute the per-day factor explicitly (piecewise-constant, anchored=latest)
    close = daily["Close"].to_numpy(dtype=float)
    n = len(close)
    factor = np.ones(n)
    cum = 1.0
    for i in range(n - 1, 0, -1):
        factor[i] = cum
        prev = close[i - 1]
        if prev and np.isfinite(prev) and np.isfinite(close[i]):
            if abs(close[i] / prev - 1.0) > thr:
                cum *= close[i] / prev
    factor[0] = cum
    day_factor = dict(zip(daily["Date"].dt.normalize().to_numpy(), factor))
    f = day.map(day_factor).to_numpy(dtype=float)
    out = df.copy()
    for col in ("Open", "High", "Low", "Close"):
        out[col] = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float) * f
    return out, int(n_events)


def session_resample(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Session-aware resample of 1-min bars to k-min bars. Buckets reset each
    trading day (ordinal_within_day // k). O/H/L/C/V aggregated; the bar's Date is
    the timestamp of the LAST 1-min bar in the bucket (bucket-close)."""
    if k == 1:
        return df[OHLCV].reset_index(drop=True)
    df = df.sort_values("Date").reset_index(drop=True)
    day = df["Date"].dt.normalize()
    ordinal = df.groupby(day).cumcount()          # 0-based position within day
    bucket = ordinal // k
    grp = [day.values, bucket.values]
    agg = df.groupby(grp).agg(
        Date=("Date", "last"),
        Open=("Open", "first"),
        High=("High", "max"),
        Low=("Low", "min"),
        Close=("Close", "last"),
        Volume=("Volume", "sum"),
    ).reset_index(drop=True)
    return agg.sort_values("Date").reset_index(drop=True)[OHLCV]


def load_native_1min(loader: DataLoader, symbol: str):
    for df, sym in loader.load_stocks([symbol], force_raw=True):
        if sym == symbol and df is not None and not df.empty:
            df = df.copy()
            df["Date"] = pd.to_datetime(df["Date"])
            for c in ("Open", "High", "Low", "Close", "Volume"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            return df.dropna(subset=["Close"]).reset_index(drop=True)
    return None


def write_npy(df: pd.DataFrame, symbol: str, freq_tag: str, datas_dir: str):
    stem = f"{symbol.upper()}_{freq_tag}_OHLCV"
    with open(os.path.join(datas_dir, f"{stem}.txt"), "w") as f:
        for c in df.columns:
            f.write(f"{c}\n")
    np.save(os.path.join(datas_dir, f"{stem}.npy"), df.to_numpy())


def main():
    ap = argparse.ArgumentParser(description="L4 Stage 0: intraday raw npy per freq")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--freqs", default="1,5,15,60",
                    help="comma minutes ⊆ {1,5,15,60}")
    ap.add_argument("--datas-dir", default="Datas")
    ap.add_argument("--symbols", default="",
                    help="comma symbol list; overrides manifest ordering")
    ap.add_argument("--limit", type=int, default=0, help="smoke-test: first N symbols")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip a symbol if all requested freq npy already exist")
    ap.add_argument("--no-back-adjust", action="store_true")
    ap.add_argument("--out", default=os.path.join(
        "autoresearch", "feature_diag", "tw_dist_stable", "l4_intraday_basis"))
    args = ap.parse_args()

    freqs = [int(x) for x in args.freqs.split(",") if x]
    for k in freqs:
        if k not in FREQ_TAG:
            raise SystemExit(f"unsupported freq {k}; choose ⊆ {sorted(FREQ_TAG)}")
    back_adjust = not args.no_back_adjust
    os.makedirs(args.datas_dir, exist_ok=True)

    man = pd.read_csv(args.manifest)
    if args.symbols:
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        syms = man["symbol"].astype(str).tolist()
    if args.limit:
        syms = syms[: args.limit]

    hp = build_hp(args.datas_dir)
    loader = DataLoader(hp)
    print(f"L4 intraday build: {len(syms)} symbols × freqs={freqs} "
          f"(back_adjust={back_adjust})", flush=True)

    rows, no_min, n_events_total = [], 0, 0
    for i, sym in enumerate(syms, 1):
        if args.skip_existing and all(
            os.path.exists(os.path.join(
                args.datas_dir, f"{sym.upper()}_{FREQ_TAG[k]}_OHLCV.npy"))
                for k in freqs):
            # already built — still record in the basis so the CSV is complete
            fine_p = os.path.join(args.datas_dir, f"{sym.upper()}_1min_OHLCV.npy")
            n1 = int(len(np.load(fine_p, allow_pickle=True, mmap_mode="r"))) \
                if os.path.exists(fine_p) else -1
            rows.append({"symbol": sym, "n_1min": n1, "first_t": "",
                         "last_t": "", "n_corp_actions": -1})
            continue
        native = load_native_1min(loader, sym)
        if native is None or len(native) < 300:
            no_min += 1
            print(f"  [{i}/{len(syms)}] {sym}: no/short 1min, skipped", flush=True)
            continue
        n_events = 0
        if back_adjust:
            native, n_events = daily_back_adjust_intraday(native)
            n_events_total += n_events
        for k in freqs:
            res = session_resample(native, k)
            write_npy(res, sym, FREQ_TAG[k], args.datas_dir)
        rows.append({
            "symbol": sym, "n_1min": int(len(native)),
            "first_t": str(native["Date"].iloc[0]),
            "last_t": str(native["Date"].iloc[-1]),
            "n_corp_actions": n_events,
        })
        if i % 25 == 0 or i == len(syms):
            print(f"  [{i}/{len(syms)}] built {len(rows)}, no_min {no_min}", flush=True)

    basis = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    basis.to_csv(args.out + ".csv", index=False)
    summary = {
        "n_built": int(len(basis)),
        "n_no_min": int(no_min),
        "n_requested": int(len(syms)),
        "freqs": freqs,
        "back_adjust": back_adjust,
        "corp_actions_total": int(n_events_total),
        "median_n_1min": int(basis["n_1min"].median()) if len(basis) else 0,
    }
    with open(args.out + "_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n=== L4 intraday basis summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"-> {args.out}.csv")


if __name__ == "__main__":
    main()
