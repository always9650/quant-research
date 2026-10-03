"""V5 processor on DAILY bars, re-parametrised for the daily clock.

design.md §5.2.3 Phase 2: `processor_version=v5` with the periods rewritten
for days. The 1MIN defaults ([1,5,30,240,1440]) mean 5.7 YEARS on a daily
series -- longer than DEV -- so the whole span would be warmup. Daily values:

    window_sizes                [5, 20, 60]
    multi_scale_return_periods  [1, 5, 20, 60]
    signed_structure_periods    [5, 20, 60]
    spectral_windows            [64]
    residual_windows            [20, 60]
    ehlers_norm_window          60
    wavelet levels 3 / energy 20 / norm 60
    momentum_regime_ma_window   120
    MTF broadcast off (needs 1MIN), hour/minute off, Volume on
    -> warmup 64 bars, 143 feature columns

Timing: a feature row built from bars up to and including day d is only known
at close(d). The selector decides at 13:00 of day t, so the row for decision
day t is the row built through d = t-1: every column is shifted forward one
trading day per symbol before it is stored. `.attrs['known_at']` is tagged
'close_t_minus_1' accordingly.

    uv run python tools/tw_xsec/v5_daily.py --out Datas/tw_xsec_v5_daily.pkl
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

RAW_COLS = ("Open", "High", "Low", "Close", "Volume")


def daily_hp():
    from modules.params import Hyperparameters
    hp = Hyperparameters()
    d = hp.data
    d.processor_version = "v5"
    d.kline_freq = "1DAY"
    d.enable_data_volume = True
    d.window_sizes = [5, 20, 60]
    d.multi_scale_return_periods = [1, 5, 20, 60]
    d.signed_structure_periods = [5, 20, 60]
    d.spectral_windows = [64]
    d.residual_windows = [20, 60]
    d.ehlers_norm_window = 60
    d.wavelet_levels = 3
    d.wavelet_energy_window = 20
    d.wavelet_norm_window = 60
    d.enable_mtf_broadcast = False
    d.enable_hour_minute_features = False
    d.momentum_regime_ma_window = 120
    d.long_rank_window = 252
    return hp


def _one(args):
    sym, df = args
    from modules.processors.realtime_dataprocessor_v5 import RealTimeDataProcessorV5
    proc = RealTimeDataProcessorV5(hp=daily_hp())
    try:
        out = proc.process(df.copy())
    except Exception as e:      # noqa: BLE001 -- one bad symbol must not kill the build
        return sym, None, repr(e)
    out = out.drop(columns=[c for c in RAW_COLS if c in out.columns])
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.set_index("Date").sort_index()
    out = out.shift(1).iloc[1:]                     # known at close(t-1)
    out["sym"] = sym
    return sym, out, None


def build(start: str, workers: int) -> pd.DataFrame:
    from sqlalchemy import text
    from modules.tw_price_basis import ACCEPT_RAW_OR_UNKNOWN, enforce_basis, select_list
    from tools.tw_xsec.common import get_engine, norm_symbol
    engine = get_engine()
    raw = pd.read_sql(text("SELECT symbol,date,open,high,low,close,volume,"
                           f"{select_list(engine, with_adj_close=False)} "
                           "FROM tw_daily.bars WHERE date >= :s ORDER BY symbol, date"),
                      engine, params={"s": start})
    raw.columns = ["Symbol", "Date", "Open", "High", "Low", "Close", "Volume",
                   "price_basis"]
    # V5 的特徵全是同軌內的比值／zscore，口徑不明不會讓它們錯，但會讓「這批特徵算在
    # 什麼價上」無法回答——所以口徑分布跟著 artifact 一起落地（見下方 attrs）。
    raw = enforce_basis(raw, accept=ACCEPT_RAW_OR_UNKNOWN, site="tw_xsec.v5_daily.build")
    basis_meta = raw.attrs["price_basis"]
    raw["sym"] = raw.Symbol.map(norm_symbol)
    ex_syms = set(pd.read_pickle(os.path.join(PROJECT_ROOT, "Datas", "tw_xsec_exec.pkl")).sym.unique())
    jobs = [(s, g.drop(columns=["Symbol", "sym"]).reset_index(drop=True))
            for s, g in raw.groupby("sym") if s in ex_syms and len(g) > 200]
    print(f"{len(jobs)} symbols to process with {workers} workers", flush=True)
    t0 = time.time()
    parts, bad = [], []
    with ProcessPoolExecutor(workers) as pool:
        for i, (s, out, err) in enumerate(pool.map(_one, jobs, chunksize=4)):
            if out is None:
                bad.append((s, err))
            else:
                parts.append(out)
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(jobs)}  {time.time()-t0:5.0f}s", flush=True)
    if bad:
        print(f"  failed: {bad[:10]}", flush=True)
    long = pd.concat(parts).reset_index().set_index(["Date", "sym"]).sort_index()
    long.index.names = ["date", "sym"]
    long.attrs["known_at"] = "close_t_minus_1"
    long.attrs["price_basis"] = basis_meta
    return long


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="Datas/tw_xsec_v5_daily.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    long = build(a.start, a.workers)
    long.to_pickle(a.out)
    print(f"saved {a.out} {long.shape} {long.index.get_level_values(0).min().date()}.."
          f"{long.index.get_level_values(0).max().date()} symbols="
          f"{long.index.get_level_values(1).nunique()}", flush=True)


if __name__ == "__main__":
    main()
