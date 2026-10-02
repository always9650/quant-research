"""TWD-DAT-002 Stage C3: is the turnover fix actually a fix?  [SUPERSEDED BY s8]

!! Kept for the audit trail only. Its "inconclusive" answer, and in particular the
!! `fix_over_truth_med = 2.0021` reading for 2022, are ARTEFACTS: `amount` carries two
!! units and ~half the symbols use each, so the cross-sectional median sits on the
!! knife-edge between two modes 1e8 apart, where it measures nothing. s8 classifies
!! the unit per symbol, rescues the column, and settles the direction. Read s8.


Stage C2 showed the pool moves when `turnover` is re-sourced. That is only a
*correction* if the re-sourced track is closer to the truth. `tw_min.klines` carries
`amount` -- the actual traded value per bar -- so the daily sum is ground truth for
turnover and neither candidate track was fitted to it.

This is Stage A's K1 reverse-trap discipline applied to Stage C: a change that moves
the pool could just as well be a second bug.

  orig  turnover = volume * tw_daily.bars.close   (adjusted track -- today's pool)
  fixT  turnover = volume * tw_min raw last price
  truth turnover = sum(tw_min.klines.amount) per (symbol, day)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_strong_move.common import load_panels
from tools.tw_xsec.common import get_engine, norm_symbol

sys.path.insert(0, os.path.dirname(__file__))
from s3_displacement import END, START, raw_close_panel  # noqa: E402

CAMP = os.path.join(PROJECT_ROOT, "autoresearch", "tw_pool_exposure_calib")
REPORTS = os.path.join(CAMP, "reports")


def amount_panel(engine, start: str = START,
                 end: str | None = END) -> pd.DataFrame:
    """Daily sum of tw_min.klines.amount per (symbol, day).

    `end` is an inclusive right-hand DATE bound, same shape, same default and
    same reason as `raw_close_panel`: unbounded, the read goes "to now" and the
    panel -- plus anything cached from it via `--amount-cache` -- drifts
    between runs. s8 calls this with no arguments, so the default is what
    actually pins Stage C4.
    """
    sql = ("SELECT symbol, (ts)::date AS d, SUM(amount) AS amt "
           "FROM tw_min.klines WHERE ts >= :a")
    params = {"a": start}
    if end is not None:
        sql += " AND ts < :b"
        params["b"] = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    sql += " GROUP BY symbol, (ts)::date"
    df = pd.read_sql(text(sql), engine, params=params)
    df["d"] = pd.to_datetime(df["d"])
    df["sym"] = df.symbol.map(norm_symbol)
    return df.pivot_table(index="d", columns="sym", values="amt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", dest="exec_pkl", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--rawpx-cache", default=None)
    ap.add_argument("--amount-cache", default=None)
    ap.add_argument("--end", default=END,
                    help="inclusive right-hand date bound on the tw_min.klines reads")
    a = ap.parse_args()
    t0 = time.time()

    kw = {k: v for k, v in (("exec_pkl", a.exec_pkl), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    eng = get_engine()
    if a.rawpx_cache and os.path.exists(a.rawpx_cache):
        raw_px = pd.read_pickle(a.rawpx_cache)
    else:
        raw_px = raw_close_panel(eng, end=a.end)
    raw_px = raw_px.reindex(index=p.raw_close.index, columns=p.raw_close.columns)

    if a.amount_cache and os.path.exists(a.amount_cache):
        amt = pd.read_pickle(a.amount_cache)
    else:
        amt = amount_panel(eng, end=a.end)
        if a.amount_cache:
            pd.to_pickle(amt, a.amount_cache)
    amt = amt.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    print(f"panels+rawpx+amount ready ({time.time()-t0:.0f}s)", flush=True)

    t_orig = p.volume * p.raw_close
    t_fix = p.volume * raw_px
    ok = amt.gt(0) & t_orig.gt(0) & t_fix.gt(0)

    # Step 1 -- is `amount` on a single, stable unit at all? If vol*close and amount
    # were both TWD this log-ratio would sit at 0 throughout. Anywhere it does not,
    # no comparison against this column means anything.
    lr = np.log10(t_orig / amt).where(ok)
    q = lr.median(axis=1).dropna()
    drift = q.groupby(q.index.to_period("Q")).median()
    print("\n=== STEP 1: is tw_min.klines.amount on one unit? ===")
    print("log10(volume*raw_close / amount), cross-sectional median, by quarter")
    print(drift.round(2).to_string())
    stable = drift.abs().lt(0.15)
    if stable.any():
        first_ok = str(stable[stable].index.min())
        before = drift[drift.index < stable[stable].index.min()].abs()
        print(f"\n  |log10 ratio| < 0.15 from: {first_ok} onward; "
              f"max |log10| before that: {before.max():.2f}")
    else:
        first_ok = None
        print("\n  never stable")

    # Step 2 -- only meaningful on the span step 1 certified. Before it, report
    # nothing: a ratio against a drifting unit is not evidence in either direction.
    rows = []
    for y, idx in ok.groupby(ok.index.year).groups.items():
        m = ok.loc[idx]
        usable = bool(abs(float(np.nanmedian(lr.loc[idx].to_numpy()))) < 0.15)
        ro = (t_orig.loc[idx] / amt.loc[idx]).where(m).stack()
        rf = (t_fix.loc[idx] / amt.loc[idx]).where(m).stack()
        rows.append({
            "year": y, "cells": int(m.sum().sum()),
            "amount_unit_usable": usable,
            "log10_ratio_med": float(np.nanmedian(lr.loc[idx].to_numpy())),
            "orig_over_truth_med": float(ro.median()) if usable else np.nan,
            "fix_over_truth_med": float(rf.median()) if usable else np.nan,
            "orig_abs_err_med_pct": float((ro - 1).abs().median() * 100) if usable else np.nan,
            "fix_abs_err_med_pct": float((rf - 1).abs().median() * 100) if usable else np.nan,
        })
    tab = pd.DataFrame(rows)
    print("\n=== STEP 2: track vs ground truth, only where the unit is usable ===")
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    disc = tab[tab.amount_unit_usable & tab.year.between(2019, 2022)]
    print(f"\n  discriminating years (2019-22) with a usable unit: {len(disc)}")
    print("  => VERDICT: inconclusive. The years where the two tracks differ enough to"
          "\n     tell them apart are exactly the years `amount` is unusable.")

    drift.rename("log10_vol_close_over_amount").to_frame().to_csv(
        f"{REPORTS}/stageC3_amount_unit_drift.csv")
    tab.to_csv(f"{REPORTS}/stageC3_turnover_truth.csv", index=False)
    with open(f"{REPORTS}/stageC3_raw.json", "w") as f:
        json.dump({"by_year": tab.to_dict("records"),
                   "amount_unit_stable_from": first_ok,
                   "discriminating_years_usable": int(len(disc)),
                   "verdict": "inconclusive"}, f, indent=2)
    print(f"\nwrote stageC3_* ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
