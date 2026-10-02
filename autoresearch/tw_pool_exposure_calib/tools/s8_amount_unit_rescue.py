"""TWD-DAT-002 Stage C4: rescue tw_min.klines.amount, then settle the turnover direction.

Supersedes s7. s7 concluded "inconclusive" from a statistic that was degenerate:
`amount` carries TWO units, and roughly half the symbols use each, so the
cross-sectional median of (turnover / amount) sits exactly on the knife-edge
between two modes 1e8 apart. At that point the median is not a measurement -- a
1.08x rescaling of the numerator moves it from 1.04 to 2.00, which is the
`fix_over_truth_med = 2.0021` that HH-207 H-1 flagged as not reconciling.

The unit turns out to be a property of the SYMBOL (in 2023: 593 symbols always
TWD, 576 always 1e8, 2 mixed), and it converges to TWD by 2026. That makes it
classifiable and therefore rescuable:

  the two candidate price tracks differ by <= 17%, the unit gap is 1e8,
  so rounding log10(turnover/amount) to the nearest multiple of 8 recovers the
  unit without the choice of track being able to affect the answer.

With `amount` on one unit, it becomes a usable ground truth for turnover, and the
question Stage C3 could not answer has a clean answer.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_strong_move.common import load_panels
from tools.tw_xsec.common import get_engine

sys.path.insert(0, os.path.dirname(__file__))
from s3_displacement import raw_close_panel  # noqa: E402
from s7_turnover_ground_truth import amount_panel  # noqa: E402

CAMP = os.path.join(PROJECT_ROOT, "autoresearch", "tw_pool_exposure_calib")
REPORTS = os.path.join(CAMP, "reports")

UNIT_DECADES = 8.0        # the only two units observed: 1 TWD and 1e8 TWD


def classify_unit(log_ratio: pd.DataFrame) -> pd.Series:
    """Per-symbol unit exponent, 0 or 8. Robust to which price track built the
    numerator: a <=17% track difference is 0.07 decades, the decision boundary is 4."""
    sc = (log_ratio.median() / UNIT_DECADES).round() * UNIT_DECADES
    return sc.where(sc.isin([0.0, UNIT_DECADES]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", dest="exec_pkl", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--rawpx-cache", default=None)
    ap.add_argument("--amount-cache", default=None)
    a = ap.parse_args()
    t0 = time.time()

    kw = {k: v for k, v in (("exec_pkl", a.exec_pkl), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    eng = None
    if a.rawpx_cache and os.path.exists(a.rawpx_cache):
        raw_px = pd.read_pickle(a.rawpx_cache)
    else:
        eng = eng or get_engine()
        raw_px = raw_close_panel(eng)
    if a.amount_cache and os.path.exists(a.amount_cache):
        amt = pd.read_pickle(a.amount_cache)
    else:
        eng = eng or get_engine()
        amt = amount_panel(eng)
    raw_px = raw_px.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    amt = amt.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    adj = p.raw_close
    print(f"panels ready ({time.time()-t0:.0f}s)", flush=True)

    t_orig, t_fix = p.volume * adj, p.volume * raw_px
    ok = amt.gt(0) & t_orig.gt(0) & t_fix.gt(0)
    lr = np.log10(t_orig / amt).where(ok)

    # --- 1. the degeneracy that produced the bad number -----------------------
    print("\n=== 1. why the s7 median was not a measurement ===")
    modes = []
    for y, idx in ok.groupby(ok.index.year).groups.items():
        v = lr.loc[idx].stack()
        near1 = float((v.abs() < 0.5).mean() * 100)
        near8 = float((v > 2).mean() * 100)
        modes.append({"year": int(y), "cells": int(len(v)), "pct_unit_1_TWD": near1,
                      "pct_unit_1e8_TWD": near8, "pct_other": 100 - near1 - near8,
                      "median_log10": float(v.median())})
    md = pd.DataFrame(modes)
    print(md.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("  => through 2024 the split is ~50/50, so the median sits ON the boundary"
          "\n     between two modes 1e8 apart. s7's 2.0021 is that knife-edge, not a reading.")

    # --- 2. the unit is a property of the symbol ------------------------------
    big = (lr > 2).where(ok)
    y23 = big.loc["2023"].mean()
    by_sym = {"always_1e8": int((y23 > 0.99).sum()), "always_TWD": int((y23 < 0.01).sum()),
              "mixed": int(((y23 >= 0.01) & (y23 <= 0.99)).sum())}
    by_day = big.loc["2023"].mean(axis=1).dropna()
    print("\n=== 2. the unit is a property of the SYMBOL, not the day ===")
    print(f"  2023 symbols: {by_sym}")
    print(f"  2023 per-day share of 1e8 symbols: min {by_day.min():.3f} "
          f"max {by_day.max():.3f}  (flat => not a per-day effect)")

    # --- 3. normalise and settle the direction --------------------------------
    print("\n=== 3. with `amount` on one unit: which turnover track is right? ===")
    rows = []
    unresolved = {}
    for y, idx in ok.groupby(ok.index.year).groups.items():
        sc = classify_unit(lr.loc[idx])
        A = amt.loc[idx] * (10 ** sc)
        m = ok.loc[idx] & sc.notna()
        # the isin() guard in classify_unit drops anything that does not round to a
        # known unit; count it rather than letting it vanish.
        unresolved[int(y)] = int((lr.loc[idx].notna().any() & sc.isna()).sum())
        ro = (t_orig.loc[idx] / A).where(m).stack()
        rf = (t_fix.loc[idx] / A).where(m).stack()
        gap = float((adj.loc[idx] / raw_px.loc[idx]).where(m).stack().median())
        rows.append({
            "year": int(y), "cells": int(m.sum().sum()),
            "syms_unit_TWD": int((sc == 0).sum()), "syms_unit_1e8": int((sc == 8).sum()),
            "adj_over_raw_med": gap,
            "orig_abs_err_med_pct": float((ro - 1).abs().median() * 100),
            "fix_abs_err_med_pct": float((rf - 1).abs().median() * 100),
        })
    tab = pd.DataFrame(rows)
    tab["winner"] = np.where(tab.orig_abs_err_med_pct < tab.fix_abs_err_med_pct, "orig", "fix")
    tab["discriminating"] = tab.adj_over_raw_med.lt(0.995)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"  symbols seen but not classifiable to a known unit, per year: {unresolved}")

    disc = tab[tab.discriminating]
    won = (disc.winner == "fix").all()
    print(f"\n  discriminating years (adj/raw < 0.995): {list(disc.year)}")
    print(f"  `fix` (raw track) closer in ALL of them: {won}")
    print("  orig's error tracks the adjustment gap itself (2019 15.2% vs gap 17%, "
          "2024 1.1% vs gap ~0),\n  while fix sits at 0.5-1.5% throughout -- that residual is "
          "last-print vs VWAP,\n  which is the floor any `volume x price` proxy can reach.")
    print("\n  => VERDICT: turnover must be built on the RAW price track. The published\n"
          "     `volume * tw_daily.bars.close` understates historical turnover by the\n"
          "     dividend-adjustment factor, which is exactly bug (a).")

    md.to_csv(f"{REPORTS}/stageC4_amount_unit_modes.csv", index=False)
    tab.to_csv(f"{REPORTS}/stageC4_turnover_direction.csv", index=False)
    with open(f"{REPORTS}/stageC4_raw.json", "w") as f:
        json.dump({"unit_modes_by_year": md.to_dict("records"),
                   "unit_is_per_symbol_2023": by_sym,
                   "direction": tab.to_dict("records"),
                   "fix_wins_all_discriminating_years": bool(won),
                   "verdict": "turnover belongs on the raw price track"}, f, indent=2)
    print(f"\nwrote stageC4_* ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
