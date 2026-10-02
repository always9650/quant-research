"""TWD-DAT-002 Stage C: the OTHER term bug (a) contaminates -- `turnover`.

Stage A/B measured the `>= 5 TWD` price floor, which Stage A then showed is nearly
redundant underneath the liquidity filter. But `Panels.turnover` is
`volume * raw_close` (tw_xsec/common.py:64), and `raw_close` is the SAME adjusted
track bug (a) is about. So the liquidity filter `median_20(turnover) >= 2e7` -- the
term that actually binds -- reads an understated turnover in the past (2019 adjusted
close is ~17% below raw), making the filter STRICTER there and dropping names.

That is the direction and the window `instrument_fixes.yaml` 2b3e341 claimed
("2019-22 drops 4-6% of names"), which Stage A could not reproduce from the price
floor alone. This script asks whether the claim was about this term instead.

Cheapest-first, same as Stage A: pool membership only, no carrier, no null.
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
from tools.tw_xsec.common import (LIQ_WINDOW, MIN_LIQ_TWD, MIN_PRICE, bar_complete_mask,
                                  get_engine, locked_at_1300)

sys.path.insert(0, os.path.dirname(__file__))
from s3_displacement import raw_close_panel  # noqa: E402

CAMP = os.path.join(PROJECT_ROOT, "autoresearch", "tw_pool_exposure_calib")
REPORTS = os.path.join(CAMP, "reports")


def pool(p, ex, px_floor: pd.DataFrame, px_turn: pd.DataFrame) -> pd.DataFrame:
    """aprime, with the price floor and the turnover track selectable independently."""
    liq = (p.volume * px_turn).rolling(LIQ_WINDOW).median()
    hyg = (p.volume.gt(0) & px_floor.ge(MIN_PRICE) & liq.ge(MIN_LIQ_TWD)
           & p.raw_return.notna())
    ok = hyg & ex["vw30"].notna() & ex["vw15"].notna() & ex["vwpc"].notna()
    return ok & bar_complete_mask(ex) & ~locked_at_1300(p, ex)


def yearly(a: pd.DataFrame, b: pd.DataFrame, lab_a: str, lab_b: str) -> pd.DataFrame:
    rows = []
    for y, idx in a.groupby(a.index.year).groups.items():
        A, B = a.loc[idx], b.loc[idx]
        inter = (A & B).sum(axis=1)
        union = (A | B).sum(axis=1)
        rows.append({
            "year": y,
            f"{lab_a}_names": float(A.sum(axis=1).mean()),
            f"{lab_b}_names": float(B.sum(axis=1).mean()),
            "delta_names": float(B.sum(axis=1).mean() - A.sum(axis=1).mean()),
            "pct_vs_a": float((B.sum(axis=1).mean() / max(A.sum(axis=1).mean(), 1e-9) - 1) * 100),
            "intersect_pct_med": float((inter / union.replace(0, np.nan)).median() * 100),
            "added_by_b": int((~A & B).sum().sum()),
            "dropped_by_b": int((A & ~B).sum().sum()),
            "cells_a": int(A.sum().sum()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", dest="exec_pkl", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--rawpx-cache", default=None)
    a = ap.parse_args()
    os.makedirs(REPORTS, exist_ok=True)
    t0 = time.time()

    kw = {k: v for k, v in (("exec_pkl", a.exec_pkl), ("cache", a.cache)) if v}
    p, ex = load_panels(**kw)
    print(f"panels {p.adj_close.shape} ({time.time()-t0:.0f}s)", flush=True)

    if a.rawpx_cache and os.path.exists(a.rawpx_cache):
        raw_px = pd.read_pickle(a.rawpx_cache)
    else:
        raw_px = raw_close_panel(get_engine())
        if a.rawpx_cache:
            pd.to_pickle(raw_px, a.rawpx_cache)
    raw_px = raw_px.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    print(f"raw px {raw_px.shape} ({time.time()-t0:.0f}s)", flush=True)

    adj = p.raw_close                      # the contaminated ("raw") track
    # orig  : both terms on the adjusted track -- today's published pool
    # fixT  : turnover on the true raw track, price floor left as published
    # fixBT : both terms on the true raw track -- the fully corrected pool
    #
    # fixBT's price floor takes `raw_px.shift(1)` (previous close) to stay identical
    # to Stage B's fixB, which is L-OP07's literal fix; the turnover term takes the
    # same-day track because `turnover` is a same-day quantity and the liquidity
    # filter already lags it through `rolling(LIQ_WINDOW).median()`. The asymmetry is
    # deliberate, not an oversight -- neither term reads a future bar.
    pools = {
        "orig": pool(p, ex, adj, adj),
        "fixT": pool(p, ex, adj, raw_px),
        "fixBT": pool(p, ex, raw_px.shift(1), raw_px),
    }
    for k, v in pools.items():
        print(f"  {k}: {v.sum(axis=1).mean():.2f} names/day", flush=True)

    # how understated is turnover, per year?
    both = adj.notna() & raw_px.notna()
    ratio = (adj / raw_px).where(both)
    turn_bias = {str(y): float(g.stack().median())
                 for y, g in ratio.groupby(ratio.index.year)}

    tabT = yearly(pools["orig"], pools["fixT"], "orig", "fixT")
    tabBT = yearly(pools["orig"], pools["fixBT"], "orig", "fixBT")
    print("\n=== turnover term only (orig -> fixT) ===")
    print(tabT.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n=== both terms (orig -> fixBT) ===")
    print(tabBT.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    tabT.to_csv(f"{REPORTS}/stageC_turnover_yearly.csv", index=False)
    tabBT.to_csv(f"{REPORTS}/stageC_both_yearly.csv", index=False)
    out = {
        "turnover_ratio_adj_over_raw_median_by_year": turn_bias,
        "names_mean": {k: float(v.sum(axis=1).mean()) for k, v in pools.items()},
        "fixT_vs_orig": tabT.to_dict("records"),
        "fixBT_vs_orig": tabBT.to_dict("records"),
    }
    with open(f"{REPORTS}/stageC_raw.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote stageC_* ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
