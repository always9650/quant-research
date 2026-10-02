"""HH-101 cheapest-first test (card §可行性): name intersection + per-year exclusion rate.

Two questions, one pass over the data:

  Q1 (task: source verification) -- is `tw_daily.bars.close` really dividend-adjusted?
      ratio(t) = db_close(t) / raw_px_last(t) from tw_min.klines. If the DB column is
      auto_adjust'ed, ratio < 1 in the past and steps UP at every ex-dividend date,
      reaching 1.0 after the last payout. A non-monotone / plateaued ratio inside one
      symbol is the `ON CONFLICT DO NOTHING` stale-factor signature.

  Q2 (K1 gate) -- swap ONLY the `>= 5 TWD` term of hygiene_mask from the adjusted close
      to the raw close, and report the name intersection + per-year exclusion delta.
      K1: intersection < 90% => STOP, suspect a second bug in the fix.

Deliberately does NOT build the exec cache: this is the < 1 hour read the card asks for
before committing to the full null/mom20 rerun.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.common import (LIQ_WINDOW, MIN_LIQ_TWD, MIN_PRICE, get_engine,
                                  load_daily_panels, norm_symbol)

sys.path.insert(0, os.path.dirname(__file__))
from s3_displacement import date_bound, exclusive_bound  # noqa: E402

CAMP = os.path.join(PROJECT_ROOT, "autoresearch", "tw_pool_exposure_calib")
OUT = os.path.join(CAMP, "reports", "stageA")
os.makedirs(OUT, exist_ok=True)
START = "2018-12-01"   # one month of run-up so shift(1)/rolling(20) is warm at 2019-01-02
# Right-hand bound, inclusive. Without it the run reads the live DB "to now", so the
# current (unfinished) year's means drift between runs and code_hash pins nothing.
END = "2026-10-02"


def raw_close_panel(engine, start: str = START, end: str = END) -> pd.DataFrame:
    """Daily RAW last print per (symbol, date), straight from tw_min.klines.

    This is the same quantity `build_exec.py` calls `px_last`, i.e. exactly what
    `Datas/tw_min_close_panel.pkl`["last"] holds -- rebuilt from the table the pkl
    was itself derived from, because the share holding the pkl is unreachable.

    `end` is an inclusive right-hand DATE bound, same shape and same reason as
    s3/s7: `exclusive_bound` refuses a time part, because `+1 day` and the
    `%Y-%m-%d` round-trip would widen `2026-09-08 11:30` back into all of
    2026-09-08 and hand back a whole extra day of bars.
    """
    sql = """
    SELECT symbol, (ts)::date AS d,
           (array_agg(close ORDER BY ts DESC))[1] AS px_last
    FROM tw_min.klines
    WHERE ts >= :a AND ts < :b
    GROUP BY symbol, (ts)::date
    """
    df = pd.read_sql(text(sql), engine,
                     params={"a": start, "b": exclusive_bound(end)})
    df["d"] = pd.to_datetime(df["d"])
    df["sym"] = df.symbol.map(norm_symbol)
    return df.pivot_table(index="d", columns="sym", values="px_last")


def main(end: str = END) -> None:
    eng = get_engine()
    print(f"window: {START} .. {end} (inclusive)", flush=True)
    print("loading tw_daily.bars panels ...", flush=True)
    p = load_daily_panels(start=START, engine=eng, end=end)
    print(f"  daily: {p.raw_close.shape} symbols={p.meta['n_symbols']} "
          f"corp_action_events={p.meta['corp_action_events']}", flush=True)

    print("loading raw close panel from tw_min.klines ...", flush=True)
    raw = raw_close_panel(eng, end=end)
    print(f"  tw_min: {raw.shape}", flush=True)

    # ---- align on the intersection of both tracks -------------------------------
    idx = p.raw_close.index.intersection(raw.index)
    idx = idx[idx <= pd.Timestamp(end)]   # every panel below is reindexed on idx
    cols = p.raw_close.columns.intersection(raw.columns)
    print(f"  aligned: {len(idx)} dates x {len(cols)} symbols", flush=True)

    dbc = p.raw_close.reindex(index=idx, columns=cols)   # tw_daily 'close'  (suspect: adjusted)
    rawc = raw.reindex(index=idx, columns=cols)          # tw_min  px_last   (true raw quote)
    vol = p.volume.reindex(index=idx, columns=cols)

    # ================= Q1: is db_close adjusted? =================================
    ratio = dbc / rawc.replace(0, np.nan)
    ratio = ratio.where(np.isfinite(ratio))
    yr = pd.Series(idx.year, index=idx)
    q1 = pd.DataFrame({
        "n_cells": ratio.notna().sum(axis=1).groupby(yr).sum(),
        "median_ratio": ratio.stack().groupby(ratio.stack().index.get_level_values(0).year).median(),
        "pct_cells_ratio_lt_0p999": (ratio.lt(0.999).sum(axis=1) / ratio.notna().sum(axis=1)
                                     .replace(0, np.nan)).groupby(yr).median() * 100,
    })
    q1.index.name = "year"
    print("\n=== Q1  db_close / raw_px_last  by year ===")
    print(q1.round(4).to_string())
    q1.to_csv(f"{OUT}/q1_ratio_by_year.csv")

    # per-symbol ratio trajectory for a few dividend-paying names
    cand = ["2330", "2412", "1101", "2882", "0050"]
    cand = [c for c in cand if c in ratio.columns]
    traj = ratio[cand].resample("QE").median()
    print("\n=== Q1  quarterly median ratio, sample symbols ===")
    print(traj.round(4).to_string())
    traj.to_csv(f"{OUT}/q1_ratio_trajectory.csv")

    # ex-dividend step detection: where does the ratio jump inside one symbol?
    steps = []
    for s in cand:
        r = ratio[s].dropna()
        if r.empty:
            continue
        j = (r / r.shift(1) - 1.0).abs()
        big = j[j > 0.002]
        steps.append(pd.DataFrame({"sym": s, "date": big.index,
                                   "ratio_before": r.shift(1).reindex(big.index).values,
                                   "ratio_after": r.reindex(big.index).values,
                                   "step_pct": big.values * 100}))
    if steps:
        st = pd.concat(steps, ignore_index=True)
        st.to_csv(f"{OUT}/q1_ratio_steps.csv", index=False)
        print(f"\n=== Q1  ratio steps > 0.2% (n={len(st)}) -- first 25 ===")
        print(st.head(25).round(4).to_string(index=False))
        print("\nsteps per symbol:")
        print(st.groupby("sym").size().to_string())

    # ================= Q2: hygiene mask, one axis swapped ========================
    turnover = vol * dbc                      # untouched (card: only the >=5 term moves)
    liq = turnover.rolling(LIQ_WINDOW).median()
    raw_return = dbc / dbc.shift(1) - 1.0     # untouched
    base = vol.gt(0) & liq.ge(MIN_LIQ_TWD) & raw_return.notna()

    masks = {
        "orig":  base & dbc.ge(MIN_PRICE),                 # today's (buggy) filter
        "fixA":  base & rawc.ge(MIN_PRICE),                # pure price-track swap, same day
        "fixB":  base & rawc.shift(1).ge(MIN_PRICE),       # L-OP07 wording: RAW *prev* close
    }
    # restrict to the campaign's DEV window onward
    keep = idx >= pd.Timestamp("2019-01-02")
    masks = {k: v.loc[keep] for k, v in masks.items()}
    yr2 = pd.Series(masks["orig"].index.year, index=masks["orig"].index)

    rows = []
    for name, m in masks.items():
        n = m.sum(axis=1)
        rows.append(pd.DataFrame({"variant": name, "year": yr2.values,
                                  "n_names": n.values}, index=m.index))
    cnt = pd.concat(rows).groupby(["variant", "year"]).n_names.mean().unstack(0)
    cnt["delta_fixA"] = cnt["fixA"] - cnt["orig"]
    cnt["delta_fixB"] = cnt["fixB"] - cnt["orig"]
    cnt["excl_rate_A_pct"] = cnt["delta_fixA"] / cnt["fixA"].replace(0, np.nan) * 100
    cnt["excl_rate_B_pct"] = cnt["delta_fixB"] / cnt["fixB"].replace(0, np.nan) * 100
    print("\n=== Q2  mean daily pool size (hygiene layer) by year ===")
    print(cnt.round(2).to_string())
    cnt.to_csv(f"{OUT}/q2_pool_size_by_year.csv")

    # daily name intersection (Jaccard-style, orig vs each fix)
    inter = {}
    for name in ("fixA", "fixB"):
        a, b = masks["orig"], masks[name]
        both = (a & b).sum(axis=1)
        either = (a | b).sum(axis=1).replace(0, np.nan)
        inter[name] = (both / either * 100)
    itab = pd.DataFrame(inter).groupby(yr2).median()
    itab.loc["ALL"] = pd.DataFrame(inter).median()
    print("\n=== Q2  daily name intersection |orig AND fix| / |orig OR fix| (%, median) ===")
    print(itab.round(2).to_string())
    itab.to_csv(f"{OUT}/q2_name_intersection.csv")

    # who are the names the buggy filter dropped?
    added = (masks["fixB"] & ~masks["orig"])
    top = added.sum(axis=0).sort_values(ascending=False)
    top = top[top > 0]
    print(f"\n=== Q2  names re-admitted by fixB: {len(top)} symbols, "
          f"{int(added.sum().sum())} symbol-days ===")
    print(top.head(20).to_string())
    top.to_csv(f"{OUT}/q2_readmitted_names.csv")

    dropped = (masks["orig"] & ~masks["fixB"])
    print(f"\n=== Q2  symbol-days the fix REMOVES (orig-only): {int(dropped.sum().sum())} ===")

    print("\n=== K1 verdict ===")
    worst = itab.loc["ALL", "fixB"]
    print(f"  fixB all-period median intersection = {worst:.2f}%  "
          f"({'PASS (>=90)' if worst >= 90 else 'TRIGGERED (<90) -- STOP and audit the fix'})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--end", default=END, type=date_bound,
                    help="inclusive right-hand DATE bound (YYYY-MM-DD); day boundaries "
                         "only, a time part is rejected (default: %(default)s)")
    main(end=ap.parse_args().end)
