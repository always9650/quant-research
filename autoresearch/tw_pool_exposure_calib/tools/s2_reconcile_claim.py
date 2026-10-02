"""HH-101 reconciliation: why is the pool displacement ~0 when the bug over-excludes 4-6%?

s1_pool_intersection.py found a 100% daily name intersection between the buggy and fixed pools.
That looks like it contradicts instrument_fixes.yaml `2b3e341` ("aprime 池 2019-22 多剔 4-6%
名字"). Both can be true if the `>= 5 TWD` price term is nearly REDUNDANT given the
20-day median turnover floor: a name liquid enough to trade 20M TWD/day is essentially
never priced near 5 TWD, so the price test almost never decides pool membership.

This script separates the two readings:

  (A) price term IN ISOLATION  -- how many names does `>= 5` alone reject on each track?
      This is where a 4-6% figure can legitimately come from.
  (B) price term IN THE CONJUNCTION -- how many pool decisions does it actually flip once
      volume + liquidity + return-availability are also required? This is the number that
      moves a published reading.

Also quantifies how much the tw_daily <-> tw_min symbol alignment drops, so the ~0 result
cannot be an artefact of comparing on a shrunken column set.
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
START = "2018-08-01"    # long runway so rolling(20) is warm well before 2019-01-02
# Right-hand bound, inclusive. Without it the run reads the live DB "to now", so the
# current (unfinished) year's means drift between runs and code_hash pins nothing.
END = "2026-10-02"


def raw_close_panel(engine, start: str = START, end: str = END) -> pd.DataFrame:
    """Daily RAW last print per (symbol, date) from tw_min.klines.

    `end` is an inclusive right-hand DATE bound, same shape and same reason as
    s1/s3/s7: `exclusive_bound` refuses a time part, because `+1 day` and the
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
    p = load_daily_panels(start=START, engine=eng, end=end)
    raw = raw_close_panel(eng, end=end)

    # ---------- alignment audit -------------------------------------------------
    d_syms, m_syms = set(p.raw_close.columns), set(raw.columns)
    only_daily, only_min = sorted(d_syms - m_syms), sorted(m_syms - d_syms)
    print("=== alignment audit ===")
    print(f"  tw_daily symbols          : {len(d_syms)}")
    print(f"  tw_min symbols            : {len(m_syms)}")
    print(f"  common                    : {len(d_syms & m_syms)}")
    print(f"  daily-only (unfixable)    : {len(only_daily)}  e.g. {only_daily[:10]}")
    print(f"  min-only                  : {len(only_min)}  e.g. {only_min[:10]}")

    # how much pool mass do the daily-only names actually carry?
    vol_all, dbc_all = p.volume, p.raw_close
    liq_all = (vol_all * dbc_all).rolling(LIQ_WINDOW).median()
    pool_all = (vol_all.gt(0) & dbc_all.ge(MIN_PRICE) & liq_all.ge(MIN_LIQ_TWD)
                & (dbc_all / dbc_all.shift(1) - 1.0).notna())
    pool_all = pool_all.loc[(pool_all.index >= "2019-01-02") & (pool_all.index <= end)]
    share_unfixable = (pool_all.reindex(columns=only_daily, fill_value=False).sum().sum()
                       / max(pool_all.sum().sum(), 1) * 100)
    print(f"  share of orig-pool symbol-days on daily-only names: {share_unfixable:.3f}%")

    idx = p.raw_close.index.intersection(raw.index)
    idx = idx[idx <= pd.Timestamp(end)]   # every panel below is reindexed on idx
    cols = p.raw_close.columns.intersection(raw.columns)
    dbc = p.raw_close.reindex(index=idx, columns=cols)
    rawc = raw.reindex(index=idx, columns=cols)
    vol = p.volume.reindex(index=idx, columns=cols)

    have = dbc.notna() & rawc.notna()
    keep = idx >= pd.Timestamp("2019-01-02")
    yr = pd.Series(idx[keep].year, index=idx[keep])

    # ---------- (A) price term in isolation ------------------------------------
    pa_orig = dbc.ge(MIN_PRICE) & have        # adjusted track
    pa_fix = rawc.ge(MIN_PRICE) & have        # raw track
    rowsA = []
    for name, m in (("orig", pa_orig), ("fix", pa_fix)):
        rowsA.append(m.loc[keep].sum(axis=1).groupby(yr).mean().rename(name))
    A = pd.concat(rowsA, axis=1)
    A["n_listed"] = have.loc[keep].sum(axis=1).groupby(yr).mean()
    A["rejected_orig"] = A.n_listed - A.orig
    A["rejected_fix"] = A.n_listed - A.fix
    A["extra_rejected_by_bug"] = A.fix - A.orig
    A["extra_rejected_pct_of_listed"] = A.extra_rejected_by_bug / A.n_listed * 100
    print("\n=== (A) `>= 5 TWD` IN ISOLATION, mean names/day ===")
    print(A.round(2).to_string())
    A.to_csv(f"{OUT}/recon_A_price_only.csv")

    # ---------- (B) price term inside the real conjunction ---------------------
    turnover = vol * dbc
    liq = turnover.rolling(LIQ_WINDOW).median()
    rr = dbc / dbc.shift(1) - 1.0
    base = vol.gt(0) & liq.ge(MIN_LIQ_TWD) & rr.notna() & have

    m_orig = (base & dbc.ge(MIN_PRICE)).loc[keep]
    m_fix = (base & rawc.shift(1).ge(MIN_PRICE)).loc[keep]
    B = pd.DataFrame({
        "orig": m_orig.sum(axis=1).groupby(yr).mean(),
        "fix": m_fix.sum(axis=1).groupby(yr).mean(),
    })
    B["delta"] = B.fix - B.orig
    B["delta_pct"] = B.delta / B.orig * 100
    B["flips_readmit"] = (m_fix & ~m_orig).sum(axis=1).groupby(yr).sum()
    B["flips_remove"] = (m_orig & ~m_fix).sum(axis=1).groupby(yr).sum()
    B["cells"] = m_orig.sum(axis=1).groupby(yr).sum()
    B["flip_rate_pct"] = (B.flips_readmit + B.flips_remove) / B.cells * 100
    print("\n=== (B) `>= 5 TWD` INSIDE the hygiene conjunction, mean names/day ===")
    print(B.round(3).to_string())
    B.to_csv(f"{OUT}/recon_B_conjunction.csv")

    # ---------- why: where does the price floor sit relative to the liq floor? --
    px_at_liq = dbc.where(base)
    q = px_at_liq.loc[keep].stack().groupby(
        px_at_liq.loc[keep].stack().index.get_level_values(0).year)
    Q = pd.DataFrame({"p01": q.quantile(0.01), "p05": q.quantile(0.05),
                      "p10": q.quantile(0.10), "median": q.median(),
                      "min": q.min()})
    Q["pct_below_10twd"] = (px_at_liq.loc[keep].lt(10).sum(axis=1)
                            / base.loc[keep].sum(axis=1).replace(0, np.nan)
                            ).groupby(yr).median() * 100
    print("\n=== why: adjusted close distribution AMONG names that pass volume+liquidity ===")
    print("    (if p01 >> 5, the price floor is redundant and the bug cannot bite)")
    print(Q.round(2).to_string())
    Q.to_csv(f"{OUT}/recon_why_price_dist.csv")

    print("\n=== headline ===")
    tot_flips = int((m_fix & ~m_orig).sum().sum() + (m_orig & ~m_fix).sum().sum())
    tot_cells = int(m_orig.sum().sum())
    print(f"  price term in isolation : bug extra-rejects up to "
          f"{A.extra_rejected_pct_of_listed.max():.2f}% of listed names "
          f"(max year {A.extra_rejected_pct_of_listed.idxmax()})")
    print(f"  price term in pool      : {tot_flips} flipped symbol-days out of "
          f"{tot_cells} pool symbol-days = {tot_flips/max(tot_cells,1)*100:.4f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--end", default=END, type=date_bound,
                    help="inclusive right-hand DATE bound (YYYY-MM-DD); day boundaries "
                         "only, a time part is rejected (default: %(default)s)")
    main(end=ap.parse_args().end)
