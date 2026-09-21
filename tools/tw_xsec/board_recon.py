"""Reconcile the rebuilt leaderboards against the exchange's own published ones.

design.md §2 decision 5 rebuilds every board from `tw_daily.bars` because the
snapshot tables are too short to serve as the universe. That makes the rebuild
an INSTRUMENT, and an instrument has to be calibrated against something it did
not produce. G0 §0 could only calibrate against 227 days of scraped Yahoo
boards and came away with turnoverK 0.913 but changePercent_up 0.498 -- left
open as "疑 Yahoo 含 ETF/權證/興櫃或不同流動性門檻".

`rank.snapshots_twse` (265 days, 2025-07-30..2026-08-31, from the exchange's
own files) settles that question with an authoritative source. This tool
measures, per board and per day:

  coverage  what share of the published top-100 even EXISTS in tw_daily.bars
            that day -- the ceiling on any overlap score
  overlap   |rebuilt top-100 ∩ published top-100| / 100, reported raw and
            again conditional on coverage, so a data-coverage gap is never
            mistaken for a ranking-logic error
  rank corr Spearman over the names both agree on
  values    for turnoverK, the rebuilt turnover against the published one --
            a direct check on the daily bars' own volume/price units

    uv run python tools/tw_xsec/board_recon.py
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.common import Panels, get_engine, load_daily_panels, norm_symbol  # noqa: E402

# published rank_type -> (rebuilt score frame, sort descending?)
BOARDS = {
    "turnoverK": (lambda p: p.turnover, True),
    "volume": (lambda p: p.volume, True),
    "changePercent_up": (lambda p: p.raw_return, True),
    "changePercent_down": (lambda p: p.raw_return, False),
    "price": (lambda p: p.raw_close, True),
}


def load_published(table: str, engine) -> pd.DataFrame:
    df = pd.read_sql(
        text(f"SELECT snapshot_date, rank_type, rank, symbol, turnover_k, volume, "
             f"change_percent FROM rank.{table}"), engine)
    df["date"] = pd.to_datetime(df.snapshot_date)
    df["sym"] = df.symbol.map(norm_symbol)
    return df


def recon(p: Panels, pub: pd.DataFrame, n_top: int) -> pd.DataFrame:
    out = []
    listed = {d: set(s.dropna().index) for d, s in p.raw_close.iterrows()}
    listed = {d: {k for k in v if not np.isnan(p.raw_close.at[d, k])} for d, v in listed.items()}
    for rtype, (score_fn, desc) in BOARDS.items():
        sub = pub[pub.rank_type == rtype]
        if sub.empty:
            continue
        score = score_fn(p)
        rows = []
        for d, g in sub.groupby("date"):
            if d not in score.index:
                continue
            s = score.loc[d].dropna()
            if len(s) < n_top:
                continue
            mine = list(s.sort_values(ascending=not desc).index[:n_top])
            theirs = list(g.sort_values("rank").sym[:n_top])
            have = [x for x in theirs if x in listed.get(d, set())]
            inter = set(mine) & set(theirs)
            # Spearman between the two rankings over the names both list
            if len(inter) >= 5:
                mr = pd.Series({x: i for i, x in enumerate(mine)})
                tr = pd.Series({x: i for i, x in enumerate(theirs)})
                rc = mr[sorted(inter)].corr(tr[sorted(inter)], method="spearman")
            else:
                rc = np.nan
            rows.append((len(have) / len(theirs), len(inter) / len(theirs),
                         len(inter) / max(len(have), 1), rc))
        if not rows:
            continue
        a = np.array(rows, dtype=float)
        out.append({"board": rtype, "days": len(a), "coverage": a[:, 0].mean(),
                    "overlap": a[:, 1].mean(), "overlap|cov": a[:, 2].mean(),
                    "rank_corr": np.nanmean(a[:, 3])})
    return pd.DataFrame(out)


def value_check(p: Panels, pub: pd.DataFrame) -> None:
    """Does the rebuilt turnover agree with the published one in LEVEL, not just
    in ranking? A units error would rank perfectly and still be wrong."""
    sub = pub[pub.rank_type == "turnoverK"][["date", "sym", "turnover_k", "volume"]]
    t = p.turnover.stack().rename("mine").reset_index()
    t.columns = ["date", "sym", "mine"]
    v = p.volume.stack().rename("myvol").reset_index()
    v.columns = ["date", "sym", "myvol"]
    j = sub.merge(t, on=["date", "sym"]).merge(v, on=["date", "sym"]).dropna()
    if j.empty:
        print("   (no overlapping rows)")
        return
    ratio_t = j.mine / (j.turnover_k * 1e3)
    ratio_v = j.myvol / j.volume
    print(f"   matched rows={len(j):,}  turnover(mine)/turnover(published TWD): "
          f"median={ratio_t.median():.4f} p5={ratio_t.quantile(.05):.4f} "
          f"p95={ratio_t.quantile(.95):.4f}")
    print(f"   volume(mine)/volume(published):            "
          f"median={ratio_v.median():.4f} p5={ratio_v.quantile(.05):.4f} "
          f"p95={ratio_v.quantile(.95):.4f}")
    print(f"   log-level correlation: {np.log(j.mine.clip(lower=1)).corr(np.log(j.turnover_k.clip(lower=1))):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default="snapshots_twse,snapshots")
    ap.add_argument("--n-top", type=int, default=100)
    ap.add_argument("--start", default="2024-01-01")
    a = ap.parse_args()

    eng = get_engine()
    p = load_daily_panels(a.start, engine=eng)
    print(f"daily panel: {p.meta['n_rows']:,} rows, {p.meta['n_symbols']} symbols")
    for table in [t.strip() for t in a.tables.split(",") if t.strip()]:
        pub = load_published(table, eng)
        days = pub.date.nunique()
        print(f"\n=== rank.{table}: {len(pub):,} rows, {days} days, "
              f"{pub.date.min().date()}..{pub.date.max().date()} ===")
        r = recon(p, pub, a.n_top)
        if r.empty:
            print("   (nothing comparable)")
            continue
        print(r.to_string(index=False, float_format=lambda x: f"{x:7.4f}"))
        if table == "snapshots_twse":
            print("\n-- value check on turnoverK (units, not ranking) --")
            value_check(p, pub)


if __name__ == "__main__":
    main()
