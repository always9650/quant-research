"""G0 -- calibrate `chips.daily` before any signal reading (design.md §3.1).

Institutional flow is a new instrument, and an instrument has to be calibrated
against something it did not produce. Four checks, all hard gates:

  1. reconcile  the five legs' net must sum to the source's own total_net
  2. coverage   share of the TRADABLE pool (aprime, ETF excluded) that has a
                chips row that day. Measured in this direction on purpose: the
                reverse ("what share of chips rows exist in tw_daily.bars") is
                0.79, but the missing side is 興櫃 / illiquid names that the
                pool never holds, so it grades the wrong thing.
  3. units      institutional buy (and sell) shares cannot exceed the day's
                total volume -- but graded against the EXCHANGE's own volume
                (rank.snapshots_twse), not tw_daily.bars. Measured 2026-09-09:
                of the violations that can be cross-checked, 0% survive the
                switch, and bars reports a median 47.6% of the exchange's
                volume on exactly those rows. So the bars-based violation rate
                is a bars defect and is reported, not gated. Tolerance 1.15
                (board_recon §4 puts the routine bars shortfall at p5 -9.3%);
                a >100x ratio is bars recording volume in lots.
  4. timing     foreign_net(t) must correlate with the SAME day's return far
                more than with t+1's -- T86 is same-session information
                published after close(t). The t+1 leg is then decomposed by
                the price you could actually pay, because "next-day IC" on
                close-to-close returns starts at a price that exists BEFORE
                the data is published. Measured 2026-09-10 on the aprime pool:
                close(t)->close(t+1) +0.038, of which the overnight gap
                close(t)->open(t+1) is +0.112 and every tradable leg is
                NEGATIVE (open->close -0.006, pmVWAP(t+1)->pmVWAP(t+2) -0.010).
                The whole next-day effect lives in a gap you cannot buy into.

    uv run python -m tools.tw_board_pool.g0_chips
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sqlalchemy import text

from tools.tw_board_pool.common import PROJECT_ROOT  # noqa: F401  (path setup)
from tools.tw_xsec.common import LEGACY_POOL, get_engine, norm_symbol

LEGS = ("foreign", "foreign_dealer", "trust", "dealer_prop", "dealer_hedge")
NET = [f"{leg}_net" for leg in LEGS]
BUY = [f"{leg}_buy" for leg in LEGS]
SELL = [f"{leg}_sell" for leg in LEGS]
# tw_daily volume runs ~1.8% below the exchange (board_recon §4), p5 -9.3%;
# 1/0.90 rounded out = 1.15. Anything past 100x is a lots-vs-shares defect on
# the bars side and is reported separately, never charged to chips.
VOL_TOL = 1.15
LOTS_RATIO = 100.0
COVERAGE_MIN = 0.95


def load_chips(engine=None) -> pd.DataFrame:
    engine = engine or get_engine()
    cols = ", ".join(["date", "symbol", "market", "total_net"] + BUY + SELL + NET)
    df = pd.read_sql(text(f"SELECT {cols} FROM chips.daily"), engine)
    df["date"] = pd.to_datetime(df.date)
    df["sym"] = df.symbol.map(norm_symbol)
    df["etf"] = df.sym.str.startswith("00")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=None, help="tw_strong_move panel pickle")
    ap.add_argument("--out", default="autoresearch/tw_stock_board_pool/reports/g0_chips.tsv")
    a = ap.parse_args()

    eng = get_engine()
    c = load_chips(eng)
    print(f"chips.daily: {len(c):,} rows, {c.date.nunique()} days, "
          f"{c.sym.nunique()} symbols, {c.date.min().date()}..{c.date.max().date()}")

    rows = []

    # 1. reconcile ---------------------------------------------------------
    diff = (c[NET].sum(axis=1) - c.total_net).abs()
    bad = int((diff > 1e-6).sum())
    print(f"\n1. reconcile: {bad}/{len(c)} rows off ({bad/len(c):.2e}), "
          f"worst {diff.max():.0f} shares")
    rows.append({"check": "reconcile", "value": bad / len(c),
                 "gate": "< 1e-4", "pass": bad / len(c) < 1e-4})

    # 2. coverage ----------------------------------------------------------
    from tools.tw_strong_move.common import load_panels
    p, ex = load_panels(cache=a.cache) if a.cache else load_panels()
    from tools.tw_xsec.common import pool_mask
    ok = pool_mask(p, ex, "aprime", fixes=LEGACY_POOL)
    etf_col = pd.Index(p.adj_close.columns).str.startswith("00")
    ok = ok & pd.DataFrame(np.tile(~etf_col, (len(ok), 1)),
                           index=ok.index, columns=ok.columns)
    ckey = set(zip(c.date, c.sym))
    days = sorted(set(c.date) & set(ok.index))
    tot = hit = 0
    per_yr = {}
    for d in days:
        syms = ok.columns[ok.loc[d].to_numpy()]
        h = sum((d, s) in ckey for s in syms)
        tot += len(syms); hit += h
        y = d.year
        a_, b_ = per_yr.get(y, (0, 0))
        per_yr[y] = (a_ + h, b_ + len(syms))
    cov = hit / max(tot, 1)
    worst = min((h / max(n, 1)) for h, n in per_yr.values())
    print(f"\n2. coverage of the aprime pool: {hit:,}/{tot:,} = {cov:.4f} "
          f"over {len(days)} days")
    print("   by year: " + "  ".join(f"{y}:{h/max(n,1):.4f}"
                                     for y, (h, n) in sorted(per_yr.items())))
    # diagnostic only: the other direction, and what its gap is made of
    bars = p.raw_close.stack().rename("close").reset_index()
    bars.columns = ["date", "sym", "close"]
    key = set(zip(bars.date, bars.sym))
    c["in_bars"] = [(d, s) in key for d, s in zip(c.date, c.sym)]
    g = c[~c.in_bars]
    print(f"   (diagnostic) chips -> bars {c.in_bars.mean():.4f}; gap {len(g):,} rows, "
          f"{g.sym.nunique()} symbols, ETF {g.etf.mean():.3f}, "
          f"OTC {(g.market == 'TWO').mean():.3f} -- 興櫃/低流動性，池不持有")
    rows.append({"check": "coverage_aprime_min_year", "value": worst,
                 "gate": f">= {COVERAGE_MIN}", "pass": worst >= COVERAGE_MIN})

    # 3. units -------------------------------------------------------------
    v = p.volume.stack().rename("volume").reset_index()
    v.columns = ["date", "sym", "volume"]
    m = c.merge(v, on=["date", "sym"], how="inner")
    mx = np.maximum(m[BUY].sum(axis=1), m[SELL].sum(axis=1))
    ratio = (mx / m.volume.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    print(f"\n3. units: max(inst buy, inst sell) / daily volume, {len(m):,} matched rows")
    print("   quantiles vs bars volume " + "  ".join(f"{q}:{ratio.quantile(q):.3f}"
                                                     for q in (.5, .9, .99, .999)))
    lots = m[ratio > LOTS_RATIO]
    if len(lots):
        print(f"   >{LOTS_RATIO:.0f}x: {len(lots)} rows on {lots.sym.nunique()} symbol(s) "
              f"{sorted(lots.sym.unique())[:6]} -- bars volume recorded in lots")

    # grade against the exchange's own volume where it exists
    pub = pd.read_sql(text("SELECT snapshot_date, symbol, volume FROM "
                           "rank.snapshots_twse"), eng)
    pub["date"] = pd.to_datetime(pub.snapshot_date)
    pub["sym"] = pub.symbol.map(norm_symbol)
    pub = pub.groupby(["date", "sym"], as_index=False).volume.max()
    pub.columns = ["date", "sym", "pub_vol"]
    mm = m.assign(bars_ratio=ratio).merge(pub, on=["date", "sym"], how="inner")
    mxx = np.maximum(mm[BUY].sum(axis=1), mm[SELL].sum(axis=1))
    pr = (mxx / mm.pub_vol.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    viol = float((pr > VOL_TOL).mean())
    print(f"   vs EXCHANGE volume ({len(mm):,} cross-checkable rows): "
          f"violation at >{VOL_TOL} = {viol:.2e}, median ratio {pr.median():.3f}")
    bad_bars = mm.bars_ratio.between(VOL_TOL, LOTS_RATIO, inclusive="right")
    if bad_bars.any():
        print(f"   (attributed) {int(bad_bars.sum())} of those violate on BARS volume; "
              f"bars/exchange volume on them = "
              f"{float((mm.loc[bad_bars, 'volume'] / mm.loc[bad_bars, 'pub_vol']).median()):.3f} "
              f"-- a tw_daily.bars shortfall far past board_recon §4's ~1.8%")
    rows.append({"check": "units_violation_vs_exchange", "value": viol,
                 "gate": "< 1e-3", "pass": viol < 1e-3})
    rows.append({"check": "units_violation_vs_bars", "value":
                 float((ratio.between(VOL_TOL, LOTS_RATIO, inclusive="right")).mean()),
                 "gate": "reported (bars defect)", "pass": True})

    # 4. timing ------------------------------------------------------------
    # normalise flow by the 20-day median volume so the cross-section is
    # comparable; rank-correlate against same-day and next-day raw returns.
    fn = c.pivot_table(index="date", columns="sym", values="foreign_net", aggfunc="sum")
    fn = fn.reindex(index=p.raw_close.index, columns=p.raw_close.columns)
    v20 = p.volume.rolling(20).median().replace(0, np.nan)
    x = (fn / v20).replace([np.inf, -np.inf], np.nan)
    r = p.raw_return
    ic0 = x.corrwith(r, axis=1, method="spearman").mean()
    ic1 = x.corrwith(r.shift(-1), axis=1, method="spearman").mean()
    print(f"\n4. timing: mean cross-sectional rank IC of foreign_net/v20 vs "
          f"return(t) {ic0:+.4f}, vs return(t+1) {ic1:+.4f}")
    ok_t = abs(ic0) > 3 * abs(ic1)
    print(f"   {'PASS' if ok_t else 'FAIL'} -- same-day |IC| must dominate; T86 is "
          f"published after close(t), so downstream use MUST shift one trading day")

    # ...and the t+1 leg is only meaningful priced at what you could pay.
    rc, ao, ac2, vw = p.raw_close, p.adj_open, p.adj_close, ex["vwpc"]
    legs = [
        ("close(t)->close(t+1)", rc.shift(-1) / rc - 1.0, False),
        ("close(t)->open(t+1) overnight", ao.shift(-1) / ac2 - 1.0, False),
        ("open(t+1)->close(t+1) intraday", ac2.shift(-1) / ao.shift(-1) - 1.0, True),
        ("pmVWAP(t+1)->pmVWAP(t+2)", vw.shift(-2) / vw.shift(-1) - 1.0, True),
    ]
    print("   t+1 leg priced at what you could actually pay (pool only):")
    for lab, rr, tradable in legs:
        v = float(x.where(ok).corrwith(rr.where(ok), axis=1,
                                       method="spearman").mean())
        print(f"     {lab:34s} {v:+.4f}   {'tradable' if tradable else 'NOT tradable'}")
        rows.append({"check": f"ic_t1_{lab}", "value": v,
                     "gate": "reported" + ("" if tradable else " (not tradable)"),
                     "pass": True})
    rows.append({"check": "timing_ic_same_day", "value": float(ic0),
                 "gate": "|IC(t)| > 3 x |IC(t+1)|", "pass": bool(ok_t)})

    out = pd.DataFrame(rows)
    out.to_csv(a.out, sep="\t", index=False)
    print(f"\nwrote {a.out}")
    print(out.to_string(index=False))
    print("\nG0 " + ("PASS" if out["pass"].all() else "FAIL -- do not proceed to G1"))


if __name__ == "__main__":
    main()
