"""G0 census -- reproduces every reading in reports/g0_census.md.

Sections:
  A  execution-convention comparison (U/V/W/X) on the fixed 1min universe
  B  within-window price dispersion = the slippage scale
  C  board-freshness test (close(t-1) board vs 13:00(t) board, same window)
  D  cross-sectional distribution shape (is the base "a few names"?)
  E  label diagnostics: common-factor share, class balance, decile spread,
     daily-bar proxy fidelity

    uv run python tools/tw_xsec/g0_census.py --exec Datas/tw_xsec_exec.pkl
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.common import (LEGACY_POOL, COST_TIERS, PRIMARY_COST_BPS, Panels,  # noqa: E402
                                  board_change_intraday, board_change_prev,
                                  board_turnover_prev, get_engine, ic_needed,
                                  expected_top_k_z, load_daily_panels,
                                  summarize_daily, top_n_members)

def align(p: Panels, ex: dict) -> tuple[Panels, dict]:
    cols = sorted(set(ex["vwpc"].columns) & set(p.raw_close.columns))
    idx = ex["vwpc"].index.intersection(p.raw_close.index)
    r = lambda x: x.reindex(index=idx, columns=cols)  # noqa: E731
    p2 = Panels(r(p.raw_close), r(p.raw_high), r(p.raw_low), r(p.volume),
                r(p.adj_close), r(p.adj_open), dict(p.meta, aligned=True))
    return p2, {k: r(v) for k, v in ex.items()}


def conventions(ex: dict) -> dict:
    """name -> (return frame, earliest legal buy slot)."""
    P30, P15, PPC = ex["vw30"], ex["vw15"], ex["vwpc"]
    return {
        "U  buy 0901-0930(t) sell 0901-0915(t+1)": (P15.shift(-1) / P30 - 1.0, "am"),
        "V  buy 1300-1325(t) sell 0901-0915(t+1)": (P15.shift(-1) / PPC - 1.0, "pm"),
        "W  buy 0901-0930(t) sell 1300-1325(t)  ": (PPC / P30 - 1.0, "am"),
        "X  buy 1300-1325(t) sell 1300-1325(t+1)": (PPC.shift(-1) / PPC - 1.0, "pm"),
    }


def section_a(p: Panels, ex: dict, n: int) -> None:
    print(f"\n=== A. execution conventions (N={n}, lookahead-free) ===")
    ok = p.hygiene_mask(fixes=LEGACY_POOL) & ex["vw30"].notna() & ex["vw15"].notna() & ex["vwpc"].notna()
    boards = {
        "turnover@close(t-1)": (board_turnover_prev(p), {"am", "pm"}),
        "chg@close(t-1)": (board_change_prev(p), {"am", "pm"}),
        "chg@13:00(t)": (board_change_intraday(p, ex["ppc_a"]), {"pm"}),
    }
    for bname, (sig, slots) in boards.items():
        print(f"\n-- board {bname} --")
        for cname, (R, slot) in conventions(ex).items():
            if slot not in slots:
                continue
            mem = top_n_members(sig, ok, n, slot)
            s = summarize_daily(R.where(mem))
            if s["days"] < 100:
                continue
            need = ic_needed(s["mean_bps"] / 1e4, s["sd_xs_bps"] / 1e4,
                             PRIMARY_COST_BPS, k=1, n_pool=n)
            print(f"   {cname}: n~{s['n_avg']:5.1f} base={s['mean_bps']:7.2f} "
                  f"t={s['t']:6.2f} pos_day={s['pos_day']:.3f} "
                  f"sd_xs={s['sd_xs_bps']:6.1f} IC_need={need:5.3f}")


def section_b(p: Panels, ex: dict, n: int) -> None:
    print("\n=== B. within-window price dispersion (slippage scale) ===")
    ok = p.hygiene_mask(fixes=LEGACY_POOL) & ex["vwpc"].notna()
    mem = top_n_members(board_turnover_prev(p), ok, n, "pm")
    for tag, key in (("09:01-09:30", "rs30"), ("09:01-09:15", "rs15"),
                     ("13:00-13:25", "rspc")):
        v = ex[key].where(mem).stack().dropna()
        print(f"   {tag}: median={v.median()*1e4:6.1f}bps p75={v.quantile(.75)*1e4:6.1f} "
              f"p95={v.quantile(.95)*1e4:7.1f}")


def section_c(p: Panels, ex: dict, n: int) -> None:
    print("\n=== C. board freshness (same V window) ===")
    ok = p.hygiene_mask(fixes=LEGACY_POOL) & ex["vwpc"].notna() & ex["vw15"].notna()
    R = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0
    for tag, sig in (("stale chg@close(t-1)", board_change_prev(p)),
                     ("fresh chg@13:00(t) ", board_change_intraday(p, ex["ppc_a"]))):
        s = summarize_daily(R.where(top_n_members(sig, ok, n, "pm")))
        print(f"   {tag}: base={s['mean_bps']:7.2f} t={s['t']:6.2f}")


def section_d(p: Panels, ex: dict, n: int) -> None:
    print("\n=== D. cross-sectional distribution shape ===")
    ok = p.hygiene_mask(fixes=LEGACY_POOL) & ex["vwpc"].notna() & ex["vw15"].notna()
    mem = top_n_members(board_turnover_prev(p), ok, n, "pm")
    R = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0
    x = R.where(mem)
    v = x.stack().dropna()
    trim = v[(v > v.quantile(.01)) & (v < v.quantile(.99))].mean()
    s = summarize_daily(x)
    print(f"   mean={v.mean()*1e4:7.2f} median={v.median()*1e4:7.2f} "
          f"trim1-99={trim*1e4:7.2f} skew={v.skew():5.2f} kurt={v.kurt():7.1f} "
          f"P(>0)={100*(v>0).mean():.1f}%")
    print(f"   sd_xs={s['sd_xs_bps']:.1f} oracle_best={s['oracle_best_bps']:.1f} "
          f"-> best/sd={s['oracle_best_bps']/s['sd_xs_bps']:.2f} sd "
          f"(Gaussian E[max|N={n}]={expected_top_k_z(1, n):.2f})")
    d = s["series"]
    worst = d.nsmallest(max(int(.05 * len(d)), 1)).sum()
    print(f"   daily-mean: pos_day={100*(d>0).mean():.1f}%  "
          f"worst5%_days_contrib={100*worst/abs(d.sum()) if d.sum() else float('nan'):.0f}%")


def section_e(p: Panels, ex: dict, n: int) -> None:
    print("\n=== E. label diagnostics (V convention, turnover board) ===")
    ok = p.hygiene_mask(fixes=LEGACY_POOL) & ex["vwpc"].notna() & ex["vw15"].notna()
    mem = top_n_members(board_turnover_prev(p), ok, n, "pm")
    Y = (ex["vw15"].shift(-1) / ex["vwpc"] - 1.0).where(mem)
    Yp = (p.adj_open.shift(-1) / p.adj_close - 1.0).where(mem)
    keep = Y.notna().sum(axis=1).ge(20)
    Y, Yp = Y[keep], Yp[keep]
    print(f"   sample: {len(Y)} days x ~{Y.notna().sum(axis=1).mean():.0f} names "
          f"= {int(Y.notna().sum().sum()):,} rows  "
          f"{Y.index.min().date()}..{Y.index.max().date()}")
    mu = Y.mean(axis=1)
    tot = Y.stack().var()
    print(f"   [common factor] day-mean var / total var = {mu.var()/tot:.3f}  "
          f"(day-mean sd {mu.std()*1e4:.1f}bps vs total sd {math.sqrt(tot)*1e4:.1f}bps)")
    Yd = Y.sub(mu, axis=0)
    for tag, Z in (("raw", Y), ("demeaned", Yd)):
        v = Z.stack().dropna()
        print(f"   [{tag:9s}] mean={v.mean()*1e4:7.2f} med={v.median()*1e4:7.2f} "
              f"sd={v.std()*1e4:6.1f} skew={v.skew():5.2f} kurt={v.kurt():7.1f} "
              f"P(>0)={100*(v>0).mean():.1f}%")
    R = Y.rank(axis=1, pct=True)
    hi, lo = Y.where(R >= 0.9).mean(axis=1), Y.where(R <= 0.1).mean(axis=1)
    sp = hi - lo
    print(f"   [oracle] top10%={hi.mean()*1e4:7.2f} bot10%={lo.mean()*1e4:8.2f} "
          f"spread={sp.mean()*1e4:7.2f} t={sp.mean()/(sp.std()/math.sqrt(len(sp))):6.1f} "
          f"top1={Y.max(axis=1).mean()*1e4:7.2f}")
    v = Y.stack().dropna()
    c = PRIMARY_COST_BPS / 1e4
    down, up = float((v < -c).mean()), float((v > c).mean())
    flat = 1.0 - down - up
    H = -sum(q * math.log(q) for q in (down, flat, up) if q > 0)
    print(f"   [3-class @±{PRIMARY_COST_BPS:.1f}bps] down={down:.3f} flat={flat:.3f} "
          f"up={up:.3f}  H(y)={H:.4f} nats (ln3={math.log(3):.4f})")
    both = Y.stack().to_frame("y").join(Yp.stack().rename("yp"), how="inner").dropna()
    rk = both.groupby(level=0).apply(lambda g: g.y.corr(g.yp, method="spearman"))
    print(f"   [proxy fidelity] n={len(both):,} pearson={both.y.corr(both.yp):.4f} "
          f"per-day rank corr median={rk.median():.3f} p10={rk.quantile(.1):.3f} "
          f"mean_bias={(both.y-both.yp).mean()*1e4:+.2f}bps")
    print("\n   [cost tiers] IC needed for a top-k basket to break even:")
    s = summarize_daily(Y)
    print(f"     {'tier':12s} {'bps':>5s} " + " ".join(f"k={k:<7d}" for k in (1, 3, 5)))
    for tag, c_bps in COST_TIERS.items():
        cells = " ".join(
            f"{ic_needed(s['mean_bps']/1e4, s['sd_xs_bps']/1e4, c_bps, k, n):<9.3f}"
            for k in (1, 3, 5))
        print(f"     {tag:12s} {c_bps:5.1f} {cells}")


def _v_label(p: Panels, ex: dict, n: int) -> pd.DataFrame:
    """The V-convention raw label on the turnover board -- shared by F and G."""
    ok = p.hygiene_mask(fixes=LEGACY_POOL) & ex["vwpc"].notna() & ex["vw15"].notna()
    mem = top_n_members(board_turnover_prev(p), ok, n, "pm")
    Y = (ex["vw15"].shift(-1) / ex["vwpc"] - 1.0).where(mem)
    return Y[Y.notna().sum(axis=1).ge(20)]


def section_f(p: Panels, ex: dict, n: int, draws: int = 200) -> None:
    """Concentration vs diversification: does a small k win once variance is in?

    IC_needed only ranks the mean. Here we measure the realised sd of a random
    equal-weight k-basket (validating the 1/k rule against industry clustering)
    and then read expected net and annualised Sharpe off the (IC, k) grid.
    """
    print("\n=== F. basket concentration (k) ===")
    Y = _v_label(p, ex, n)
    mu = Y.mean(axis=1)
    sd_common, sd_idio = mu.std(), Y.sub(mu, axis=0).stack().std()
    base, sd_xs = mu.mean(), Y.std(axis=1).mean()
    print(f"   sd_common={sd_common*1e4:.1f} sd_idio={sd_idio*1e4:.1f} "
          f"sd_total={Y.stack().std()*1e4:.1f} bps  base={base*1e4:.2f}bps")
    rng = np.random.default_rng(42)
    V = Y.to_numpy()
    print(f"   random equal-weight k-basket, {draws} draws:")
    for k in (1, 3, 5, 10, 100):
        # sd of ONE basket's day-series, averaged over draws -- averaging the
        # draws first would cancel idiosyncratic noise and leave only the common factor
        sims = np.vstack([
            np.array([rng.choice(row[~np.isnan(row)],
                                 size=min(k, int((~np.isnan(row)).sum())),
                                 replace=False).mean() for row in V])
            for _ in range(draws)])
        an = math.sqrt(sd_common ** 2 + sd_idio ** 2 / k)
        print(f"     k={k:3d}: realised sd={sims.std(axis=1).mean()*1e4:6.1f} "
              f"analytic 1/k={an*1e4:6.1f}  mean={sims.mean()*1e4:6.2f}")
    print(f"   expected net bps/day / annualised Sharpe @cost={PRIMARY_COST_BPS}bps:")
    print("      IC    " + "".join(f"k={k:<14d}" for k in (1, 3, 5, 10)))
    for ic in (0.03, 0.05, 0.064, 0.08, 0.12):
        cells = ""
        for k in (1, 3, 5, 10):
            net = base + ic * sd_xs * expected_top_k_z(k, n) - PRIMARY_COST_BPS / 1e4
            sdk = math.sqrt(sd_common ** 2 + sd_idio ** 2 / k)
            cells += f"{net*1e4:+6.1f}/{net/sdk*math.sqrt(245):+5.2f}   "
        print(f"    {ic:.3f}   {cells}")


def section_g(p: Panels, ex: dict, n: int) -> None:
    """Ceiling on what an abstention gate could buy (oracle day selection).

    Trades only the fraction f of days with the highest realised day-mean --
    perfect timing, no stock selection at all. This is the upper bound G2.5
    is measured against; the saga's oracle-to-realised gap is ~50x, so treat
    it as a yardstick, not a forecast.
    """
    print("\n=== G. abstention ceiling (oracle day selection, no stock picking) ===")
    d = _v_label(p, ex, n).mean(axis=1)
    print(f"   {'f':>5s} {'days':>6s} {'day_mean':>10s} {'net/traded':>11s} "
          f"{'ann_gross':>10s} {'ann_cost':>9s} {'ann_net':>9s}")
    for f in (1.0, 0.7, 0.5, 0.3, 0.2):
        sel = d[d >= d.quantile(1 - f)]
        share = len(sel) / len(d)
        ann_g = sel.mean() * share * 245 * 100
        ann_c = PRIMARY_COST_BPS / 1e4 * share * 245 * 100
        print(f"   {f:5.1f} {len(sel):6d} {sel.mean()*1e4:9.2f}b "
              f"{sel.mean()*1e4-PRIMARY_COST_BPS:+10.2f}b {ann_g:+9.1f}% "
              f"{-ann_c:8.1f}% {ann_g-ann_c:+8.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--n-top", type=int, default=100)
    ap.add_argument("--sections", default="ABCDEFG")
    ap.add_argument("--draws", type=int, default=200,
                    help="bootstrap draws for section F")
    a = ap.parse_args()

    from tools.tw_xsec.build_exec import to_panels
    eng = get_engine()
    p = load_daily_panels(a.start, engine=eng)
    print(f"daily: {p.meta['n_rows']:,} rows, {p.meta['n_symbols']} symbols, "
          f"{p.meta['corp_action_events']} corp-action events")
    ex = to_panels(pd.read_pickle(a.exec_pkl))
    p, ex = align(p, ex)
    print(f"fixed sample: {len(p.raw_close)} days x {p.raw_close.shape[1]} symbols")

    for tag, fn in (("A", section_a), ("B", section_b), ("C", section_c),
                    ("D", section_d), ("E", section_e), ("G", section_g)):
        if tag in a.sections:
            fn(p, ex, a.n_top)
    if "F" in a.sections:
        section_f(p, ex, a.n_top, a.draws)


if __name__ == "__main__":
    main()
