"""G1 baselines -- the three lines any model must clear before it earns a slot.

design.md §5: ML has no standing unless it beats ALL THREE of

  (a) a random k-pick from the same pool, bootstrapped -- the true null is a
      DISTRIBUTION, not zero. The pool's own overnight premium (+34.2bps gross)
      is free; a model earns credit only for what it adds on top of chance.
  (b) 0050 buy-and-hold, split into alpha and beta (L-CAA08: a frozen GO means
      beating the BENCHMARK, not beating zero).
  (c) a zero-parameter rule carrier -- the leaderboard rank itself. L-UNI-02 /
      L-CAE03 have three times now found rules beating ML on this saga's data.

Mandatory companions (design.md §5, applied to all three lines):
  * shift / circular-roll null pooled over >=20 offsets (L-UNI-06)
  * four checks: per-year / median-per-symbol / %pos / drop-extreme-year
  * dev(<2022) / test(>=2022) split
  * positive control -- a synthetic signal of KNOWN IC, which doubles as the
    empirical calibration of the IC_need=0.064 arithmetic (L-KEMB-02)
  * executability audit -- section H prices what a rule cannot actually buy;
    a rule that picks yesterday's biggest gainers is quoted at the ceiling on
    days it could never have been filled

Red lines honoured (design.md §7): the board is ranked only after
`assert_no_lookahead` (never bypassed); boards read RAW quotes while labels
read back-adjusted ones; costs enter at evaluation, never in the label (L-CA02).

    uv run python tools/tw_xsec/build_exec.py --out Datas/tw_xsec_exec.pkl
    uv run python tools/tw_xsec/g1_baselines.py --exec Datas/tw_xsec_exec.pkl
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
                                  assert_no_lookahead, board_change_prev,
                                  board_turnover_prev, get_engine, ic_needed,
                                  load_daily_panels, locked_at_1300, pool_mask)
from tools.tw_xsec.g0_census import align  # noqa: E402

ANN = 245                # trading days per year
MIN_NAMES = 20           # a day counts only if the pool has this many tradables
DEV_END = "2022-01-01"   # dev(<2022) / test(>=2022), per design.md §5
RULES = [("rank#1", 1), ("rank1-10", 10), ("whole pool", None)]   # None = no selection
# (board, convention) arms carried through every companion check. turnover x V
# is the axis (design.md §2 decisions 1 and 3); the other two are control arms.
ARMS = [("turnover", "V"), ("turnover", "U"), ("chg", "V")]
POOL_DEF = "legacy"      # overridden by --pool-def; read by universe() callers


# ── execution conventions and boards ─────────────────────────────────────
def labels(ex: dict) -> dict:
    """convention -> (gross return frame, earliest legal buy slot)."""
    return {
        "V": (ex["vw15"].shift(-1) / ex["vwpc"] - 1.0, "pm"),
        "U": (ex["vw15"].shift(-1) / ex["vw30"] - 1.0, "am"),
    }


def boards(p: Panels) -> dict:
    return {"turnover": board_turnover_prev(p), "chg": board_change_prev(p)}


def universe(p: Panels, ex: dict, board: pd.DataFrame, conv: str,
             n_top: int, pool_def: str = "legacy") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(labels, board ranks) over the whole TRADABLE universe -- not the pool.

    Keeping the frames at universe width is what lets the roll-null in section D
    move day t-o's board onto day t without silently intersecting it with day
    t's pool: the null must be free to pick names today's board did not.
    """
    Y, slot = labels(ex)[conv]
    ok = pool_mask(p, ex, pool_def, fixes=LEGACY_POOL) & Y.notna()
    assert_no_lookahead(board, slot)              # red line #1, never bypassed
    rk = board.where(ok).rank(axis=1, ascending=False, method="first")
    keep = rk.le(n_top).sum(axis=1).ge(MIN_NAMES)
    return Y.where(ok)[keep], rk[keep]


def sel(rk: pd.DataFrame, k, n_top: int, roll: int = 0) -> pd.DataFrame:
    """Boolean pick-mask: the k best names of `rk` (k=None -> the whole pool).

    `roll` circularly shifts the ranks against the labels -- the null. Ranks are
    re-densified after the shift and confined to names tradable on the target
    day, so every day still yields a full-sized basket.
    """
    r = rk
    if roll:
        r = pd.DataFrame(np.roll(r.to_numpy(), roll, axis=0),
                         index=r.index, columns=r.columns).where(rk.notna())
    return r.rank(axis=1, method="first").le(n_top if k is None else k)


def basket(Y: pd.DataFrame, pick: pd.DataFrame) -> pd.Series:
    """Equal-weight gross daily return of the picked names."""
    return Y.where(pick).mean(axis=1).dropna()


def rule_series(Y: pd.DataFrame, rk: pd.DataFrame, k, n_top: int,
                roll: int = 0) -> pd.Series:
    return basket(Y, sel(rk, k, n_top, roll))


# ── scoring ──────────────────────────────────────────────────────────────
def stats(g: pd.Series, cost_bps: float) -> dict:
    net = g - cost_bps / 1e4
    sd = net.std()
    se = sd / math.sqrt(max(len(net), 1))
    return {"days": len(net), "gross_bps": g.mean() * 1e4,
            "net_bps": net.mean() * 1e4, "med_bps": net.median() * 1e4,
            "t": net.mean() / se if se else np.nan,
            "pos": float((net > 0).mean()),
            "sharpe": net.mean() / sd * math.sqrt(ANN) if sd else np.nan,
            "ann_pct": net.mean() * ANN * 100}


def line(tag: str, g: pd.Series) -> str:
    s = {k: stats(g, c) for k, c in COST_TIERS.items()}
    m = s["no_discount"]
    return (f"   {tag:12s} d={m['days']:4d} gross={m['gross_bps']:+7.2f} | net "
            f"{m['net_bps']:+7.2f}/{s['disc_60pct']['net_bps']:+7.2f}/"
            f"{s['disc_28pct']['net_bps']:+7.2f} | t={m['t']:+6.2f} "
            f"med={m['med_bps']:+7.2f} pos={m['pos']:.3f} "
            f"SR={m['sharpe']:+5.2f} ann={m['ann_pct']:+7.1f}%")


# ── (c) zero-parameter rule carriers ─────────────────────────────────────
def section_a(p: Panels, ex: dict, n_top: int) -> None:
    print("\n=== A. (c) zero-parameter rule carriers -- the board rank itself ===")
    print("   net columns = 58.5 / 47.1 / 38.0 bps round-trip; t/SR/ann use 58.5")
    for bname, board in boards(p).items():
        for conv in ("V", "U"):
            if bname == "chg" and conv == "U":
                continue                     # V is the axis; one control arm suffices
            Y, rk = universe(p, ex, board, conv, n_top, pool_def=POOL_DEF)
            print(f"\n-- board={bname}@close(t-1)  convention={conv} --")
            for tag, k in RULES:
                print(line(tag, rule_series(Y, rk, k, n_top)))
            # the rule's implied cross-sectional IC, straight against IC_need
            Yp = Y.where(sel(rk, None, n_top))
            ic = Yp.corrwith(-rk, axis=1, method="spearman").dropna()
            sd_xs, base = Yp.std(axis=1).mean(), Yp.mean(axis=1).mean()
            print(f"   implied rank-IC (board vs label, in-pool) = {ic.mean():+.4f} "
                  f"(t={ic.mean()/(ic.std()/math.sqrt(len(ic))):+.2f})  "
                  f"IC_need@58.5,k=1 = "
                  f"{ic_needed(base, sd_xs, PRIMARY_COST_BPS, 1, n_top):.3f}")
            one = sel(rk, 1, n_top)
            print(f"   rank#1 repeats the previous day's pick on "
                  f"{100*(one & one.shift(1)).sum(axis=1).mean():5.1f}% of days "
                  f"(the abstention headroom G2.5 will price)")


# ── (a) random-pick bootstrap: the true null is a distribution ───────────
def section_b(p: Panels, ex: dict, n_top: int, draws: int, seed: int) -> None:
    print(f"\n=== B. (a) random k-pick bootstrap null, {draws} draws ===")
    ks = (1, 3, 5)
    for bname, conv in ARMS:
        Y, rk = universe(p, ex, boards(p)[bname], conv, n_top, pool_def=POOL_DEF)
        V = Y.where(sel(rk, None, n_top)).to_numpy()       # draw from the pool
        bad = np.isnan(V)
        rng = np.random.default_rng(seed)
        acc = {k: {"m": [], "s": []} for k in ks}
        for _ in range(draws):
            u = rng.random(V.shape)
            u[bad] = np.inf
            idx = np.argpartition(u, max(ks) - 1, axis=1)[:, :max(ks)]
            idx = np.take_along_axis(idx, np.argsort(
                np.take_along_axis(u, idx, axis=1), axis=1), axis=1)
            picks = np.take_along_axis(V, idx, axis=1)
            for k in ks:
                d = np.nanmean(picks[:, :k], axis=1)
                d = d[~np.isnan(d)] - PRIMARY_COST_BPS / 1e4
                acc[k]["m"].append(d.mean() * 1e4)
                acc[k]["s"].append(d.mean() / d.std() * math.sqrt(ANN))
        print(f"\n-- board={bname} convention={conv} (net bps/day @58.5) --")
        print(f"   {'k':>3s} {'mean':>8s} {'median':>8s} {'p5':>8s} {'p95':>8s} "
              f"| {'SR mean':>8s} {'SR p5':>7s} {'SR p95':>7s}")
        for k in ks:
            m, s = np.array(acc[k]["m"]), np.array(acc[k]["s"])
            print(f"   {k:3d} {m.mean():+8.2f} {np.median(m):+8.2f} "
                  f"{np.percentile(m,5):+8.2f} {np.percentile(m,95):+8.2f} | "
                  f"{s.mean():+8.2f} {np.percentile(s,5):+7.2f} "
                  f"{np.percentile(s,95):+7.2f}")
        print("   rule carriers against the matched random null:")
        if True:
            for tag, k, kn in (("rank#1", 1, 1), ("rank1-10", 10, 5)):
                obs = stats(rule_series(Y, rk, k, n_top), PRIMARY_COST_BPS)["net_bps"]
                m = np.array(acc[kn]["m"])
                print(f"     {tag:9s} net={obs:+7.2f} vs random k={kn}: "
                      f"pctile={100*(m < obs).mean():5.1f}%  "
                      f"z={(obs - m.mean())/m.std():+5.2f}")


# ── (b) 0050 buy-and-hold: alpha vs beta ────────────────────────────────
def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float, float, float]:
    """y = a + b*x -> (a, t_a, b, t_b, R^2)."""
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    s2 = r @ r / (len(y) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return coef[0], coef[0] / se[0], coef[1], coef[1] / se[1], \
        1.0 - r @ r / ((y - y.mean()) @ (y - y.mean()))


def section_c(p: Panels, ex: dict, n_top: int) -> None:
    print("\n=== C. (b) 0050 buy-and-hold benchmark, alpha/beta split (L-CAA08) ===")
    Y, rk = universe(p, ex, boards(p)["turnover"], "V", n_top, pool_def=POOL_DEF)
    bench = {}
    if "0050" in p.adj_close.columns:
        bench["0050 B&H close-close (24h exposure)"] = (
            p.adj_close["0050"] / p.adj_close["0050"].shift(1) - 1.0)
    if "0050" in ex["vw15"].columns:
        bench["0050 same window (V overnight only)"] = (
            ex["vw15"]["0050"].shift(-1) / ex["vwpc"]["0050"] - 1.0)
    if not bench:
        print("   0050 absent from both panels -- benchmark unavailable")
        return
    print("   benchmark itself (gross; B&H pays the round trip twice in 8 years):")
    for tag, b in bench.items():
        s = stats(b.reindex(Y.index).dropna(), 0.0)
        print(f"     {tag:42s} d={s['days']:4d} mean={s['gross_bps']:+7.2f}bps "
              f"SR={s['sharpe']:+5.2f} ann={s['ann_pct']:+7.1f}% pos={s['pos']:.3f}")
    print("\n   strategy (net @58.5bps) regressed on each benchmark:")
    print(f"   {'rule':12s} {'benchmark':42s} {'alpha_bps':>10s} {'t_a':>6s} "
          f"{'ann_a%':>8s} {'beta':>7s} {'t_b':>7s} {'R2':>6s}")
    for tag, k in RULES:
        r = rule_series(Y, rk, k, n_top) - PRIMARY_COST_BPS / 1e4
        for bt, b in bench.items():
            j = pd.concat([r.rename("y"), b.rename("x")], axis=1).dropna()
            a, ta, be, tb, r2 = ols(j.y.to_numpy(), j.x.to_numpy())
            print(f"   {tag:12s} {bt:42s} {a*1e4:+10.2f} {ta:+6.2f} "
                  f"{a*ANN*100:+8.1f} {be:+7.3f} {tb:+7.2f} {r2:6.3f}")


# ── shift / circular-roll null, pooled over >=20 offsets ────────────────
def section_d(p: Panels, ex: dict, n_top: int, offsets: list[int]) -> None:
    print(f"\n=== D. circular-roll null, pooled over {len(offsets)} offsets "
          f"(L-UNI-06) ===")
    print(f"   offsets (trading days): {offsets}")
    for bname, conv in ARMS:
        Y, rk = universe(p, ex, boards(p)[bname], conv, n_top, pool_def=POOL_DEF)
        print(f"\n-- board={bname} convention={conv} (net bps/day @58.5) --")
        print(f"   {'rule':12s} {'observed':>9s} | {'null mean':>9s} {'null sd':>8s} "
              f"{'p5':>8s} {'p95':>8s} {'z':>6s} {'>p95?':>7s}")
        for tag, k in RULES:
            obs = stats(rule_series(Y, rk, k, n_top), PRIMARY_COST_BPS)["net_bps"]
            nulls = np.array([stats(rule_series(Y, rk, k, n_top, roll=o),
                                    PRIMARY_COST_BPS)["net_bps"] for o in offsets])
            z = (obs - nulls.mean()) / nulls.std() if nulls.std() else np.nan
            print(f"   {tag:12s} {obs:+9.2f} | {nulls.mean():+9.2f} "
                  f"{nulls.std():8.2f} {np.percentile(nulls,5):+8.2f} "
                  f"{np.percentile(nulls,95):+8.2f} {z:+6.2f} "
                  f"{'YES' if obs > np.percentile(nulls,95) else 'no':>7s}")


# ── four checks + dev/test ──────────────────────────────────────────────
def section_e(p: Panels, ex: dict, n_top: int) -> None:
    print("\n=== E. four checks: per-year / median-per-symbol / %pos / "
          "drop-extreme-year ===")
    for bname, conv in ARMS:
        section_e_arm(p, ex, n_top, bname, conv)


def section_e_arm(p: Panels, ex: dict, n_top: int, bname: str, conv: str) -> None:
    Y, rk = universe(p, ex, boards(p)[bname], conv, n_top, pool_def=POOL_DEF)
    yrs = sorted(Y.index.year.unique())
    print(f"\n-- board={bname} convention={conv} --")
    print("\n-- per-year net bps/day @58.5 (2026 = 156 days, flagged apart) --")
    print(f"   {'rule':12s} " + " ".join(f"{y:>8d}" for y in yrs))
    for tag, k in RULES:
        g = rule_series(Y, rk, k, n_top)
        print(f"   {tag:12s} " + " ".join(
            f"{stats(g[g.index.year == y], PRIMARY_COST_BPS)['net_bps']:+8.1f}"
            for y in yrs))
    print("\n-- %pos and drop-extreme-year sensitivity (net bps/day @58.5) --")
    for tag, k in RULES:
        g = rule_series(Y, rk, k, n_top)
        s = stats(g, PRIMARY_COST_BPS)
        no26 = stats(g[g.index.year != 2026], PRIMARY_COST_BPS)["net_bps"]
        ym = {y: g[g.index.year == y].mean() for y in yrs}
        best = max(ym, key=ym.get)
        nob = stats(g[g.index.year != best], PRIMARY_COST_BPS)["net_bps"]
        print(f"   {tag:12s} all={s['net_bps']:+7.2f} %pos={100*s['pos']:5.1f} | "
              f"drop2026={no26:+7.2f}  drop-best({best})={nob:+7.2f}")
    print("\n-- median-per-symbol (net @58.5, symbols with >=30 picks) --")
    for tag, k in RULES:
        x = Y.where(sel(rk, k, n_top)).stack().dropna() - PRIMARY_COST_BPS / 1e4
        by = x.groupby(level=1)
        cnt, med = by.count(), by.median()
        med = med[cnt >= 30]
        print(f"   {tag:12s} n_sym={len(med):3d} median-of-medians="
              f"{med.median()*1e4:+7.2f}bps  %sym>0={100*(med>0).mean():5.1f}%  "
              f"picks={int(cnt.sum()):,}")


def section_f(p: Panels, ex: dict, n_top: int) -> None:
    print("\n=== F. dev(<2022) / test(>=2022) ===")
    for bname, conv in ARMS:
        Y, rk = universe(p, ex, boards(p)[bname], conv, n_top, pool_def=POOL_DEF)
        print(f"\n-- board={bname} convention={conv} (net @58.5bps) --")
        for tag, k in RULES:
            g = rule_series(Y, rk, k, n_top)
            a = stats(g[g.index < DEV_END], PRIMARY_COST_BPS)
            b = stats(g[g.index >= DEV_END], PRIMARY_COST_BPS)
            ratio = b["net_bps"] / a["net_bps"] if a["net_bps"] else np.nan
            print(f"   {tag:12s} dev d={a['days']:4d} net={a['net_bps']:+7.2f} "
                  f"SR={a['sharpe']:+5.2f} | test d={b['days']:4d} "
                  f"net={b['net_bps']:+7.2f} SR={b['sharpe']:+5.2f} "
                  f"| test/dev={ratio:+6.2f}")


# ── positive control: does the probe recover a KNOWN IC? ────────────────
def section_g(p: Panels, ex: dict, n_top: int, seed: int) -> None:
    """Synthetic signal of known rank-IC: proves the harness has power AND
    calibrates G0's IC_need=0.064 arithmetic against realised net bps.

    The signal is built FROM the label, so it is an oracle by construction --
    a probe calibration, never a tradable arm.
    """
    print("\n=== G. positive control (synthetic known-IC signal; oracle, not "
          "tradable) ===")
    Y, rk = universe(p, ex, boards(p)["turnover"], "V", n_top, pool_def=POOL_DEF)
    Yp = Y.where(sel(rk, None, n_top))
    rng = np.random.default_rng(seed)
    z = Yp.rank(axis=1, pct=True).sub(0.5).mul(math.sqrt(12.0))   # ~unit variance
    base, sd_xs = Yp.mean(axis=1).mean(), Yp.std(axis=1).mean()
    print(f"   IC_need@58.5 k=1/3/5 = " + " / ".join(
        f"{ic_needed(base, sd_xs, PRIMARY_COST_BPS, k, n_top):.3f}" for k in (1, 3, 5)))
    print(f"   {'target rho':>10s} {'realised IC':>12s} " +
          " ".join(f"{'k=' + str(k) + ' net':>11s}" for k in (1, 3, 5)))
    for rho in (0.0, 0.03, 0.064, 0.10, 0.20):
        e = pd.DataFrame(rng.standard_normal(Yp.shape), index=Yp.index,
                         columns=Yp.columns).where(Yp.notna())
        sig = z.mul(rho) + e.mul(math.sqrt(max(1.0 - rho ** 2, 0.0)))
        srk = (-sig).rank(axis=1, method="first")
        ic = Yp.corrwith(sig, axis=1, method="spearman").dropna().mean()
        print(f"   {rho:10.3f} {ic:+12.4f} " + " ".join(
            f"{stats(basket(Yp, srk.le(k)), PRIMARY_COST_BPS)['net_bps']:+11.2f}"
            for k in (1, 3, 5)))


# ── executability / leakage audit (design.md §7 red lines 2 and 4) ───────
def flags(p: Panels, ex: dict) -> dict:
    """Per (symbol, date) executability flags, all on the RAW price track.

    A name that spent the 13:00-13:25 window sitting at the day's ceiling is
    quoted at the limit price but is not actually fillable -- you join the
    queue, you do not get the stock. Its printed vwap therefore flatters any
    rule that selects yesterday's biggest gainers, and G0 §2 only established
    buyability for the FIRST 30 minutes, never for the pm window. This is the
    audit red line #4 demands before any such reading is believed.
    """
    facd = p.adj_close / p.raw_close
    return {
        # buy side: locked at the ceiling while our buy window was open
        "unbuyable": (p.raw_return.ge(0.095)
                      & ex["ppc"].ge(p.raw_high * 0.999)).fillna(False),
        # sell side: locked at the floor while our sell window was open
        "unsellable": (p.raw_return.shift(-1).le(-0.095)
                       & ex["p15"].shift(-1).le(p.raw_low.shift(-1) * 1.001)
                       ).fillna(False),
        "vol_share_pm": ex["vpc"] / ex["v_day"].replace(0, np.nan),
        # §5.8.2 decision-time flag: at the ceiling on the 13:00 snapshot
        "locked_1300": locked_at_1300(p, ex, same_track=False),
        # the board entry itself was a corporate action on the RAW track
        "corp_action": (facd.shift(1) / facd.shift(2) - 1).abs().gt(1e-9).fillna(False),
    }


def section_h(p: Panels, ex: dict, n_top: int) -> None:
    print("\n=== H. executability / leakage audit (red lines #2 and #4) ===")
    fl = flags(p, ex)
    for bname, conv in ARMS:
        Y, rk = universe(p, ex, boards(p)[bname], conv, n_top, pool_def=POOL_DEF)
        rk_pool = rk.where(sel(rk, None, n_top))
        rk_ok = rk_pool.where(~fl["unbuyable"])          # fall through to next name
        print(f"\n-- board={bname} convention={conv} --")
        print(f"   {'rule':12s} {'unbuyable':>10s} {'unsellable':>11s} "
              f"{'corpact':>8s} {'pm_vol_share':>13s} {'thin<1%':>8s}")
        for tag, k in RULES:
            pick = sel(rk, k, n_top)
            n = pick.sum().sum()
            vs = fl["vol_share_pm"].where(pick).stack().dropna()
            print(f"   {tag:12s} {100*(pick & fl['unbuyable']).sum().sum()/n:9.2f}% "
                  f"{100*(pick & fl['unsellable']).sum().sum()/n:10.2f}% "
                  f"{100*(pick & fl['corp_action']).sum().sum()/n:7.2f}% "
                  f"{vs.median():13.4f} {100*(vs < 0.01).mean():7.1f}%")
        print("   effect of routing around unbuyable names (net bps/day @58.5):")
        for tag, k in RULES[:2]:
            raw = stats(rule_series(Y, rk, k, n_top), PRIMARY_COST_BPS)
            fix = stats(basket(Y, sel(rk_ok, k, n_top)), PRIMARY_COST_BPS)
            print(f"     {tag:12s} as-quoted {raw['net_bps']:+7.2f} (t={raw['t']:+5.2f}"
                  f" SR={raw['sharpe']:+5.2f})  ->  buyable-only "
                  f"{fix['net_bps']:+7.2f} (t={fix['t']:+5.2f} SR={fix['sharpe']:+5.2f})")
        g = rule_series(Y, rk, 1, n_top) - PRIMARY_COST_BPS / 1e4
        top = g.nlargest(max(int(0.01 * len(g)), 1)).sum()
        print(f"   rank#1 tail concentration: best 1% of days contribute "
              f"{100*top/g.sum() if g.sum() else float('nan'):+.0f}% of the total")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--n-top", type=int, default=100)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sections", default="ABCDEFGH")
    ap.add_argument("--pool-def", default="legacy", choices=("legacy", "aprime"),
                    help="legacy = Study A(408) pool; aprime = design §5.8")
    a = ap.parse_args()
    global POOL_DEF
    POOL_DEF = a.pool_def

    from tools.tw_xsec.build_exec import to_panels
    p = load_daily_panels(a.start, engine=get_engine())
    p, ex = align(p, to_panels(pd.read_pickle(a.exec_pkl)))
    print(f"fixed sample: {len(p.raw_close)} days x {p.raw_close.shape[1]} symbols "
          f"{p.raw_close.index.min().date()}..{p.raw_close.index.max().date()}")
    offsets = [o for o in range(-50, 51, 5) if o]      # 20 symmetric offsets

    for tag, fn, args in (("A", section_a, ()), ("B", section_b, (a.draws, a.seed)),
                          ("C", section_c, ()), ("D", section_d, (offsets,)),
                          ("E", section_e, ()), ("F", section_f, ()),
                          ("G", section_g, (a.seed,)), ("H", section_h, ())):
        if tag in a.sections:
            fn(p, ex, a.n_top, *args)


if __name__ == "__main__":
    main()
