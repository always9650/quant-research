"""G2.5 -- the abstention gate: can we tell which days are worth trading?

G1 left one axis with headroom. The oracle day-picker is worth +58%/yr
(g0_census §7) against 0050's +27.4%/yr (g1_baselines §4), while the selector's
bar moved to IC 0.093. So the next question is not "which stock" but
"whether to rotate at all today".

**Two accountings, because the spec disagrees with itself.** design.md §5
measures the gate as "learn day-mean, find the subset whose conditional
expectation clears 58.5bps", and g0_census §7's oracle bound is computed with
non-traded days earning ZERO. But decision 9 froze abstention as 續抱 -- keep
yesterday's basket rather than go flat. Those are different problems with
different information sets, so both are built here rather than one being
silently chosen:

  flat  decision at 13:00(t): buy today or stay out. Abstaining earns 0.
        Comparable to the §7 oracle. Morning features are legal.
  hold  decision by 09:00(t): sell this basket at 09:15 or keep it. Abstaining
        means eating the intraday leg (which averages -25.45bps) instead of
        paying the 58.5bps round trip. Nothing from day t is legal yet.

The hold arm is the frozen deployment definition; the flat arm is the one the
oracle bound was computed under. Reported side by side.

Companions per design.md §5: circular-roll null over 20 offsets, a junk arm
(same pipeline on noise features -- the default bar for any "we added
features" claim, L-HP02/L-TQ01), a positive control, the four checks, a
dev/test split and the L-CAA06 drift triple.

    uv run python tools/tw_xsec/g2_5_gate.py --exec Datas/tw_xsec_exec.pkl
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

from tools.tw_xsec.common import (PRIMARY_COST_BPS, Panels, assert_no_lookahead,  # noqa: E402
                                  board_turnover_prev, get_engine, load_daily_panels)
from tools.tw_xsec.g0_census import align  # noqa: E402
from tools.tw_xsec.us_probe import fetch_alpaca_daily, us_aligned  # noqa: E402

ANN = 245
MIN_NAMES = 20
DEV_END = "2022-01-01"
C = PRIMARY_COST_BPS / 1e4
US_SYMS = ["SPY", "QQQ", "SOXX", "SMH", "TSM"]
BENCH_0050_ANN = 27.4          # g1_baselines §4.1 -- the line G1 says is binding
ORACLE_FLAT_ANN = 58.8         # g0_census §7 at f=0.5


def nmean(x) -> float:
    """nanmean that returns 0.0 for an all-NaN slice instead of warning."""
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else 0.0


def prev_pool(M: pd.DataFrame) -> pd.DataFrame:
    """Yesterday's pool -- the basket a holding portfolio is actually carrying."""
    return M.shift(1).fillna(False).astype(bool)


# ── legs ─────────────────────────────────────────────────────────────────
def legs(p: Panels, ex: dict, n_top: int):
    """Per-name return legs plus the pool membership frame.

      V_t = vwpc(t) -> vw15(t+1)   the overnight leg we are paid for
      W_t = vw15(t) -> vwpc(t)     the intraday leg, which only a HOLDING
                                   portfolio is exposed to
      M_t = pool membership at t (turnover board top-n, lookahead-asserted)
    """
    ok = (p.hygiene_mask() & ex["vw30"].notna() & ex["vw15"].notna()
          & ex["vwpc"].notna())
    board = board_turnover_prev(p)
    assert_no_lookahead(board, "pm")
    rk = board.where(ok).rank(axis=1, ascending=False, method="first")
    M = rk.le(n_top)
    V = (ex["vw15"].shift(-1) / ex["vwpc"] - 1.0).where(ok)
    W = (ex["vwpc"] / ex["vw15"] - 1.0).where(ok)
    keep = (M & V.notna()).sum(axis=1).ge(MIN_NAMES)
    return V[keep], W[keep], M[keep] & V.notna()[keep]


# ── the two simulations ──────────────────────────────────────────────────
def sim_flat(V, M, trade: pd.Series) -> pd.Series:
    """Abstaining = out of the market. Trading day t: buy vwpc(t), sell
    vw15(t+1), pay the round trip. This is g0_census §7's accounting."""
    vbar = V.where(M).mean(axis=1)
    return (vbar - C).where(trade, 0.0)


def sim_hold(V, W, M, trade: pd.Series) -> pd.Series:
    """Abstaining = keep the basket (decision 9). A held basket earns the
    intraday leg it would otherwise have sat out, and pays nothing. Weights are
    equal-weighted daily inside the held basket -- a held basket's weights do
    drift, but over the few days a gate holds it, that is immaterial."""
    Va, Wa = V.to_numpy(), W.to_numpy()
    Mb = M.to_numpy()
    out = np.zeros(len(V))
    held = None
    for i, do in enumerate(trade.to_numpy()):
        if do or held is None:
            m = Mb[i]
            out[i] = nmean(Va[i][m]) - C
            held = m
        else:
            out[i] = (1.0 + nmean(Wa[i][held])) * (1.0 + nmean(Va[i][held])) - 1.0
    return pd.Series(out, index=V.index)


def arm_sim(V, W, M, arm: str, trade: pd.Series) -> pd.Series:
    return sim_flat(V, M, trade) if arm == "flat" else sim_hold(V, W, M, trade)


def random_gate(V, W, M, arm: str, share: float, mask: pd.Series,
                rng, draws: int = 200) -> float:
    """Trading the SAME fraction of days, chosen at random.

    This is the baseline that matters. The act of rotating is worth -33.6bps on
    an average day, so ANY gate that trades less looks better than f=1 -- even
    one that knows nothing. Credit belongs only to what a gate adds over
    choosing those days by coin flip.
    """
    n = len(V)
    k = int(round(share * n))
    acc = []
    for _ in range(draws):
        t = np.zeros(n, dtype=bool)
        t[rng.choice(n, size=k, replace=False)] = True
        acc.append(arm_sim(V, W, M, arm, pd.Series(t, index=V.index))[mask].mean())
    return float(np.mean(acc) * ANN * 100)


def oracle_gate(V, W, M, arm: str, share: float, mask: pd.Series) -> float:
    """Perfect foresight at the same trading frequency -- the ceiling."""
    vbar = V.where(M).mean(axis=1)
    wbar = W.where(prev_pool(M)).mean(axis=1).fillna(0.0)
    key = vbar if arm == "flat" else (vbar - C) - ((1 + wbar) * (1 + vbar) - 1)
    t = key.ge(key.quantile(1.0 - share)) if share > 0 else pd.Series(False, index=V.index)
    return float(arm_sim(V, W, M, arm, t)[mask].mean() * ANN * 100)


def score_stats(r: pd.Series, share: float) -> dict:
    sd = r.std()
    return {"ann_pct": r.mean() * ANN * 100, "bps": r.mean() * 1e4,
            "sharpe": r.mean() / sd * math.sqrt(ANN) if sd else np.nan,
            "pos": float((r > 0).mean()), "share": share,
            "turnover": share * ANN,
            "t": r.mean() / (sd / math.sqrt(len(r))) if sd else np.nan}


# ── features ─────────────────────────────────────────────────────────────
def features(p: Panels, ex: dict, V, W, M, arm: str, use_us: bool) -> pd.DataFrame:
    """Everything legal at the arm's decision moment, and nothing else.

    'pm' decides at 13:00(t): the overnight leg that ended 09:15(t) is known,
    and so is the 09:30-13:00 drift of day t. 'am' decides at 09:00(t): day t
    has not started, and V(t-1) has not finished either -- it completes at
    09:15(t) -- so the freshest complete overnight leg is V(t-2).
    """
    lv = 1 if arm == "pm" else 2          # lag on the overnight-leg series
    lm = 0 if arm == "pm" else 1          # lag on same-day intraday drift
    vbar, sdx = V.where(M).mean(axis=1), V.where(M).std(axis=1)
    brd = (V.where(M) > 0).mean(axis=1)
    wbar = W.where(prev_pool(M)).mean(axis=1)
    mid = (ex["pmid_a"] / ex["vw15"] - 1.0).where(prev_pool(M)).mean(axis=1)
    mid = mid.reindex(V.index)

    f = pd.DataFrame(index=V.index)
    f["v_lag"] = vbar.shift(lv)
    f["v_ma5"] = vbar.shift(lv).rolling(5).mean()
    f["v_ma20"] = vbar.shift(lv).rolling(20).mean()
    f["v_sd20"] = vbar.shift(lv).rolling(20).std()
    f["sdx"] = sdx.shift(lv)
    f["sdx_ma20"] = sdx.shift(lv).rolling(20).mean()
    f["breadth"] = brd.shift(lv)
    f["breadth_ma5"] = brd.shift(lv).rolling(5).mean()
    f["w_lag"] = wbar.shift(1)
    f["w_ma5"] = wbar.shift(1).rolling(5).mean()
    f["mid"] = mid.shift(lm)
    f["mid_ma5"] = mid.shift(lm).rolling(5).mean()
    if "0050" in p.adj_close.columns:               # market state, close(t-1)
        b = p.adj_close["0050"]
        r1 = (b / b.shift(1) - 1.0).reindex(V.index)
        f["mkt_r1"] = r1.shift(1)
        f["mkt_r5"] = r1.shift(1).rolling(5).sum()
        f["mkt_ma20"] = (b / b.rolling(20).mean() - 1.0).reindex(V.index).shift(1)
        f["mkt_vol20"] = r1.shift(1).rolling(20).std()
    f["dow"] = V.index.dayofweek.to_numpy()
    if use_us:
        us = fetch_alpaca_daily(US_SYMS)
        ur = np.log(us / us.shift(1))
        # lag_sessions=1 = the session that closed 04:00 Taipei on day t, so it
        # is complete before either arm's decision moment (design §6.5).
        prior = us_aligned(ur, V.index, 1)
        for s in US_SYMS:
            f[f"us_{s}"] = prior[s]
        f["us_ma3"] = prior[US_SYMS].mean(axis=1).rolling(3).mean()
    return f


# ── walk-forward ─────────────────────────────────────────────────────────
def walk_forward(X: pd.DataFrame, y: pd.Series, first_year: int, model: str):
    """Expanding window, refit once a year. Every prediction is strictly OOS."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    pred = pd.Series(np.nan, index=X.index)
    years = sorted({d.year for d in X.index if d.year >= first_year})
    for yr in years:
        tr = X.index < f"{yr}-01-01"
        te = (X.index >= f"{yr}-01-01") & (X.index < f"{yr + 1}-01-01")
        Xtr, ytr = X[tr], y[tr]
        good = ytr.notna() & Xtr.notna().all(axis=1) if model == "ridge" \
            else ytr.notna()
        if good.sum() < 200 or te.sum() == 0:
            continue
        if model == "ridge":
            sc = StandardScaler().fit(Xtr[good])
            m = Ridge(alpha=10.0).fit(sc.transform(Xtr[good]), ytr[good])
            Xte = X[te].fillna(Xtr[good].median())
            pred[te] = m.predict(sc.transform(Xte))
        else:
            m = HistGradientBoostingRegressor(
                max_depth=3, max_iter=200, learning_rate=0.05,
                min_samples_leaf=40, l2_regularization=1.0,
                random_state=0).fit(Xtr[good], ytr[good])
            pred[te] = m.predict(X[te])
    return pred


def causal_trade_flags(score: pd.Series, f: float, warmup: int = 250) -> pd.Series:
    """Trade the top f of days -- thresholded on the PAST distribution only.

    Taking the top f by the full-sample quantile would leak the future through
    the threshold even when every score is honest, which is exactly the shape
    of mistake design §7 red line 1 is about.
    """
    s = score.to_numpy()
    out = np.zeros(len(s), dtype=bool)
    if f <= 0.0:
        return pd.Series(out, index=score.index)
    for i in range(len(s)):
        if np.isnan(s[i]):
            continue
        past = s[max(0, i - 10000):i]
        past = past[~np.isnan(past)]
        if len(past) < warmup:
            out[i] = True                    # before warmup, behave like f=1
        else:
            out[i] = s[i] >= np.quantile(past, 1.0 - f)
    return pd.Series(out, index=score.index)


# ── sections ─────────────────────────────────────────────────────────────
def section_a(V, W, M) -> None:
    print("\n=== A. the two accountings, and their oracle ceilings ===")
    allday = pd.Series(True, index=V.index)
    base_f, base_h = sim_flat(V, M, allday), sim_hold(V, W, M, allday)
    print(f"   no gate (f=1, identical in both): {score_stats(base_f, 1.0)['ann_pct']:+7.1f}%/yr "
          f"({score_stats(base_f, 1.0)['bps']:+.2f} bps/day)  [G1 whole-pool line]")
    vbar = V.where(M).mean(axis=1)
    wbar = W.where(prev_pool(M)).mean(axis=1).fillna(0.0)
    print(f"   pool legs: overnight V={vbar.mean()*1e4:+.2f} bps  "
          f"intraday W={wbar.mean()*1e4:+.2f} bps  cost={PRIMARY_COST_BPS:.1f} bps")
    print(f"   -> rotating buys you (-W - cost) = {-wbar.mean()*1e4 - PRIMARY_COST_BPS:+.2f} "
          f"bps/day on an average day: the ACT of rotating is the negative term")
    print(f"\n   {'f':>5s} {'flat oracle':>12s} {'hold oracle':>12s} "
          f"{'flat share':>11s} {'turnover/yr':>12s}")
    for f in (1.0, 0.7, 0.5, 0.3, 0.2):
        thr = vbar.quantile(1.0 - f)
        tf = vbar.ge(thr)
        rf = sim_flat(V, M, tf)
        # myopic hold oracle: rotate only when rotating actually beat holding
        gain = (vbar - C) - ((1 + wbar) * (1 + vbar) - 1)
        rot = gain.ge(gain.quantile(1.0 - f))
        rh = sim_hold(V, W, M, rot)
        print(f"   {f:5.2f} {rf.mean()*ANN*100:+11.1f}% {rh.mean()*ANN*100:+11.1f}% "
              f"{tf.mean():11.3f} {tf.mean()*ANN:12.0f}")
    print(f"   (reference: g0_census §7 flat oracle +58.8% @f=0.5; 0050 B&H "
          f"{BENCH_0050_ANN:+.1f}%; no gate {score_stats(base_f,1.0)['ann_pct']:+.1f}%)")


def arm_target(V, W, M, arm: str) -> pd.Series:
    """What each arm is actually deciding about.

    flat: tonight's pool day-mean (design §5, "learn day-mean").
    hold: the ADVANTAGE OF ROTATING -- (trade) minus (hold through). That is
    driven by the intraday leg, not the overnight one, so a score that predicts
    the day-mean is the wrong instrument for this arm entirely.
    """
    vbar = V.where(M).mean(axis=1)
    wbar = W.where(prev_pool(M)).mean(axis=1).fillna(0.0)
    return vbar if arm == "flat" else (vbar - C) - ((1 + wbar) * (1 + vbar) - 1)


def run_arm(V, W, M, X: pd.DataFrame, arm: str, model: str, first_year: int,
            rng, fs=(0.7, 0.5, 0.3, 0.2, 0.1, 0.0),
            draws: int = 200) -> tuple[pd.Series, pd.DataFrame]:
    y = arm_target(V, W, M, arm)
    score = walk_forward(X, y, first_year, model)
    oos = score.notna()
    rows = []
    base = arm_sim(V, W, M, arm, pd.Series(True, index=V.index))[oos]
    b = score_stats(base, 1.0)
    b.update({"f": 1.0, "rand": b["ann_pct"], "oracle": b["ann_pct"],
              "capture": np.nan})
    rows.append(b)
    for f in fs:
        tr = causal_trade_flags(score, f)
        r = arm_sim(V, W, M, arm, tr)[oos]
        sh = float(tr[oos].mean())
        st = score_stats(r, sh)
        st["f"] = f
        st["rand"] = random_gate(V, W, M, arm, sh, oos, rng, draws)
        st["oracle"] = oracle_gate(V, W, M, arm, sh, oos)
        st["capture"] = ((st["ann_pct"] - st["rand"]) / (st["oracle"] - st["rand"])
                         if st["oracle"] > st["rand"] else np.nan)
        rows.append(st)
    return score, pd.DataFrame(rows).assign(
        rank_ic=score[oos].corr(y[oos], method="spearman"))


def show(tag: str, tab: pd.DataFrame) -> None:
    print(f"\n-- {tag} (walk-forward OOS, rank-IC(score, target)="
          f"{tab.rank_ic.iloc[0]:+.4f}) --")
    print(f"   {'f':>5s} {'share':>6s} {'turn':>5s} {'bps/day':>9s} {'ann':>8s} "
          f"{'SR':>6s} {'t':>6s} | {'random@f':>9s} {'oracle@f':>9s} {'capture':>8s}")
    for _, r in tab.iterrows():
        cap = "     -   " if not np.isfinite(r.capture) else f"{100*r.capture:7.1f}%"
        print(f"   {r.f:5.2f} {r.share:6.3f} {r.turnover:5.0f} {r.bps:+9.2f} "
              f"{r.ann_pct:+7.1f}% {r.sharpe:+6.2f} {r.t:+6.2f} | "
              f"{r.rand:+8.1f}% {r.oracle:+8.1f}% {cap}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--n-top", type=int, default=100)
    ap.add_argument("--model", default="hgb", choices=("hgb", "ridge"))
    ap.add_argument("--first-year", type=int, default=2021)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sections", default="ABCDEF")
    a = ap.parse_args()

    from tools.tw_xsec.build_exec import to_panels
    p = load_daily_panels(a.start, engine=get_engine())
    p, ex = align(p, to_panels(pd.read_pickle(a.exec_pkl)))
    V, W, M = legs(p, ex, a.n_top)
    print(f"sample: {len(V)} days x pool~{M.sum(axis=1).mean():.0f} "
          f"{V.index.min().date()}..{V.index.max().date()}  model={a.model} "
          f"first OOS year={a.first_year}")

    if "A" in a.sections:
        section_a(V, W, M)

    feats = {("flat", "int"): features(p, ex, V, W, M, "pm", False),
             ("flat", "int+us"): features(p, ex, V, W, M, "pm", True),
             ("hold", "int"): features(p, ex, V, W, M, "am", False),
             ("hold", "int+us"): features(p, ex, V, W, M, "am", True)}
    scores = {}
    if "B" in a.sections:
        print("\n=== B. realised gate, walk-forward OOS ===")
        rng0 = np.random.default_rng(a.seed)
        for (arm, fset), X in feats.items():
            sc, tab = run_arm(V, W, M, X, arm, a.model, a.first_year, rng0)
            scores[(arm, fset)] = sc
            show(f"arm={arm} features={fset} ({X.shape[1]} cols)", tab)

    if "C" in a.sections and scores:
        print("\n=== C. nulls: circular-roll + junk arm (L-UNI-06 / L-HP02) ===")
        offsets = [o for o in range(-50, 51, 5) if o]
        rng = np.random.default_rng(a.seed)
        for (arm, fset), sc in scores.items():
            oos = sc.notna()
            def ann_at(s2: pd.Series) -> float:
                tr = causal_trade_flags(s2, 0.5)
                r = (sim_flat(V, M, tr) if arm == "flat"
                     else sim_hold(V, W, M, tr))[oos]
                return float(r.mean() * ANN * 100)

            obs = ann_at(sc)
            nulls = [ann_at(pd.Series(np.roll(sc.to_numpy(), o), index=sc.index))
                     for o in offsets]
            n = np.array(nulls)
            Xj = pd.DataFrame(rng.standard_normal(feats[(arm, fset)].shape),
                              index=feats[(arm, fset)].index)
            _, jt = run_arm(V, W, M, Xj, arm, a.model, a.first_year, rng,
                            fs=(0.5,), draws=30)
            print(f"   {arm:5s}/{fset:7s} @f=0.5: obs={obs:+7.1f}%  "
                  f"roll-null mean={n.mean():+7.1f}% sd={n.std():5.1f} "
                  f"p95={np.percentile(n,95):+7.1f}%  z={(obs-n.mean())/n.std():+5.2f} "
                  f"{'PASS' if obs > np.percentile(n,95) else 'fail':>4s} | "
                  f"junk={jt.ann_pct.iloc[1]:+7.1f}%")

    if "D" in a.sections:
        print("\n=== D. positive control (synthetic score of known IC) ===")
        print("   each arm is controlled against ITS OWN target: the flat arm "
              "decides on\n   tonight's day-mean, the hold arm on the value of "
              "rotating (an intraday\n   quantity) -- one synthetic score cannot "
              "serve both.")
        rng = np.random.default_rng(a.seed)
        for arm in ("flat", "hold"):
            y = arm_target(V, W, M, arm)
            z = (y - y.mean()) / y.std()
            print(f"\n   arm={arm}: {'rho':>6s} {'realised IC':>12s} "
                  f"{'@f=0.5':>9s} {'@f=0.2':>9s}")
            for rho in (0.0, 0.05, 0.10, 0.20, 0.40, 0.80):
                e = pd.Series(rng.standard_normal(len(y)), index=y.index)
                sc = z * rho + e * math.sqrt(max(1 - rho ** 2, 0.0))
                cells = " ".join(
                    f"{arm_sim(V, W, M, arm, causal_trade_flags(sc, ff)).mean()*ANN*100:+8.1f}%"
                    for ff in (0.5, 0.2))
                print(f"   {'':11s} {rho:6.2f} "
                      f"{sc.corr(y, method='spearman'):+12.4f} {cells}")

    if "E" in a.sections and scores:
        print("\n=== E. four checks + dev/test on the best arm ===")
        for (arm, fset), sc in scores.items():
            oos = sc.notna()
            best = max((0.5, 0.3, 0.2, 0.1),
                       key=lambda ff: arm_sim(V, W, M, arm,
                                              causal_trade_flags(sc, ff))[oos].mean())
            tr = causal_trade_flags(sc, best)
            r = arm_sim(V, W, M, arm, tr)[oos]
            yrs = sorted({d.year for d in r.index})
            cells = " ".join(f"{r[r.index.year == y].mean()*ANN*100:+7.1f}" for y in yrs)
            print(f"   {arm:5s}/{fset:7s} @best f={best:.1f}: " +
                  " ".join(f"{y:>7d}" for y in yrs))
            print(f"   {'':13s}           {cells}")
            no26 = r[r.index.year != 2026]
            dev, tst = r[r.index < DEV_END], r[r.index >= DEV_END]
            print(f"   {'':13s} all={r.mean()*ANN*100:+7.1f}% drop2026="
                  f"{no26.mean()*ANN*100:+7.1f}% %pos={100*(r>0).mean():5.1f} | "
                  f"dev(n={len(dev)})={dev.mean()*ANN*100 if len(dev) else float('nan'):+7.1f}% "
                  f"test(n={len(tst)})={tst.mean()*ANN*100:+7.1f}%")

    if "F" in a.sections:
        print("\n=== F. drift triple diagnostic (L-CAA06) ===")
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.model_selection import cross_val_score
        X = feats[("flat", "int+us")].dropna()
        lab = (X.index >= DEV_END).astype(int)
        auc = cross_val_score(HistGradientBoostingClassifier(max_depth=3, random_state=0),
                              X, lab, cv=4, scoring="roc_auc").mean()
        vbar = V.where(M).mean(axis=1)
        d, t = X.index < DEV_END, X.index >= DEV_END
        psi, flip = [], 0
        for c in X.columns:
            q = np.quantile(X[c][d], np.linspace(0, 1, 11)[1:-1])
            pd_, pt = (np.histogram(X[c][d], [-np.inf, *q, np.inf])[0] / d.sum(),
                       np.histogram(X[c][t], [-np.inf, *q, np.inf])[0] / t.sum())
            psi.append(float(np.sum((pt - pd_) * np.log((pt + 1e-6) / (pd_ + 1e-6)))))
            i1 = X[c][d].corr(vbar[X.index][d], method="spearman")
            i2 = X[c][t].corr(vbar[X.index][t], method="spearman")
            flip += int(np.sign(i1) != np.sign(i2))
        print(f"   domain-classifier AUC(dev vs test) = {auc:.3f}  "
              f"(0.5 = indistinguishable; >0.75 = strong drift)")
        print(f"   PSI: median={np.median(psi):.3f} max={max(psi):.3f} "
              f"(>0.25 = large shift)   per-feature IC sign flips: "
              f"{flip}/{len(X.columns)}")


if __name__ == "__main__":
    main()
