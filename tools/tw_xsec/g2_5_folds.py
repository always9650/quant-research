"""G2.5 re-run under the saga's data grading (folds.py) -- the disciplined read.

The first G2.5 pass (reports/g2_5_gate.md) used an expanding walk-forward with a
yearly refit, and picked BOTH the arm and the trading frequency f by looking at
the out-of-sample face. Four arms x six f values = 24 readings, and the headline
was the maximum of them. Under the protocol the BTC line has used verbatim since
`gbdt_wf`, that is selection on the test face, and the number it produces is a
selected maximum rather than an estimate.

This tool redoes it properly:

  * DEV / FROZEN split, frozen sealed (folds.py)
  * K=4 rolling folds with a purge gap
  * the model is fitted on inner-train; the score threshold tau that realises a
    given f is calibrated on inner-val; the winning (arm, f) is argmax of the
    MEDIAN inner-val economics across the four folds
  * that single frozen choice is then spent once on the four TEST faces
  * gate = median(4 folds) > roll-null p95 AND per-fold Q1 > 0, the cross-fold
    consistency form -- never a pooled mean, because fold-to-fold regime
    heterogeneity was measured at 3x on the BTC line

Baselines are re-measured inside every test window rather than borrowed from
the pooled run, so the comparison is like-for-like: no gate (f=1), never rotate
(f=0), a random gate at the same realised frequency, the oracle at that
frequency, and 0050.

    uv run python tools/tw_xsec/g2_5_folds.py --exec Datas/tw_xsec_exec.pkl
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

from tools.tw_xsec.common import get_engine, load_daily_panels  # noqa: E402
from tools.tw_xsec.folds import describe, dev_index, folds  # noqa: E402
from tools.tw_xsec.g0_census import align  # noqa: E402
from tools.tw_xsec.g2_5_gate import (ANN, C, arm_sim, arm_target,  # noqa: E402
                                     features, legs)

ARMS = [("flat", "int"), ("flat", "int+us"), ("hold", "int"), ("hold", "int+us")]
F_GRID = (0.7, 0.5, 0.3, 0.2, 0.1)


def fit_predict(X: pd.DataFrame, y: pd.Series, tr: slice, *pred: slice):
    from sklearn.ensemble import HistGradientBoostingRegressor
    good = y.iloc[tr].notna()
    m = HistGradientBoostingRegressor(
        max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=40,
        l2_regularization=1.0, random_state=0).fit(X.iloc[tr][good.to_numpy()],
                                                   y.iloc[tr][good])
    return [pd.Series(m.predict(X.iloc[s]), index=X.index[s]) for s in pred]


def window_ann(V, W, M, arm: str, trade: pd.Series, sl: slice) -> float:
    """Annualised net inside ONE window, entered flat at the window's first day."""
    r = arm_sim(V.iloc[sl], W.iloc[sl], M.iloc[sl], arm, trade)
    return float(r.mean() * ANN * 100)


def flags_from_tau(score: pd.Series, tau: float) -> pd.Series:
    return score.ge(tau)


def baselines(V, W, M, arm: str, sl: slice, share: float, rng,
              bench: pd.Series, draws: int = 200) -> dict:
    n = sl.stop - sl.start
    allday = pd.Series(True, index=V.index[sl])
    never = pd.Series(False, index=V.index[sl])
    k = int(round(share * n))
    rnd = []
    for _ in range(draws):
        t = np.zeros(n, dtype=bool)
        if k:
            t[rng.choice(n, size=k, replace=False)] = True
        rnd.append(window_ann(V, W, M, arm, pd.Series(t, index=V.index[sl]), sl))
    y = arm_target(V, W, M, arm).iloc[sl]
    orc = (y.ge(y.quantile(1.0 - share)) if share > 0
           else pd.Series(False, index=y.index))
    b = bench.reindex(V.index[sl]).dropna()
    return {"nogate": window_ann(V, W, M, arm, allday, sl),
            "never": window_ann(V, W, M, arm, never, sl),
            "random": float(np.mean(rnd)), "random_p95": float(np.percentile(rnd, 95)),
            "oracle": window_ann(V, W, M, arm, orc, sl),
            "bench": float(b.mean() * ANN * 100) if len(b) else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--n-top", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--pool-def", default="legacy", choices=("legacy", "aprime"),
                    help="legacy = Study A(408) pool; aprime = design §5.8")
    ap.add_argument("--no-test", action="store_true",
                    help="stop after the inner-val selection; never touch the "
                         "four TEST faces (design §5.10.2: Study A′ is inner-val only)")
    a = ap.parse_args()

    from tools.tw_xsec.build_exec import to_panels
    p = load_daily_panels(a.start, engine=get_engine())
    p, ex = align(p, to_panels(pd.read_pickle(a.exec_pkl)))
    V, W, M = legs(p, ex, a.n_top, a.pool_def)
    print(f"pool_def={a.pool_def}")
    print(describe(V.index))

    dev = dev_index(V.index)
    Vd, Wd, Md = V.loc[dev], W.loc[dev], M.loc[dev]
    bench = (p.adj_close["0050"] / p.adj_close["0050"].shift(1) - 1.0).reindex(dev)
    F = folds(len(dev))
    feats = {(arm, fs): features(p, ex, V, W, M,
                                 "pm" if arm == "flat" else "am", fs == "int+us")
             .loc[dev] for arm, fs in ARMS}
    tgt = {arm: arm_target(Vd, Wd, Md, arm) for arm in ("flat", "hold")}

    # ── selection: inner-val only ────────────────────────────────────────
    print("\n=== SELECTION (inner-val only; the test faces are untouched here) ===")
    inner = {}
    taus = {}
    for arm, fs in ARMS:
        X, y = feats[(arm, fs)], tgt[arm]
        for f in F_GRID:
            vals = []
            for fd in F:
                (sc_iv,) = fit_predict(X, y, fd.inner_train, fd.inner_val)
                tau = float(np.quantile(sc_iv, 1.0 - f))
                taus[(arm, fs, f, fd.k)] = tau
                vals.append(window_ann(Vd, Wd, Md, arm,
                                       flags_from_tau(sc_iv, tau), fd.inner_val))
            inner[(arm, fs, f)] = vals
    print(f"   {'arm':5s}/{'feat':7s} {'f':>4s} | " +
          " ".join(f"{'fold'+str(k):>8s}" for k in (1, 2, 3, 4)) +
          f" | {'median':>8s} {'Q1':>8s}")
    for key in sorted(inner, key=lambda z: -float(np.median(inner[z]))):
        arm, fs, f = key
        v = np.array(inner[key])
        print(f"   {arm:5s}/{fs:7s} {f:4.1f} | " + " ".join(f"{x:+8.1f}" for x in v) +
              f" | {np.median(v):+8.1f} {np.percentile(v, 25):+8.1f}")
    win = max(inner, key=lambda z: float(np.median(inner[z])))
    print(f"\n   FROZEN CHOICE (argmax median inner-val) = arm={win[0]} "
          f"features={win[1]} f={win[2]}")

    if a.no_test:
        print("\n   --no-test: four TEST faces + FROZEN untouched (inner-val only run).")
        return

    # ── the single spend of the four test faces ──────────────────────────
    print("\n=== TEST (four fold faces, one pre-registered comparison) ===")
    arm, fs, f = win
    X, y = feats[(arm, fs)], tgt[arm]
    rng = np.random.default_rng(a.seed)
    rows, nulls = [], []
    for fd in F:
        sc_iv, sc_te = fit_predict(X, y, fd.inner_train, fd.inner_val, fd.test)
        tau = taus[(arm, fs, f, fd.k)]           # calibrated on inner-val, frozen
        tr = flags_from_tau(sc_te, tau)
        share = float(tr.mean())
        obs = window_ann(Vd, Wd, Md, arm, tr, fd.test)
        b = baselines(Vd, Wd, Md, arm, fd.test, share, rng, bench, a.draws)
        off = [o for o in range(-50, 51, 5) if o]
        nl = [window_ann(Vd, Wd, Md, arm,
                         pd.Series(np.roll(tr.to_numpy(), o), index=tr.index),
                         fd.test) for o in off]
        nulls.append(nl)
        rows.append(dict(k=fd.k, share=share, obs=obs, null_p95=np.percentile(nl, 95),
                         **b))
    t = pd.DataFrame(rows)
    print(f"   {'fold':>4s} {'share':>6s} {'turn':>5s} {'GATE':>8s} | {'nogate':>8s} "
          f"{'never':>8s} {'random':>8s} {'oracle':>8s} {'0050':>8s} | {'null p95':>9s}")
    for _, r in t.iterrows():
        print(f"   {int(r.k):4d} {r.share:6.3f} {r.share*ANN:5.0f} {r.obs:+8.1f} | "
              f"{r.nogate:+8.1f} {r.never:+8.1f} {r.random:+8.1f} {r.oracle:+8.1f} "
              f"{r.bench:+8.1f} | {r.null_p95:+9.1f}")
    med, q1 = t.obs.median(), t.obs.quantile(0.25)
    nullmed = float(np.median([np.percentile(n, 95) for n in nulls]))
    print(f"\n   median={med:+.1f}%  Q1={q1:+.1f}%  roll-null p95 median={nullmed:+.1f}%")
    print(f"   baselines (median across folds): no-gate {t.nogate.median():+.1f}%  "
          f"never-rotate {t.never.median():+.1f}%  random@f {t.random.median():+.1f}%  "
          f"oracle {t.oracle.median():+.1f}%  0050 {t.bench.median():+.1f}%")
    g1 = med > nullmed
    g2 = q1 > 0
    g3 = med > t.never.median()
    g4 = med > t.bench.median()
    print(f"\n   GATE  median > roll-null p95 : {'PASS' if g1 else 'FAIL'}")
    print(f"   GATE  per-fold Q1 > 0        : {'PASS' if g2 else 'FAIL'}")
    print(f"   LINE  > never-rotate (0 param): {'PASS' if g3 else 'FAIL'}")
    print(f"   LINE  > 0050 (L-CAA08)        : {'PASS' if g4 else 'FAIL'}")
    print(f"\n   fold win-rate vs never-rotate: {int((t.obs > t.never).sum())}/4;  "
          f"vs random: {int((t.obs > t.random).sum())}/4;  "
          f"vs 0050: {int((t.obs > t.bench).sum())}/4")
    print("\n   FROZEN TEST (2025-01-02..2026-08-27) NOT consumed in this run.")


if __name__ == "__main__":
    main()
