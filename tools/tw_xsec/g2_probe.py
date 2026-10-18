"""G2 arm-3 Phase-0 probe: is tomorrow's top-k board membership learnable at all?

Pre-registered in design.md §5.2 (committed before this ran). Everything here
happens on inner-val; the four TEST faces and the frozen span are untouched, so
the 2x2 label ablation and any tuning cost nothing that a later gate needs.

Two questions, deliberately separated (design §5.2.5):

  Y1  can the model identify tomorrow's top-k at all?   AUC, hit@k vs k/N
  Y2  does identifying them pay after 58.5bps?          net bps at k=1,3,5

They can diverge, and which one fails says what to fix -- G1 §8 is the standing
example, where the change-board rule predicted membership perfectly (it WAS the
board) and still could not be traded because 14% of its picks were locked
limit-up in the buy window. So the buyable filter is mandatory on Y2 here.

    uv run python tools/tw_xsec/g2_probe.py --exec Datas/tw_xsec_exec.pkl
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
                                  board_turnover_prev, get_engine, load_daily_panels,
                                  pool_mask)
from tools.tw_xsec.folds import dev_index, folds  # noqa: E402
from tools.tw_xsec.g0_census import align  # noqa: E402
from tools.tw_xsec.g1_baselines import flags  # noqa: E402
from tools.tw_xsec.us_probe import fetch_us_daily, us_aligned  # noqa: E402

ANN = 245
C = PRIMARY_COST_BPS / 1e4
US_SYMS = ["SPY", "QQQ", "SOXX", "SMH", "TSM"]


def build(p: Panels, ex: dict, n_top: int, pool_def: str = "legacy",
          board: pd.DataFrame | None = None):
    """Long-format (symbol, date) design matrix + the two label definitions.

    Every column is derivable at 13:00 of day t. From the exec cache that means
    day t's 09:01-09:15, 09:01-09:30 and 09:30-13:00 aggregates only -- `hi`,
    `lo`, `v_day` and `rspc` all span past 13:00 and are used at t-1 or not at
    all.

    `board` (design §5.11.3): the signal whose top-`n_top` defines pool
    membership `M`. Default = `board_turnover_prev`, which reproduces every
    earlier reading bit for bit. A custom board changes ONLY `M` (and the two
    M-derived columns `to_days20` / `entries20`); the turnover-rank columns are
    always computed from the turnover board so the selector's information set
    is unchanged across pools.
    """
    ok = pool_mask(p, ex, pool_def, fixes=LEGACY_POOL)      # §5.8: X and label sides share it
    tb, cb = board_turnover_prev(p), board_change_prev(p)
    assert_no_lookahead(tb, "pm")
    assert_no_lookahead(cb, "pm")
    V = (ex["vw15"].shift(-1) / ex["vwpc"] - 1.0).where(ok)
    G = (p.raw_close.shift(-1) / p.raw_close - 1.0).where(ok)   # tomorrow's board
    trk = tb.where(ok & V.notna()).rank(axis=1, ascending=False, method="first")
    crk = cb.where(ok & V.notna()).rank(axis=1, ascending=False, method="first")
    if board is None:
        M = trk.le(n_top)
    else:
        assert_no_lookahead(board, "pm")
        brk = board.where(ok & V.notna()).rank(axis=1, ascending=False, method="first")
        M = brk.le(n_top)

    f = {}
    f["to_rank"] = trk / n_top
    f["to_days20"] = M.rolling(20).sum()
    f["to_rank_m5"] = trk.rolling(5).mean() / n_top
    f["to_rank_m20"] = trk.rolling(20).mean() / n_top
    f["to_rank_slope"] = (trk - trk.shift(5)) / n_top
    f["cg_rank"] = crk / n_top
    f["cg_days20"] = crk.le(n_top).rolling(20).sum()
    f["cg_days20_t10"] = crk.le(10).rolling(20).sum()
    f["cg_rank_m5"] = crk.rolling(5).mean() / n_top
    f["cg_rank_m20"] = crk.rolling(20).mean() / n_top
    f["entries20"] = (M & ~M.shift(1).fillna(False)).rolling(20).sum()

    rr = p.raw_return
    f["r1"] = rr.shift(1)
    f["r5"] = rr.shift(1).rolling(5).sum()
    f["r20"] = rr.shift(1).rolling(20).sum()
    f["dist_hi20"] = p.raw_close.shift(1) / p.raw_close.shift(1).rolling(20).max() - 1.0
    f["vol20"] = rr.shift(1).rolling(20).std()
    tv = p.turnover.shift(1)
    f["tv_z"] = (tv - tv.rolling(20).mean()) / tv.rolling(20).std()

    # day t up to 13:00 -- the part of the session already visible at the decision
    f["gap_open"] = ex["p15_a"] / p.adj_close.shift(1) - 1.0
    f["morn_drift"] = ex["p30_a"] / ex["p15_a"] - 1.0
    f["mid_drift"] = ex["pmid_a"] / ex["p30_a"] - 1.0
    f["rs30"] = ex["rs30"]
    f["nb30"] = ex["nb30"] / 30.0
    f["v30_z"] = ex["v30"] / ex["v30"].rolling(20).mean().shift(1)
    f["vmid_z"] = ex["vmid"] / ex["vmid"].rolling(20).mean().shift(1)

    # day-level context: no within-day ranking power on its own, but HGB can
    # interact it with the symbol-level columns (design §5.2.3)
    mkt = f["gap_open"].where(M).mean(axis=1)
    f["mkt_gap"] = pd.DataFrame({c: mkt for c in V.columns})
    us = np.log(fetch_us_daily(US_SYMS)).diff()
    prior = us_aligned(us, V.index, 1)
    for s in ("SOXX", "SPY"):
        f[f"us_{s}"] = pd.DataFrame({c: prior[s] for c in V.columns})

    return V, G, M, f


def stack(V, G, M, f, dev, n_top: int, k_label: int, ylab: str, unb):
    """One row per (date, symbol) inside the pool, with both labels attached."""
    m = M.loc[dev]
    tgt = (G if ylab == "board" else V).loc[dev].where(m)
    y = tgt.rank(axis=1, ascending=False, method="first").le(k_label)
    def st(fr, name=None):
        z = fr.stack(future_stack=True)
        z.index.names = ["date", "sym"]
        return z.rename(name) if name else z

    X = pd.concat({k: st(v.loc[dev].where(m)) for k, v in f.items()}, axis=1)
    X.index.names = ["date", "sym"]
    out = X.join(st(y, "y")).join(st(V.loc[dev].where(m), "v")).join(
        st(unb.loc[dev].where(m), "unb"))
    return out[out.y.notna() & out.v.notna()]


def econ(d: pd.DataFrame, score: pd.Series, k: int, buyable: bool) -> dict:
    """Buy the top-k by score each day; optionally skip names locked at the ceiling."""
    s = score.copy()
    if buyable:
        s = s.where(~d.unb.astype(bool).to_numpy())
    r = s.groupby(level=0).rank(ascending=False, method="first")
    pick = r.le(k)
    daily = d.v[pick].groupby(level=0).mean().dropna()
    net = daily - C
    return {"bps": net.mean() * 1e4, "ann": net.mean() * ANN * 100,
            "n_days": len(net), "pos": float((net > 0).mean())}


def hit_at(d: pd.DataFrame, score: pd.Series, k: int, k_label: int,
           buyable: bool = False) -> float:
    """|model top-k ∩ true top-K_label| / k, averaged over days.

    The random baseline is **K_label / N, independent of k** -- the true set has
    size K_label, so each randomly chosen name is in it with that probability
    however many you choose. (An earlier version of this file printed k/N, which
    is the baseline for a different metric and understates k=1 by 5-10x.)

    `buyable=True` drops names locked at the ceiling in the buy window before
    ranking (Phase 2 §1 reconciliation; design §5.10.2.3 makes it mandatory).
    """
    s = score.where(~d.unb.astype(bool).to_numpy()) if buyable else score
    r = s.groupby(level=0).rank(ascending=False, method="first")
    hit = (r.le(k) & d.y.astype(bool)).groupby(level=0).sum()
    return float((hit / k).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--n-top", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool-def", default="legacy", choices=("legacy", "aprime"),
                    help="legacy = Study A(408) pool; aprime = design §5.8")
    ap.add_argument("--hit-buyable", action="store_true",
                    help="report hit@k buyable-filtered (design §5.10.2.3)")
    a = ap.parse_args()

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from tools.tw_xsec.build_exec import to_panels

    p = load_daily_panels(a.start, engine=get_engine())
    p, ex = align(p, to_panels(pd.read_pickle(a.exec_pkl)))
    V, G, M, f = build(p, ex, a.n_top, a.pool_def)
    unb = flags(p, ex)["unbuyable"]
    print(f"pool_def={a.pool_def}  hit@k buyable-filtered={a.hit_buyable}")
    keep = M.sum(axis=1).ge(20) & V.notna().any(axis=1)
    dev = dev_index(V.index[keep])
    F = folds(len(dev))
    print(f"DEV {len(dev)} days {dev[0].date()}..{dev[-1].date()}  "
          f"N={a.n_top}  features={len(f)}  (TEST faces + frozen untouched)")

    rng = np.random.default_rng(a.seed)
    fit = lambda Xtr, ytr: HistGradientBoostingClassifier(   # noqa: E731
        max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=100,
        l2_regularization=1.0, random_state=0).fit(Xtr, ytr)

    print("\n=== inner-val 2x2 ablation (label definition x K_label) ===")
    print(f"   {'label':7s} {'K':>3s} | " + " ".join(f"{'AUC f'+str(i):>8s}" for i in (1,2,3,4))
          + f" | {'med':>6s} {'null p95':>9s} | " +
          " ".join(f"{'hit@'+str(k):>7s}" for k in (1, 3, 5, 10)))
    store = {}
    for ylab in ("board", "window"):
        for kl in (5, 10):
            aucs, hits, nets = [], {k: [] for k in (1, 3, 5, 10)}, {k: [] for k in (1, 3, 5)}
            nulls = []
            for fd in F:
                tr = stack(V, G, M, f, dev[fd.inner_train], a.n_top, kl, ylab, unb)
                iv = stack(V, G, M, f, dev[fd.inner_val], a.n_top, kl, ylab, unb)
                cols = list(f)
                m = fit(tr[cols], tr.y.astype(int))
                s = pd.Series(m.predict_proba(iv[cols])[:, 1], index=iv.index)
                aucs.append(roc_auc_score(iv.y.astype(int), s))
                for k in (1, 3, 5, 10):
                    hits[k].append(hit_at(iv, s, k, kl, a.hit_buyable))
                for k in (1, 3, 5):
                    nets[k].append(econ(iv, s, k, True)["ann"])
                for o in [x for x in range(-50, 51, 5) if x]:
                    nulls.append(roc_auc_score(
                        iv.y.astype(int), np.roll(s.to_numpy(), o)))
            store[(ylab, kl)] = (aucs, hits, nets)
            print(f"   {ylab:7s} {kl:3d} | " + " ".join(f"{x:8.4f}" for x in aucs) +
                  f" | {np.median(aucs):6.4f} {np.percentile(nulls, 95):9.4f} | " +
                  " ".join(f"{np.median(hits[k]):7.3f}" for k in (1, 3, 5, 10)))
    for kl in (5, 10):
        print(f"   {'random':7s} {kl:3d} | " + " " * 39 + " |" + " " * 18 + " | " +
              " ".join(f"{kl/a.n_top:7.3f}" for _ in (1, 3, 5, 10)) +
              "   <- K_label/N, same for every k")

    print("\n=== Y2 economics on inner-val (ann %, buyable-filtered, @58.5bps) ===")
    print(f"   {'label':7s} {'K':>3s} | " +
          " ".join(f"{'k='+str(k):>9s}" for k in (1, 3, 5)))
    for key, (_, _, nets) in store.items():
        print(f"   {key[0]:7s} {key[1]:3d} | " +
              " ".join(f"{np.median(nets[k]):+8.1f}%" for k in (1, 3, 5)))

    print("\n=== junk arm (same pipeline, noise features), label=board K=10 ===")
    ja, jn = [], []
    for fd in F:
        tr = stack(V, G, M, f, dev[fd.inner_train], a.n_top, 10, "board", unb)
        iv = stack(V, G, M, f, dev[fd.inner_val], a.n_top, 10, "board", unb)
        Xtr = pd.DataFrame(rng.standard_normal((len(tr), len(f))), index=tr.index)
        Xiv = pd.DataFrame(rng.standard_normal((len(iv), len(f))), index=iv.index)
        m = fit(Xtr, tr.y.astype(int))
        s = pd.Series(m.predict_proba(Xiv)[:, 1], index=iv.index)
        ja.append(roc_auc_score(iv.y.astype(int), s))
        jn.append(econ(iv, s, 1, True)["ann"])
    print(f"   AUC per fold: " + " ".join(f"{x:.4f}" for x in ja) +
          f"  median={np.median(ja):.4f}   k=1 ann median={np.median(jn):+.1f}%")

    print("\n=== N sweep on inner-val (P-TWX-14), label=window K=10 ===")
    print(f"   {'N':>4s} | {'AUC med':>8s} | " +
          " ".join(f"{'hit@'+str(k):>7s}" for k in (1, 3, 5)) +
          f" {'rand':>6s} | " + " ".join(f"{'ann k='+str(k):>10s}" for k in (1, 3, 5)))
    for N in (30, 40, 60, 80, 100):
        Vn, Gn, Mn, fn = build(p, ex, N, a.pool_def)
        kp = Mn.sum(axis=1).ge(min(20, N)) & Vn.notna().any(axis=1)
        dv = dev_index(Vn.index[kp])
        FN = folds(len(dv))
        au, hh, nn = [], {k: [] for k in (1, 3, 5)}, {k: [] for k in (1, 3, 5)}
        for fd in FN:
            tr = stack(Vn, Gn, Mn, fn, dv[fd.inner_train], N, 10, "window", unb)
            iv = stack(Vn, Gn, Mn, fn, dv[fd.inner_val], N, 10, "window", unb)
            cols = list(fn)
            m = fit(tr[cols], tr.y.astype(int))
            sc = pd.Series(m.predict_proba(iv[cols])[:, 1], index=iv.index)
            au.append(roc_auc_score(iv.y.astype(int), sc))
            for k in (1, 3, 5):
                hh[k].append(hit_at(iv, sc, k, 10, a.hit_buyable))
                nn[k].append(econ(iv, sc, k, True)["ann"])
        print(f"   {N:4d} | {np.median(au):8.4f} | " +
              " ".join(f"{np.median(hh[k]):7.3f}" for k in (1, 3, 5)) +
              f" {10/N:6.3f} | " +
              " ".join(f"{np.median(nn[k]):+9.1f}%" for k in (1, 3, 5)))

    print("\n   FROZEN + 4 TEST faces untouched.")


if __name__ == "__main__":
    main()
