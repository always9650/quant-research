"""G2 arm-3 Phase 2-A: reconcile the two hit@1 readings, then a meta-label
abstention layer on top of the tail-membership nominator.

Pre-registered in design.md §5.3 (committed as 455d263 before this ran).
Everything here is on inner-val; the four TEST faces and FROZEN are untouched.

Section A -- reconciliation (design §5.3.1)
    Phase 0 printed hit@1 = 0.394 (no buyable filter, median of folds) in §1 and
    0.251 (buyable-filtered, folds pooled) in §4. Two factors moved at once;
    this fills in the other two cells of the 2x2 and attributes the gap.

Section B -- abstention (design §5.3.2)
    stage 1 nominates (the Phase 0 model, unchanged); stage 2 decides whether
    to act on each nomination, label y2 = 1{V > 0} -- cost stays out of the
    label. Abstaining on a slot means holding yesterday's name in that slot
    (decision 9): it earns the intraday leg it would otherwise have sat out
    plus tonight's overnight leg, and pays nothing.

    Arms   s1-thresh   abstain when the stage-1 probability itself is low
           meta-slot   abstain per slot when stage-2 p2 < tau
           meta-day    abstain on every slot when the day's mean p2 < tau
    tau is calibrated on inner-val to realise an abstention fraction f.

    The credit line is the same-f RANDOM abstention null: rotating is worth
    -33.6 bps on an average day, so anything that rotates less looks better
    than f=0. Only what a gate adds over abstaining by coin flip is its own.

    uv run python tools/tw_xsec/g2_meta.py --exec Datas/tw_xsec_exec.pkl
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

from tools.tw_xsec.common import LEGACY_POOL, PRIMARY_COST_BPS  # noqa: E402
from tools.tw_xsec.folds import PURGE, Fold, dev_index, folds  # noqa: E402
from tools.tw_xsec.g2_probe import build, stack  # noqa: E402

ANN = 245
C = PRIMARY_COST_BPS / 1e4
K_LABEL = 10
M_NOMINATE = 10
F_GRID = (0.2, 0.4, 0.6, 0.8)
K_GRID = (3, 5)
N_GRID = (60, 100)
ARMS = ("s1-thresh", "meta-slot", "meta-day")
OFFSETS = [o for o in range(-50, 51, 5) if o]


# ── models ───────────────────────────────────────────────────────────────
def hgb(leaf: int, iters: int = 200):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_depth=3, max_iter=iters, learning_rate=0.05, min_samples_leaf=leaf,
        l2_regularization=1.0, random_state=0)


def fit_s1(tr: pd.DataFrame, cols: list[str], excl_unb: bool = False):
    d = tr[~tr.unb.astype(bool)] if excl_unb else tr
    return hgb(100).fit(d[cols], d.y.astype(int))


def oof_s1(tr: pd.DataFrame, cols: list[str], n_blocks: int = 3) -> pd.Series:
    """Stage-1 scores on inner-train that stage 1 never saw: time blocks with a
    purge gap on both sides, so stage 2 is trained on honest confidence."""
    days = tr.index.get_level_values(0).unique().sort_values()
    edges = np.linspace(0, len(days), n_blocks + 1).astype(int)
    out = pd.Series(np.nan, index=tr.index)
    for b in range(n_blocks):
        lo, hi = edges[b], edges[b + 1]
        held = days[lo:hi]
        keep = days[(days < days[max(lo - PURGE, 0)]) |
                    (days > days[min(hi + PURGE, len(days)) - 1])]
        d_tr = tr.loc[tr.index.get_level_values(0).isin(keep)]
        d_te = tr.loc[tr.index.get_level_values(0).isin(held)]
        m = fit_s1(d_tr, cols)
        out.loc[d_te.index] = m.predict_proba(d_te[cols])[:, 1]
    return out


def nominate(d: pd.DataFrame, p1: pd.Series, m: int) -> pd.DataFrame:
    """Daily top-m buyable names by stage-1 score, with the stage-2 feature set."""
    s = p1.where(~d.unb.astype(bool).to_numpy())
    r = s.groupby(level=0).rank(ascending=False, method="first")
    nom = d[r.le(m)].copy()
    nom["p1"] = s[r.le(m)]
    nom["p1_rank"] = r[r.le(m)]
    nxt = nom.groupby(level=0).p1.shift(-1)
    nom["p1_gap"] = (nom.p1 - nxt).fillna(0.0)
    nom["p1_daymean"] = nom.groupby(level=0).p1.transform("mean")
    nom["p1_daytop"] = nom.groupby(level=0).p1.transform("max")
    nom["y2"] = (nom.v > 0).astype(int)
    return nom


S2_EXTRA = ["p1", "p1_rank", "p1_gap", "p1_daymean", "p1_daytop"]


# ── the holding simulator ────────────────────────────────────────────────
def simulate(nom: pd.DataFrame, act: pd.Series, k: int, Vw: pd.DataFrame,
             Ww: pd.DataFrame, cost: float = C) -> tuple[pd.Series, float]:
    """k slots. Each day the top-k nominees by p1 are candidates. A candidate
    already held is kept (no trade, no cost). A candidate not held is bought
    only if act[candidate]; it replaces a held name that is not a candidate
    (lowest p1 first), paying the round trip. Slots whose held name has no data
    today are forced to rotate. Returns the daily portfolio return series and
    the realised rotation share (rotations / slot-days)."""
    days = Vw.index
    Vn, Wn = Vw.to_numpy(), Ww.to_numpy()
    col = {s: i for i, s in enumerate(Vw.columns)}
    by_day = {d: g for d, g in nom.groupby(level=0, sort=False)}
    act_by_day = {d: g for d, g in act.groupby(level=0, sort=False)}
    held: list[int] = []
    out = np.zeros(len(days))
    n_rot = 0
    for i, d in enumerate(days):
        g = by_day.get(d)
        if g is None:
            out[i] = np.nan
            continue
        cand = [col[s] for s in g.index.get_level_values(1)[:k]]
        a = act_by_day[d].to_numpy()[:k]
        ok_hold = [h for h in held if not (np.isnan(Vn[i, h]) or np.isnan(Wn[i, h]))]
        forced = len(held) - len(ok_hold)
        keep = [h for h in ok_hold if h in cand]
        free = [h for h in ok_hold if h not in cand]      # replaceable, in p1 order
        new = [c for c, do in zip(cand, a) if c not in ok_hold and do]
        n_slots = k - len(keep)
        rot = new[:n_slots]
        # slots we must fill (forced) but no active candidate: take next candidate
        if forced or len(keep) + len(free) + len(rot) < k:
            need = k - len(keep) - len(free) - len(rot)
            pool = [c for c in cand if c not in keep and c not in rot]
            rot += pool[:max(need, 0)]
        free = free[:k - len(keep) - len(rot)]
        r = [(1 + Wn[i, h]) * (1 + Vn[i, h]) - 1 for h in keep + free]
        r += [Vn[i, c] - cost for c in rot]
        out[i] = float(np.nanmean(r)) if r else np.nan
        n_rot += len(rot)
        held = keep + free + rot
    return pd.Series(out, index=days), n_rot / max(k * len(days), 1)


def full_rotation(nom: pd.DataFrame, k: int, Vw: pd.DataFrame) -> pd.Series:
    """Phase 0 accounting: buy the top-k every day, pay the round trip on all."""
    top = nom[nom.p1_rank.le(k)]
    return top.v.groupby(level=0).mean().reindex(Vw.index) - C


def ann(r: pd.Series) -> float:
    return float(r.dropna().mean() * ANN * 100)


def bench_0050(Vw: pd.DataFrame) -> float:
    return ann(Vw["0050"]) if "0050" in Vw.columns else float("nan")


def act_from(arm: str, nom: pd.DataFrame, score: pd.Series, f: float) -> pd.Series:
    """Calibrate tau on the given rows so that a share f of decisions abstain."""
    if f <= 0:
        return pd.Series(True, index=nom.index)
    if arm == "meta-day":
        dm = score.groupby(level=0).transform("mean")
        tau = float(np.quantile(dm.groupby(level=0).first(), f))
        return dm.ge(tau)
    tau = float(np.quantile(score, f))
    return score.ge(tau)


def roll_days(score: pd.Series, o: int) -> pd.Series:
    """Circularly roll a nominee score by o DAYS, preserving within-day rank position."""
    tab = score.to_frame("s").assign(pos=score.groupby(level=0).cumcount()).reset_index()
    wide = tab.pivot(index="date", columns="pos", values="s")
    rolled = pd.DataFrame(np.roll(wide.to_numpy(), o, axis=0), index=wide.index,
                          columns=wide.columns)
    back = rolled.stack().rename("s").reset_index()
    tab = tab.drop(columns="s").merge(back, on=["date", "pos"], how="left")
    return pd.Series(tab.s.to_numpy(), index=score.index)


# ── data ─────────────────────────────────────────────────────────────────
def load_all(exec_pkl: str, start: str, cache: str | None,
             pool_def: str = "legacy") -> dict:
    if cache and os.path.exists(cache):
        return pd.read_pickle(cache)
    from tools.tw_xsec.build_exec import to_panels
    from tools.tw_xsec.common import get_engine, load_daily_panels, pool_mask
    from tools.tw_xsec.g0_census import align
    from tools.tw_xsec.g1_baselines import flags
    p = load_daily_panels(start, engine=get_engine())
    p, ex = align(p, to_panels(pd.read_pickle(exec_pkl)))
    unb = flags(p, ex)["unbuyable"]
    ok = pool_mask(p, ex, pool_def, fixes=LEGACY_POOL)
    W_all = (ex["vwpc"] / ex["vw15"] - 1.0).where(ok)      # intraday leg, any name
    # The 0050 columns of V / W are the BENCHMARK legs (bench_0050, section_c
    # 0050 24h, the hedge overlay). They must not inherit the pool mask: under
    # the §5.8 completeness rule 0050 drops out of the pool for 20 days after
    # every bar gap (40 DEV days), which silently changed the benchmark day set
    # (fold-1 0050 24h +10.5 -> -16.8). Pool membership of 0050 (the long frame)
    # is still governed by the mask; only the wide benchmark legs are raw.
    V_raw = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0
    W_raw = ex["vwpc"] / ex["vw15"] - 1.0
    out = {"pool_def": pool_def}
    for N in N_GRID:
        V, G, M, f = build(p, ex, N, pool_def)
        keep = M.sum(axis=1).ge(20) & V.notna().any(axis=1)
        dev = dev_index(V.index[keep])
        Vd = V.loc[dev].copy()
        Wd = W_all.reindex(index=dev, columns=V.columns).copy()
        if "0050" in Vd.columns:
            Vd["0050"] = V_raw["0050"].reindex(dev)
            Wd["0050"] = W_raw["0050"].reindex(dev)
        out[N] = {"dev": dev, "cols": list(f),
                  "V": Vd, "W": Wd,
                  "long": stack(V, G, M, f, dev, N, K_LABEL, "window", unb)}
    if cache:
        pd.to_pickle(out, cache)
    return out


def sub(long: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    return long.loc[long.index.get_level_values(0).isin(days)]


# ── section A ────────────────────────────────────────────────────────────
def section_a(data: dict) -> None:
    print("\n=== A. reconciliation of hit@1 0.394 (unfiltered, median) vs 0.251 "
          "(filtered, pooled)  [window K=10 N=100] ===")
    d = data[100]
    F = folds(len(d["dev"]))
    rows = []
    for fd in F:
        tr = sub(d["long"], d["dev"][fd.inner_train])
        iv = sub(d["long"], d["dev"][fd.inner_val])
        m = fit_s1(tr, d["cols"])
        s = pd.Series(m.predict_proba(iv[d["cols"]])[:, 1], index=iv.index)
        unb = iv.unb.astype(bool)
        y = iv.y.astype(bool)
        r_all = s.groupby(level=0).rank(ascending=False, method="first")
        r_buy = s.where(~unb.to_numpy()).groupby(level=0).rank(ascending=False,
                                                              method="first")
        t_all, t_buy = r_all.eq(1), r_buy.eq(1)
        rows.append(dict(
            k=fd.k, days=len(iv.index.get_level_values(0).unique()),
            hit_all=float(y[t_all].mean()), hit_buy=float(y[t_buy].mean()),
            n_all=int(t_all.sum()), n_buy=int(t_buy.sum()),
            top1_unb=float(unb[t_all].mean()), pool_unb=float(unb.mean()),
            true10_unb=float(unb[y].mean()),
            hit_given_unb=float(y[t_all & unb].mean()) if (t_all & unb).any() else np.nan,
            hit_given_buy=float(y[t_all & ~unb].mean()),
            v_top1_unb=float(iv.v[t_all & unb].mean() * 1e4) if (t_all & unb).any() else np.nan,
            v_top1_buy=float(iv.v[t_all & ~unb].mean() * 1e4),
            hit_all_n=int((t_all & y).sum()), hit_buy_n=int((t_buy & y).sum())))
    t = pd.DataFrame(rows)
    print(f"   {'fold':>4s} {'days':>5s} | {'hit@1 all':>9s} {'hit@1 buy':>9s} | "
          f"{'top1 unb%':>9s} {'pool unb%':>9s} {'true10 unb%':>11s} | "
          f"{'hit|unb':>7s} {'hit|buy':>7s} | {'V top1 unb':>10s} {'V top1 buy':>10s}")
    for _, r in t.iterrows():
        print(f"   {int(r.k):4d} {int(r.days):5d} | {r.hit_all:9.3f} {r.hit_buy:9.3f} | "
              f"{100*r.top1_unb:8.1f}% {100*r.pool_unb:8.1f}% {100*r.true10_unb:10.1f}% | "
              f"{r.hit_given_unb:7.3f} {r.hit_given_buy:7.3f} | "
              f"{r.v_top1_unb:+10.1f} {r.v_top1_buy:+10.1f}")
    pooled_all = t.hit_all_n.sum() / t.n_all.sum()
    pooled_buy = t.hit_buy_n.sum() / t.n_buy.sum()
    print("\n   2x2 (rows = aggregation, cols = filter):")
    print(f"   {'':14s} {'unfiltered':>11s} {'buyable':>9s}")
    print(f"   {'median folds':14s} {t.hit_all.median():11.3f} {t.hit_buy.median():9.3f}")
    print(f"   {'pooled':14s} {pooled_all:11.3f} {pooled_buy:9.3f}")
    g_filter = pooled_all - pooled_buy
    g_agg = abs(t.hit_all.median() - pooled_all)
    print(f"\n   filter factor (pooled unfiltered - pooled buyable) = {g_filter:+.3f}")
    print(f"   aggregation factor |median - pooled| (unfiltered)  = {g_agg:.3f}")
    verdict = g_filter > g_agg
    print(f"   pre-registered rule: filter factor > aggregation factor -> "
          f"{'YES: the model prefers names it cannot buy (abstention rule #1)' if verdict else 'NO'}")
    print(f"   model top-1 is unbuyable {100*t.top1_unb.mean():.1f}% of days vs pool base "
          f"rate {100*t.pool_unb.mean():.2f}%  ({t.top1_unb.mean()/t.pool_unb.mean():.0f}x); "
          f"true top-10 is unbuyable {100*t.true10_unb.mean():.1f}%")
    print(f"   hit@1 | top-1 unbuyable = {t.hit_given_unb.mean():.3f}   "
          f"hit@1 | top-1 buyable = {t.hit_given_buy.mean():.3f}")
    return verdict


# ── section B ────────────────────────────────────────────────────────────
def section_b(data: dict, seed: int, draws: int) -> None:
    print("\n=== B. meta-label abstention layer (inner-val only) ===")
    rng = np.random.default_rng(seed)
    # per (N, fold): stage-1 fits, nominations, stage-2 fits
    prep = {}
    for N in N_GRID:
        d = data[N]
        F = folds(len(d["dev"]))
        for fd in F:
            tr = sub(d["long"], d["dev"][fd.inner_train])
            iv = sub(d["long"], d["dev"][fd.inner_val])
            cols = d["cols"]
            m1 = fit_s1(tr, cols)
            p1_iv = pd.Series(m1.predict_proba(iv[cols])[:, 1], index=iv.index)
            p1_oof = oof_s1(tr, cols)
            good = p1_oof.notna()
            nom_tr = nominate(tr[good], p1_oof[good], M_NOMINATE)
            nom_iv = nominate(iv, p1_iv, M_NOMINATE)
            c2 = cols + S2_EXTRA
            m2 = hgb(50, 150).fit(nom_tr[c2], nom_tr.y2)
            p2 = pd.Series(m2.predict_proba(nom_iv[c2])[:, 1], index=nom_iv.index)
            # junk arm: stage-2 features are noise of the same width
            Xj_tr = pd.DataFrame(rng.standard_normal((len(nom_tr), len(c2))), index=nom_tr.index)
            Xj_iv = pd.DataFrame(rng.standard_normal((len(nom_iv), len(c2))), index=nom_iv.index)
            pj = pd.Series(hgb(50, 150).fit(Xj_tr, nom_tr.y2).predict_proba(Xj_iv)[:, 1],
                           index=nom_iv.index)
            # label-side ablation: stage 1 trained without unbuyable rows
            m1x = fit_s1(tr, cols, excl_unb=True)
            p1x_iv = pd.Series(m1x.predict_proba(iv[cols])[:, 1], index=iv.index)
            Vw = d["V"].loc[d["dev"][fd.inner_val]]
            Ww = d["W"].loc[d["dev"][fd.inner_val]]
            from sklearn.metrics import roc_auc_score
            prep[(N, fd.k)] = dict(nom=nom_iv, p2=p2, pj=pj, Vw=Vw, Ww=Ww, iv=iv,
                                   p1x=p1x_iv, p1=p1_iv,
                                   auc2=roc_auc_score(nom_iv.y2, p2),
                                   auc2j=roc_auc_score(nom_iv.y2, pj),
                                   auc2_p1=roc_auc_score(nom_iv.y2, nom_iv.p1),
                                   base_y2=float(nom_iv.y2.mean()),
                                   bench=bench_0050(Vw))
    print("\n   stage-2 diagnostics on inner-val nominees (top-10 by p1):")
    print(f"   {'N':>4s} {'fold':>4s} | {'P(V>0)':>7s} | {'AUC p2':>7s} {'AUC junk':>8s} "
          f"{'AUC p1->y2':>10s} | {'0050 same-window ann':>20s}")
    for (N, k), q in prep.items():
        print(f"   {N:4d} {k:4d} | {q['base_y2']:7.3f} | {q['auc2']:7.4f} {q['auc2j']:8.4f} "
              f"{q['auc2_p1']:10.4f} | {q['bench']:+19.1f}%")

    # baselines: full rotation (Phase 0 accounting) and f=0 in the holding sim
    print("\n   baselines, median over folds (ann %, @58.5):")
    print(f"   {'N':>4s} {'k':>3s} | {'full-rot':>9s} {'f=0 hold-sim':>12s} "
          f"{'s1 excl-unb f=0':>15s} | {'0050':>7s}")
    base = {}
    for N in N_GRID:
        for k in K_GRID:
            fr, h0, hx, bb = [], [], [], []
            for fd in range(1, 5):
                q = prep[(N, fd)]
                fr.append(ann(full_rotation(q["nom"], k, q["Vw"])))
                r0, _ = simulate(q["nom"], pd.Series(True, index=q["nom"].index), k,
                                 q["Vw"], q["Ww"])
                h0.append(ann(r0))
                nx = nominate(q["iv"], q["p1x"], M_NOMINATE)
                rx, _ = simulate(nx, pd.Series(True, index=nx.index), k, q["Vw"], q["Ww"])
                hx.append(ann(rx))
                bb.append(q["bench"])
            base[(N, k)] = dict(full=fr, hold0=h0, exclunb=hx, bench=bb)
            print(f"   {N:4d} {k:3d} | {np.median(fr):+8.1f}% {np.median(h0):+11.1f}% "
                  f"{np.median(hx):+14.1f}% | {np.median(bb):+6.1f}%")

    # the grid
    print("\n   abstention grid, inner-val ann % per fold (median | Q1), realised "
          "rotation share, same-f random null (mean / p95):")
    print(f"   {'arm':10s} {'N':>4s} {'k':>2s} {'f':>4s} | " +
          " ".join(f"{'f'+str(i):>7s}" for i in (1, 2, 3, 4)) +
          f" | {'median':>7s} {'Q1':>7s} | {'rot':>5s} | {'rnd mean':>8s} {'rnd p95':>8s} | "
          f"{'vs rnd p95':>10s}")
    grid, junk_grid, rnd_cache = {}, {}, {}
    for arm in ARMS:
        for N in N_GRID:
            for k in K_GRID:
                for f in F_GRID:
                    vals, rots, jv = [], [], []
                    for fd in range(1, 5):
                        q = prep[(N, fd)]
                        sc = q["nom"].p1 if arm == "s1-thresh" else q["p2"]
                        a = act_from(arm, q["nom"], sc, f)
                        r, rot = simulate(q["nom"], a, k, q["Vw"], q["Ww"])
                        vals.append(ann(r)); rots.append(rot)
                        if arm != "s1-thresh":
                            aj = act_from(arm, q["nom"], q["pj"], f)
                            rj, _ = simulate(q["nom"], aj, k, q["Vw"], q["Ww"])
                            jv.append(ann(rj))
                        key = (arm == "meta-day", N, k, f, fd)
                        if key not in rnd_cache:
                            acc = []
                            for _ in range(draws):
                                if arm == "meta-day":
                                    dd = q["nom"].index.get_level_values(0)
                                    ud = dd.unique()
                                    on = pd.Series(rng.random(len(ud)) >= f, index=ud)
                                    ar = pd.Series(on.reindex(dd).to_numpy(), index=q["nom"].index)
                                else:
                                    ar = pd.Series(rng.random(len(q["nom"])) >= f,
                                                   index=q["nom"].index)
                                rr, _ = simulate(q["nom"], ar, k, q["Vw"], q["Ww"])
                                acc.append(ann(rr))
                            rnd_cache[key] = np.array(acc)
                    rnd_med = np.median([rnd_cache[(arm == "meta-day", N, k, f, fd)].mean()
                                         for fd in range(1, 5)])
                    rnd_p95 = np.median([np.percentile(rnd_cache[(arm == "meta-day", N, k, f, fd)], 95)
                                         for fd in range(1, 5)])
                    grid[(arm, N, k, f)] = dict(vals=vals, rot=float(np.mean(rots)),
                                                rnd=rnd_med, rnd_p95=rnd_p95)
                    if jv:
                        junk_grid[(arm, N, k, f)] = jv
                    print(f"   {arm:10s} {N:4d} {k:2d} {f:4.1f} | " +
                          " ".join(f"{x:+7.1f}" for x in vals) +
                          f" | {np.median(vals):+7.1f} {np.percentile(vals, 25):+7.1f} | "
                          f"{np.mean(rots):5.2f} | {rnd_med:+8.1f} {rnd_p95:+8.1f} | "
                          f"{np.median(vals)-rnd_p95:+10.1f}")

    # selection (argmax median inner-val), symmetric junk selection, positive control
    win = max(grid, key=lambda z: float(np.median(grid[z]["vals"])))
    wv = np.array(grid[win]["vals"])
    arm, N, k, f = win
    bench = float(np.median(base[(N, k)]["bench"]))
    print(f"\n   INNER-VAL WINNER: arm={arm} N={N} k={k} f={f}  median={np.median(wv):+.1f}%  "
          f"Q1={np.percentile(wv, 25):+.1f}%  rot={grid[win]['rot']:.2f}")
    print(f"   vs no-abstain (hold-sim f=0) median {np.median(base[(N, k)]['hold0']):+.1f}%   "
          f"vs full-rotation {np.median(base[(N, k)]['full']):+.1f}%")
    print(f"   vs same-f random: mean {grid[win]['rnd']:+.1f}%  p95 {grid[win]['rnd_p95']:+.1f}%")
    print(f"   vs 0050 same window (median folds) {bench:+.1f}%")
    # roll null for the winner
    nl = []
    for fd in range(1, 5):
        q = prep[(N, fd)]
        sc = q["nom"].p1 if arm == "s1-thresh" else q["p2"]
        for o in OFFSETS:
            a = act_from(arm, q["nom"], roll_days(sc, o), f)
            r, _ = simulate(q["nom"], a, k, q["Vw"], q["Ww"])
            nl.append(ann(r))
    print(f"   roll null (pooled {len(nl)} readings): p95 {np.percentile(nl, 95):+.1f}%  "
          f"median {np.median(nl):+.1f}%")
    jw = max(junk_grid, key=lambda z: float(np.median(junk_grid[z])))
    print(f"   JUNK arm through the same selection: best={jw} median "
          f"{np.median(junk_grid[jw]):+.1f}%  Q1 {np.percentile(junk_grid[jw], 25):+.1f}%  "
          f"(its same-f random mean {grid[jw]['rnd']:+.1f}%)")
    # positive control: p2 = 1{V>0} + noise at AUC ~0.65, meta-slot, N=100 k=5
    sigma = 1.0 / (math.sqrt(2) * 0.385)
    pcs = {}
    for f_pc in (0.4, 0.6):
        pc = []
        for fd in range(1, 5):
            q = prep[(100, fd)]
            s = pd.Series(q["nom"].y2.to_numpy() + sigma * rng.standard_normal(len(q["nom"])),
                          index=q["nom"].index)
            a = act_from("meta-slot", q["nom"], s, f_pc)
            r, _ = simulate(q["nom"], a, 5, q["Vw"], q["Ww"])
            pc.append(ann(r))
        pcs[f_pc] = pc
    print("   POSITIVE CONTROL (p2 = 1{V>0}+noise, AUC~0.65, meta-slot N=100 k=5): "
          + "  ".join(f"f={fp}: median {np.median(v):+.1f}% Q1 {np.percentile(v, 25):+.1f}%"
                      for fp, v in pcs.items()))
    g1 = np.median(wv) > bench
    g2 = np.median(wv) > grid[win]["rnd_p95"]
    g3 = np.percentile(wv, 25) > 0
    print(f"\n   PROMOTION (spend the test faces?)  > 0050: {'PASS' if g1 else 'FAIL'}   "
          f"> same-f random p95: {'PASS' if g2 else 'FAIL'}   Q1>0: {'PASS' if g3 else 'FAIL'}"
          f"   -> {'SPEND' if (g1 and g2 and g3) else 'DO NOT SPEND'}")
    print("\n   FROZEN + 4 TEST faces untouched.")


# ── section C: exposure audit of the holding accounting ─────────────────
def section_c(data: dict, seed: int, draws: int) -> None:
    """The moment a slot is held instead of rotated, its exposure is 24h, not
    overnight. The pre-registered benchmark (0050 on the overnight window) is
    then the wrong yardstick. This section puts the f=0 holding simulator next
    to every 24h yardstick available in the same inner-val windows, and splits
    its return into the intraday leg it now carries and the overnight leg."""
    print("\n=== C. exposure audit: what does the holding accounting actually hold? ===")
    rng = np.random.default_rng(seed)
    print(f"   {'N':>4s} {'k':>2s} {'fold':>4s} | {'full-rot':>8s} {'hold f=0':>8s} {'rot':>5s} "
          f"{'W-leg':>7s} {'V-leg':>7s} | {'never-rot':>9s} {'rnd f=.5':>8s} | "
          f"{'0050 o/n':>8s} {'0050 24h':>8s} {'pool EW 24h':>11s} {'pool o/n':>8s}")
    rows = []
    for N in N_GRID:
        d = data[N]
        F = folds(len(d["dev"]))
        for fd in F:
            tr = sub(d["long"], d["dev"][fd.inner_train])
            iv = sub(d["long"], d["dev"][fd.inner_val])
            m1 = fit_s1(tr, d["cols"])
            p1 = pd.Series(m1.predict_proba(iv[d["cols"]])[:, 1], index=iv.index)
            nom = nominate(iv, p1, M_NOMINATE)
            Vw = d["V"].loc[d["dev"][fd.inner_val]]
            Ww = d["W"].loc[d["dev"][fd.inner_val]]
            pool = iv.v.groupby(level=0).mean().reindex(Vw.index)
            Wp = Ww.where(Vw.notna())
            # pool-EW 24h: every pool name held through the day, daily rebalanced, no cost
            mask = iv.v.unstack().reindex(index=Vw.index, columns=Vw.columns).notna()
            pool24 = ((1 + Wp) * (1 + Vw) - 1).where(mask).mean(axis=1)
            b_on = bench_0050(Vw)
            b24 = ann(((1 + Ww["0050"]) * (1 + Vw["0050"]) - 1)) if "0050" in Vw.columns else np.nan
            for k in K_GRID:
                r0, rot = simulate(nom, pd.Series(True, index=nom.index), k, Vw, Ww)
                # leg split: rerun with W zeroed / V zeroed
                rW, _ = simulate(nom, pd.Series(True, index=nom.index), k, Vw * 0.0, Ww)
                rV, _ = simulate(nom, pd.Series(True, index=nom.index), k, Vw, Ww * 0.0)
                never = simulate(nom, pd.Series(False, index=nom.index), k, Vw, Ww)[0]
                rnd = [ann(simulate(nom, pd.Series(rng.random(len(nom)) >= 0.5, index=nom.index),
                                    k, Vw, Ww)[0]) for _ in range(draws)]
                row = dict(N=N, k=k, fold=fd.k, full=ann(full_rotation(nom, k, Vw)),
                           hold0=ann(r0), rot=rot, wleg=ann(rW) + C * ANN * 100 * rot,
                           vleg=ann(rV), never=ann(never), rnd=float(np.mean(rnd)),
                           b_on=b_on, b24=b24, pool24=ann(pool24), pool_on=ann(pool))
                rows.append(row)
                print(f"   {N:4d} {k:2d} {fd.k:4d} | {row['full']:+8.1f} {row['hold0']:+8.1f} "
                      f"{rot:5.2f} {row['wleg']:+7.1f} {row['vleg']:+7.1f} | {row['never']:+9.1f} "
                      f"{row['rnd']:+8.1f} | {b_on:+8.1f} {b24:+8.1f} {row['pool24']:+11.1f} "
                      f"{row['pool_on']:+8.1f}")
    t = pd.DataFrame(rows)
    print("\n   medians over folds:")
    for (N, k), g in t.groupby(["N", "k"]):
        print(f"   N={N:3d} k={k} | full-rot {g.full.median():+6.1f}  hold f=0 {g.hold0.median():+6.1f} "
              f"(Q1 {g.hold0.quantile(.25):+6.1f}, wins vs 0050-24h {(g.hold0 > g.b24).sum()}/4, "
              f"vs pool-EW-24h {(g.hold0 > g.pool24).sum()}/4, vs never-rot {(g.hold0 > g.never).sum()}/4) | "
              f"never-rot {g.never.median():+6.1f}  rnd f=.5 {g.rnd.median():+6.1f} | "
              f"0050 o/n {g.b_on.median():+6.1f}  0050 24h {g.b24.median():+6.1f}  "
              f"pool EW 24h {g.pool24.median():+6.1f}  pool o/n {g.pool_on.median():+6.1f}")
    print("\n   leg split (hold f=0, median over folds): W-leg = return the held slots earn "
          "intraday (cost added back so the two legs sum to hold f=0 + cost):")
    for (N, k), g in t.groupby(["N", "k"]):
        print(f"   N={N:3d} k={k} | W-leg {g.wleg.median():+6.1f}  V-leg {g.vleg.median():+6.1f}  "
              f"cost {-(C * ANN * 100 * g.rot).median():+6.1f}  rotation share {g.rot.median():.2f}")


# ── section D: the selector's own null under the holding accounting ─────
def sticky_random_nom(iv: pd.DataFrame, k: int, m: int, persist: float, rng) -> pd.DataFrame:
    """A nominator that knows nothing but has the SAME persistence as the model:
    each day, each of the m nomination slots keeps yesterday's name with
    probability `persist` (if it is still a buyable pool name today), otherwise
    draws a fresh buyable pool name at random. Fed to the holding simulator this
    is the same-k random-selection null (design §5.2.7) with matched turnover,
    so cost savings from persistence are not credited to the selector."""
    buy = iv[~iv.unb.astype(bool)]
    by_day = {d: g.index.get_level_values(1).to_numpy() for d, g in buy.groupby(level=0, sort=False)}
    days = list(by_day)
    prev: list = []
    rows = []
    for d in days:
        pool = by_day[d]
        pset = set(pool)
        new = []
        for j in range(m):
            keep = j < len(prev) and prev[j] in pset and rng.random() < persist
            if keep:
                new.append(prev[j])
            else:
                cand = [c for c in pool if c not in new]
                new.append(cand[rng.integers(len(cand))] if cand else pool[0])
        prev = new
        for j, sname in enumerate(new):
            rows.append((d, sname, m - j))
    nom = pd.DataFrame(rows, columns=["date", "sym", "p1"]).set_index(["date", "sym"])
    nom["p1_rank"] = m + 1 - nom.p1
    return nom.join(iv[["v"]], how="left")


def section_d(data: dict, seed: int, draws: int) -> None:
    print("\n=== D. hold f=0 vs same-k random selection with MATCHED persistence (inner-val) ===")
    rng = np.random.default_rng(seed)
    print(f"   {'N':>4s} {'k':>2s} {'fold':>4s} | {'hold f=0':>8s} {'rot':>5s} | "
          f"{'sticky-rnd mean':>15s} {'p95':>7s} {'persist':>7s} | {'roll p95':>8s} {'roll med':>8s}")
    rows = []
    for N in N_GRID:
        d = data[N]
        F = folds(len(d["dev"]))
        for fd in F:
            tr = sub(d["long"], d["dev"][fd.inner_train])
            iv = sub(d["long"], d["dev"][fd.inner_val])
            m1 = fit_s1(tr, d["cols"])
            p1 = pd.Series(m1.predict_proba(iv[d["cols"]])[:, 1], index=iv.index)
            nom = nominate(iv, p1, M_NOMINATE)
            Vw = d["V"].loc[d["dev"][fd.inner_val]]
            Ww = d["W"].loc[d["dev"][fd.inner_val]]
            for k in K_GRID:
                r0, rot = simulate(nom, pd.Series(True, index=nom.index), k, Vw, Ww)
                persist = 1.0 - rot
                rnd = []
                for _ in range(draws):
                    nr = sticky_random_nom(iv, k, k, persist, rng)
                    rnd.append(ann(simulate(nr, pd.Series(True, index=nr.index), k, Vw, Ww)[0]))
                # roll null: roll the stage-1 score by o days (names re-ranked by a
                # score from another day), same accounting
                rl = []
                for o in OFFSETS:
                    pr = roll_days(p1, o)
                    nr = nominate(iv, pr, M_NOMINATE)
                    rl.append(ann(simulate(nr, pd.Series(True, index=nr.index), k, Vw, Ww)[0]))
                row = dict(N=N, k=k, fold=fd.k, hold0=ann(r0), rot=rot, rnd=float(np.mean(rnd)),
                           rnd95=float(np.percentile(rnd, 95)), persist=persist,
                           roll95=float(np.percentile(rl, 95)), rollmed=float(np.median(rl)))
                rows.append(row)
                print(f"   {N:4d} {k:2d} {fd.k:4d} | {row['hold0']:+8.1f} {rot:5.2f} | "
                      f"{row['rnd']:+15.1f} {row['rnd95']:+7.1f} {persist:7.2f} | "
                      f"{row['roll95']:+8.1f} {row['rollmed']:+8.1f}")
    t = pd.DataFrame(rows)
    print("\n   medians over folds:")
    for (N, k), g in t.groupby(["N", "k"]):
        print(f"   N={N:3d} k={k} | hold f=0 {g.hold0.median():+6.1f} (Q1 {g.hold0.quantile(.25):+6.1f}) | "
              f"sticky-rnd mean {g.rnd.median():+6.1f} p95 {g.rnd95.median():+6.1f} "
              f"(folds > p95: {(g.hold0 > g.rnd95).sum()}/4) | roll p95 {g.roll95.median():+6.1f} "
              f"(folds > p95: {(g.hold0 > g.roll95).sum()}/4)")


# ── section E: the single, named spend of the four TEST faces (design §5.7) ─
def section_e(data: dict, seed: int, draws: int) -> None:
    from tools.tw_xsec.common import COST_TIERS
    N, k = 60, 5
    print("\n=== E. TEST faces -- single pre-registered read (design §5.7): "
          f"arm-3 nominator, window K=10, N={N}, k={k}, holding accounting f=0 ===")
    rng = np.random.default_rng(seed)
    d = data[N]
    F = folds(len(d["dev"]))
    rows = []
    print(f"   {'fold':>4s} {'test window':>23s} {'n_rot':>5s} | {'HOLD f=0':>8s} {'@47.1':>6s} {'@38.0':>6s} | "
          f"{'full-rot':>8s} {'never':>7s} | {'sticky mean':>11s} {'p95':>7s} | {'roll med':>8s} {'p95':>7s} | "
          f"{'0050 24h':>8s} {'0050 o/n':>8s} {'pool24':>7s}")
    for fd in F:
        tr = sub(d["long"], d["dev"][fd.inner_train])
        te = sub(d["long"], d["dev"][fd.test])
        m1 = fit_s1(tr, d["cols"])                        # the inner-val-validated model, no refit
        p1 = pd.Series(m1.predict_proba(te[d["cols"]])[:, 1], index=te.index)
        nom = nominate(te, p1, M_NOMINATE)
        Vw = d["V"].loc[d["dev"][fd.test]]
        Ww = d["W"].loc[d["dev"][fd.test]]
        always = pd.Series(True, index=nom.index)
        r0, rot = simulate(nom, always, k, Vw, Ww)
        r47, _ = simulate(nom, always, k, Vw, Ww, COST_TIERS["disc_60pct"] / 1e4)
        r38, _ = simulate(nom, always, k, Vw, Ww, COST_TIERS["disc_28pct"] / 1e4)
        never = simulate(nom, pd.Series(False, index=nom.index), k, Vw, Ww)[0]
        persist = 1.0 - rot
        rnd = []
        for _ in range(draws):
            nr = sticky_random_nom(te, k, k, persist, rng)
            rnd.append(ann(simulate(nr, pd.Series(True, index=nr.index), k, Vw, Ww)[0]))
        rl = []
        for o in OFFSETS:
            nr = nominate(te, roll_days(p1, o), M_NOMINATE)
            rl.append(ann(simulate(nr, pd.Series(True, index=nr.index), k, Vw, Ww)[0]))
        mask = te.v.unstack().reindex(index=Vw.index, columns=Vw.columns).notna()
        pool24 = ann(((1 + Ww.where(Vw.notna())) * (1 + Vw) - 1).where(mask).mean(axis=1))
        b24 = ann((1 + Ww["0050"]) * (1 + Vw["0050"]) - 1) if "0050" in Vw.columns else np.nan
        row = dict(fold=fd.k, a=Vw.index[0].date(), b=Vw.index[-1].date(),
                   n_rot=int(round(rot * k * len(Vw))), hold=ann(r0), hold47=ann(r47),
                   hold38=ann(r38), full=ann(full_rotation(nom, k, Vw)), never=ann(never),
                   rnd=float(np.mean(rnd)), rnd95=float(np.percentile(rnd, 95)),
                   rollmed=float(np.median(rl)), roll95=float(np.percentile(rl, 95)),
                   b24=b24, bon=bench_0050(Vw), pool24=pool24, rot=rot)
        rows.append(row)
        print(f"   {row['fold']:4d} {str(row['a'])}..{str(row['b'])} {row['n_rot']:5d} | "
              f"{row['hold']:+8.1f} {row['hold47']:+6.1f} {row['hold38']:+6.1f} | "
              f"{row['full']:+8.1f} {row['never']:+7.1f} | {row['rnd']:+11.1f} {row['rnd95']:+7.1f} | "
              f"{row['rollmed']:+8.1f} {row['roll95']:+7.1f} | {row['b24']:+8.1f} {row['bon']:+8.1f} "
              f"{row['pool24']:+7.1f}")
    t = pd.DataFrame(rows)
    med, q1 = t.hold.median(), t.hold.quantile(0.25)
    print(f"\n   HOLD f=0 @58.5: median {med:+.1f}%  Q1 {q1:+.1f}%  (per fold {' '.join(f'{x:+.1f}' for x in t.hold)})")
    print(f"   @47.1 median {t.hold47.median():+.1f}%   @38.0 median {t.hold38.median():+.1f}%")
    print(f"   full-rotation median {t.full.median():+.1f}%  never-rotate {t.never.median():+.1f}%  "
          f"sticky-random mean {t.rnd.median():+.1f}% / p95 {t.rnd95.median():+.1f}%  "
          f"roll med {t.rollmed.median():+.1f}% / p95 {t.roll95.median():+.1f}%")
    print(f"   0050 24h median {t.b24.median():+.1f}%  0050 o/n {t.bon.median():+.1f}%  pool EW 24h {t.pool24.median():+.1f}%")
    g1 = med > t.rnd95.median() and med > t.roll95.median()
    g2 = q1 > 0
    g3 = med > t.b24.median() and int((t.hold > t.b24).sum()) >= 3
    g4 = bool((t.n_rot >= 50).all())
    print(f"\n   GATE 1  median > sticky p95 AND > roll p95 : {'PASS' if g1 else 'FAIL'}  "
          f"(folds > sticky p95: {int((t.hold > t.rnd95).sum())}/4, > roll p95: {int((t.hold > t.roll95).sum())}/4)")
    print(f"   GATE 2  per-fold Q1 > 0                    : {'PASS' if g2 else 'FAIL'}")
    print(f"   GATE 3  median > 0050 24h AND wins >= 3/4  : {'PASS' if g3 else 'FAIL'}  "
          f"(wins {int((t.hold > t.b24).sum())}/4)")
    print(f"   GATE 4  n_rotations >= 50 every fold       : {'PASS' if g4 else 'FAIL'}")
    print(f"   -> {'RECORD' if (g1 and g2 and g3 and g4) else 'NOT RECORDED'}")
    print(f"   hold f=0 minus full-rotation per fold: {' '.join(f'{x:+.1f}' for x in (t.hold - t.full))}  "
          f"(P-TWX-23: >= +20pp in >= 3/4 folds -> {int(((t.hold - t.full) >= 20).sum())}/4)")
    print("\n   *** The four TEST faces of DEV are now SPENT for every arm-3 variant. FROZEN untouched. ***")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec", dest="exec_pkl", default="Datas/tw_xsec_exec.pkl")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--cache", default=None, help="pickle of the stacked frames")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--sections", default="AB")
    ap.add_argument("--pool-def", default="legacy", choices=("legacy", "aprime"),
                    help="legacy = Study A(408) pool; aprime = design §5.8")
    a = ap.parse_args()
    data = load_all(a.exec_pkl, a.start, a.cache, a.pool_def)
    print(f"pool_def={data.get('pool_def', 'legacy')}")
    for N in N_GRID:
        d = data[N]
        print(f"N={N}: DEV {len(d['dev'])} days {d['dev'][0].date()}..{d['dev'][-1].date()}  "
              f"rows={len(d['long'])}  features={len(d['cols'])}")
    if "A" in a.sections:
        section_a(data)
    if "B" in a.sections:
        section_b(data, a.seed, a.draws)
    if "C" in a.sections:
        section_c(data, a.seed, a.draws)
    if "D" in a.sections:
        section_d(data, a.seed, a.draws)
    if "E" in a.sections:
        section_e(data, a.seed, a.draws)


if __name__ == "__main__":
    main()
