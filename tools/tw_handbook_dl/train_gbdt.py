"""A-layer trainer: LightGBM x {tail q=2%, 3-class ±c, regression net, multi-task} + the
model-side control arms every variant must carry (design.md §4 / §5).

The trainer produces score panels only; all accounting lives in `panel.py`.

Protocol per fold (design §2.2 / §5):
    inner-train (minus hold-out names) -> fit with early stopping on inner-val (minus hold-out names)
    -> score inner-val (secondary face)
    TRAIN (minus hold-out names) -> refit with the inner-val best iteration -> score TEST (main face)
Control arms (same folds, same faces):
    fixed_epoch   200 trees, no early stopping
    shuffle       label permuted within day on inner-train (scored on inner-val; reported as IC)
    poscontrol    label synthesised from two feature columns (reported as IC vs its own label)
    junk          N draws of uniform random features with the same dimension
Model-side arms are evaluated on the inner-val face except fixed_epoch, which is refit on TRAIN
and read on TEST like the main arm (its purpose is to price the ES selection).

    from tools.tw_handbook_dl.train_gbdt import run_variant
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_handbook_dl.folds_hd import Grading, holdout_names  # noqa: E402
from tools.tw_handbook_dl.panel import FoldScores, daily_spearman  # noqa: E402

LGB_BASE = dict(n_estimators=600, learning_rate=0.05, num_leaves=31, max_depth=5, min_child_samples=200,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=-1, verbose=-1)
FIXED_TREES = 200
Q_TAIL = 0.02
HUBER_DELTA_BPS = 100.0


# ── labels ─────────────────────────────────────────────────────────────────
def tail_label(R: pd.DataFrame, ok: pd.DataFrame, q: float = Q_TAIL) -> pd.DataFrame:
    """W4 definition: pool-relative return >= day's (1-q) pool percentile."""
    Rp = R.where(ok)
    pct = Rp.sub(Rp.mean(axis=1), axis=0).rank(axis=1, pct=True)
    return pct.ge(1.0 - q).where(pct.notna())


def make_label(kind: str, R: pd.DataFrame, ok: pd.DataFrame, c_bps: float) -> pd.DataFrame:
    net = (R - c_bps / 1e4).where(ok)
    if kind == "tail":
        return tail_label(R, ok).astype(float)
    if kind == "cls":
        c = c_bps / 1e4
        lab = pd.DataFrame(1.0, index=R.index, columns=R.columns)
        return lab.mask(net > c, 2.0).mask(net < -c, 0.0).where(net.notna())
    if kind == "reg":
        return net * 1e4                                   # bps
    if kind == "sigma":
        return R.abs().where(ok) * 1e4
    raise ValueError(kind)


# ── stacking ───────────────────────────────────────────────────────────────
def stack(F: dict[str, pd.DataFrame], y: pd.DataFrame, days: pd.DatetimeIndex, names: list[str],
          drop_names: pd.Series | None = None) -> pd.DataFrame:
    cols = y.columns if drop_names is None else y.columns[~drop_names.reindex(y.columns).fillna(False).astype(bool).to_numpy()]

    def st(fr):
        z = fr.reindex(index=days, columns=cols).stack(future_stack=True)
        z.index.names = ["date", "sym"]
        return z
    X = pd.concat({n: st(F[n]) for n in names}, axis=1)
    X["y"] = st(y)
    X = X.dropna(subset=["y"])
    X = X[X[names].notna().mean(axis=1) >= 0.5]          # LightGBM handles NaN; drop rows that are mostly empty
    return X


# ── LightGBM ───────────────────────────────────────────────────────────────
def fit(kind: str, Xtr, ytr, Xva=None, yva=None, seed: int = 0, n_fixed: int | None = None):
    import lightgbm as lgb
    prm = dict(LGB_BASE, random_state=seed)
    if n_fixed is not None:
        prm["n_estimators"] = int(n_fixed)
    if kind == "tail":
        m, metric = lgb.LGBMClassifier(objective="binary", **prm), "average_precision"
    elif kind == "cls":
        m, metric = lgb.LGBMClassifier(objective="multiclass", num_class=3, class_weight="balanced", **prm), "multi_logloss"
    else:
        m, metric = lgb.LGBMRegressor(objective="huber", alpha=HUBER_DELTA_BPS, **prm), "l1"
    if n_fixed is None and Xva is not None:
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric=metric, callbacks=[lgb.early_stopping(50, verbose=False)])
        best = int(m.best_iteration_ or prm["n_estimators"])
    else:
        m.fit(Xtr, ytr)
        best = int(prm["n_estimators"])
    return m, best


def predict(kind: str, m, X: pd.DataFrame) -> np.ndarray:
    if kind == "tail":
        return m.predict_proba(X)[:, 1]
    if kind == "cls":
        return m.predict_proba(X)[:, 2]                      # P(net > +c)
    return m.predict(X)


def to_panel(vals: np.ndarray, rows: pd.DataFrame, days, columns) -> pd.DataFrame:
    return pd.Series(vals, index=rows.index).unstack("sym").reindex(index=days, columns=columns)


# ── one variant, all folds, all arms ───────────────────────────────────────
def run_variant(kind: str, F: dict[str, pd.DataFrame], names: list[str], R: pd.DataFrame, ok: pd.DataFrame,
                c_bps: float, G: Grading, seed: int = 0, n_junk: int = 20, use_holdout: bool = True,
                faces=("inner_val", "test"), verbose: bool = True, tail_for_prec: pd.DataFrame | None = None,
                progress=None, light: bool = False) -> dict:
    """Returns {'main': [FoldScores], 'fixed_epoch': [FoldScores], 'junk': [[FoldScores]],
    'scalars': {'shuffle_ic', 'poscontrol_ic'}, 'best_iter': [...], 'gain': Series}."""
    rng = np.random.default_rng(seed)
    y = make_label(kind, R, ok, c_bps)
    ytail = tail_for_prec if tail_for_prec is not None else (tail_label(R, ok) if kind == "tail" else None)
    ho = holdout_names(R.columns) if use_holdout else None
    cols = R.columns
    out = {"main": [], "fixed_epoch": [], "junk": [[] for _ in range(n_junk)], "best_iter": [], "gain": {}}
    sh_ic, pc_ic = [], []
    for f in G.folds:
        it, iv, tr, te = (G.days(f, x) for x in ("inner_train", "inner_val", "train", "test"))
        D_it, D_iv = stack(F, y, it, names, ho), stack(F, y, iv, names, ho)
        D_tr = stack(F, y, tr, names, ho)
        D_iv_all, D_te_all = stack(F, y, iv, names, None), stack(F, y, te, names, None)   # scoring: all names
        # main
        m, best = fit(kind, D_it[names], D_it["y"], D_iv[names], D_iv["y"], seed)
        s_iv = to_panel(predict(kind, m, D_iv_all[names]), D_iv_all, iv, cols)
        m2, _ = fit(kind, D_tr[names], D_tr["y"], seed=seed, n_fixed=best)
        s_te = to_panel(predict(kind, m2, D_te_all[names]), D_te_all, te, cols)
        out["main"].append(FoldScores(f.k, s_iv, s_te, ytail, best))
        out["best_iter"].append(best)
        for nm, g in zip(names, m2.booster_.feature_importance("gain")):
            out["gain"][nm] = out["gain"].get(nm, 0.0) + float(g)
        # fixed-epoch (ES pricing): same protocol, 200 trees, no ES
        mf, _ = fit(kind, D_it[names], D_it["y"], seed=seed, n_fixed=FIXED_TREES)
        mf2, _ = fit(kind, D_tr[names], D_tr["y"], seed=seed, n_fixed=FIXED_TREES)
        out["fixed_epoch"].append(FoldScores(f.k, to_panel(predict(kind, mf, D_iv_all[names]), D_iv_all, iv, cols),
                                             to_panel(predict(kind, mf2, D_te_all[names]), D_te_all, te, cols), ytail))
        if light:                                   # seeds 1..n: main + fixed_epoch only
            if verbose:
                print(f"    fold {f.k}: rows it {len(D_it):,} tr {len(D_tr):,} te {len(D_te_all):,} | best_iter {best} (light)", flush=True)
            continue
        # label shuffle within day (leak tripwire) -> IC on inner-val vs the TRUE net
        perm = lambda z: pd.Series(rng.permutation(z.to_numpy()), index=z.index)  # noqa: E731
        ysh = D_it["y"].groupby(level=0, group_keys=False).apply(perm)
        yshv = D_iv["y"].groupby(level=0, group_keys=False).apply(perm)
        msh, _ = fit(kind, D_it[names], ysh, D_iv[names], yshv, seed)
        ssh = to_panel(predict(kind, msh, D_iv_all[names]), D_iv_all, iv, cols)
        sh_ic.append(float(daily_spearman(ssh, (R - c_bps / 1e4).loc[iv], ok.loc[iv] & ssh.notna()).mean()))
        # positive control: synthetic label from two feature columns -> IC vs that label on inner-val
        c1, c2 = names[0], names[1]
        # columns are put on a common scale (within-day rank-pct) so the 0.10 noise term is comparable
        # whatever the raw units are (HD001 ran with raw units: poscontrol IC 0.39-0.48 instead of ~0.9)
        rk = lambda z: z.groupby(level=0).rank(pct=True).fillna(0.5)  # noqa: E731
        z_it = 0.6 * rk(D_it[c1]) + 0.4 * rk(D_it[c2]) + 0.10 * rng.normal(size=len(D_it))
        z_iv = 0.6 * rk(D_iv_all[c1]) + 0.4 * rk(D_iv_all[c2]) + 0.10 * rng.normal(size=len(D_iv_all))
        if kind == "tail":
            y_pc_it, y_pc_iv = z_it.groupby(level=0).rank(pct=True).ge(0.98).astype(float), z_iv.groupby(level=0).rank(pct=True).ge(0.98).astype(float)
        elif kind == "cls":
            r_it, r_iv = z_it.groupby(level=0).rank(pct=True), z_iv.groupby(level=0).rank(pct=True)
            y_pc_it, y_pc_iv = (r_it > 2 / 3).astype(float) + (r_it > 1 / 3).astype(float), (r_iv > 2 / 3).astype(float) + (r_iv > 1 / 3).astype(float)
        else:
            y_pc_it, y_pc_iv = z_it * 100.0, z_iv * 100.0
        mpc, _ = fit(kind, D_it[names], y_pc_it, seed=seed, n_fixed=FIXED_TREES)
        spc = to_panel(predict(kind, mpc, D_iv_all[names]), D_iv_all, iv, cols)
        zpan = to_panel(z_iv.to_numpy(), D_iv_all, iv, cols)
        pc_ic.append(float(daily_spearman(spc, zpan, ok.loc[iv] & spc.notna()).mean()))
        # junk: uniform random features of the same dimension
        for j in range(n_junk):
            Xj = pd.DataFrame(rng.random((len(D_it), len(names))), index=D_it.index, columns=names)
            Xjv = pd.DataFrame(rng.random((len(D_iv), len(names))), index=D_iv.index, columns=names)
            mj, bj = fit(kind, Xj, D_it["y"], Xjv, D_iv["y"], seed + j)
            Xjv_all = pd.DataFrame(rng.random((len(D_iv_all), len(names))), index=D_iv_all.index, columns=names)
            Xjte = pd.DataFrame(rng.random((len(D_te_all), len(names))), index=D_te_all.index, columns=names)
            # junk is a no-information null: the TEST face is scored with the inner-train model (no refit)
            out["junk"][j].append(FoldScores(f.k, to_panel(predict(kind, mj, Xjv_all), D_iv_all, iv, cols),
                                             to_panel(predict(kind, mj, Xjte), D_te_all, te, cols), ytail))
        if verbose:
            print(f"    fold {f.k}: rows it {len(D_it):,} tr {len(D_tr):,} te {len(D_te_all):,} | best_iter {best} | "
                  f"shuffle IC {sh_ic[-1]:+.4f} | poscontrol IC {pc_ic[-1]:+.3f}", flush=True)
        if progress:
            progress(f.k)
    out["scalars"] = ({"shuffle_ic": float(np.median(sh_ic)), "poscontrol_ic": float(np.median(pc_ic))} if sh_ic else {})
    tot = sum(out["gain"].values()) or 1.0
    out["gain"] = pd.Series({k: v / tot for k, v in out["gain"].items()}).sort_values(ascending=False)
    return out


def run_pseudo(kind: str, F: dict[str, pd.DataFrame], names: list[str], R: pd.DataFrame, ok: pd.DataFrame,
               c_bps: float, G: Grading, seed: int = 0, use_holdout: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Pseudo-test (design §2.2): train on the whole DEV minus its last 41 + 175 days, use those last 175
    days as the inner-val for early stopping / isotonic / theta, refit on all of DEV with the same tree
    count, and score 2025-01-02..2026-08-06 ONCE.  Returns (score_val, score_pseudo, val_days)."""
    from tools.tw_handbook_dl.folds_hd import PURGE
    from tools.tw_xsec.folds import INNER_VAL_LEN
    y = make_label(kind, R, ok, c_bps)
    ho = holdout_names(R.columns) if use_holdout else None
    cols = R.columns
    dev = G.dev
    va = dev[-INNER_VAL_LEN:]
    tr = dev[:-(INNER_VAL_LEN + PURGE)]
    D_tr, D_va = stack(F, y, tr, names, ho), stack(F, y, va, names, ho)
    D_va_all, D_ps = stack(F, y, va, names, None), stack(F, y, G.pseudo, names, None)
    D_all = stack(F, y, dev, names, ho)
    m, best = fit(kind, D_tr[names], D_tr["y"], D_va[names], D_va["y"], seed)
    s_va = to_panel(predict(kind, m, D_va_all[names]), D_va_all, va, cols)
    m2, _ = fit(kind, D_all[names], D_all["y"], seed=seed, n_fixed=best)
    s_ps = to_panel(predict(kind, m2, D_ps[names]), D_ps, G.pseudo, cols)
    return s_va, s_ps, va
