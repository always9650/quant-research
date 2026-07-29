"""BTC 1MIN estimation-layer class-imbalance probe: natural vs balanced IC/MI.

Question (user 2026-07-29): the 3-class label (-1/0/+1, cost deadband) is
heavily imbalanced (flat ~80-90% at short h). Does the *estimation layer* --
per-feature MI against the discrete label, and per-feature Spearman IC against
the continuous return -- under-rank features whose information lives in the
rare +-1 classes? This is distinct from the closed *training-layer* axis
(L-3C02/L-3C05: balanced sample_weight / oversampling on HGB = pure
calibration, zero information): here no model is fitted at all; we compare the
screening statistics themselves under natural vs uniform class priors.

Estimators, all from one quantile-binned contingency table per feature
(16 x 3, train slice of each frozen fold):

  mi_nat   plug-in MI, natural prior            I = sum_y p(y) KL(p(x|y)||p(x))
  mi_bal   plug-in MI, uniform prior (columns reweighted to 1/3 each)
  mi_p1    one-vs-rest binary MI, class +1, natural prior
  mi_m1    one-vs-rest binary MI, class -1, natural prior
  auc_p1/auc_m1   one-vs-rest AUC of the raw feature (rank-based readout,
           invariant to class prior -- the prevalence-free reference)
  ic_pool  Spearman(x, r_fwd) on all rows        (= ic_analyzer estimand)
  ic_act   Spearman(x, r_fwd) on active rows only (y != 0)
  ic_bal   class-weighted Spearman: Pearson on full-sample ranks with
           weights w_i = 1/(3 pi_{y_i})

Null: NULL_OFFSETS circular shifts of (y, r) within the train slice --
destroys alignment, preserves class marginal + label autocorrelation. Both
mi_nat and mi_bal get their OWN null band (balanced reweighting inflates the
noise floor via Kish n_eff -- comparing raw values across estimators without
matched nulls is invalid).

Positive controls (synthetic, appended per fold x h, rng frozen):
  CTRL_DIR  x = y + N(0,3)      -- direction-only info (lives in rare classes
                                    at h=1, majority classes at h=240)
  CTRL_MAG  x = 1{y!=0} + N(0,3) -- activity-only info (majority boundary)
These calibrate how each estimator prices the two information types.

Frozen anchors reused verbatim from gbdt_3class_probe (v3-94, 4 calendar
folds, label_3class, c=10bps). h grid {1, 30, 240} spans the imbalance
regimes: flat supermajority / near-balanced / flat minority.

Usage (repo root):
    uv run python tools/feature_diagnostics/imbalance_icmi_probe.py --smoke
    uv run python tools/feature_diagnostics/imbalance_icmi_probe.py
Outputs: autoresearch/btcusdt_1min_imbalance_icmi/{results.tsv,rank_shift.tsv}
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3   # frozen: load_dev, fold_rows, labels

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_imbalance_icmi")

HORIZONS = [1, 30, 240]
C_BPS = 10
NB = 16                    # quantile bins for the feature axis
NULL_OFFSETS = 20
SEED = 42
CTRL_NOISE = 3.0
TOP_K = 20                 # top-K overlap readout in the rank-shift summary


# ---------------------------------------------------------------- estimators
def _mi_from_table(C: np.ndarray) -> float:
    """Plug-in MI (nats) from a nonneg contingency table (bins x classes)."""
    n = C.sum()
    if n <= 0:
        return float("nan")
    p = C / n
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    nz = p > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(nz, p * np.log(p / (px * py)), 0.0)
    return float(t.sum())


def _binary_table(C: np.ndarray, col: int) -> np.ndarray:
    other = C.sum(axis=1) - C[:, col]
    return np.stack([C[:, col], other], axis=1)


def _auc_from_ranks(rank_x: np.ndarray, yb: np.ndarray) -> float:
    """Mann-Whitney AUC from precomputed average ranks of x (full sample)."""
    n_pos = int(yb.sum())
    n_neg = len(yb) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    u = rank_x[yb].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _weighted_pearson(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    sw = w.sum()
    ma, mb = (w * a).sum() / sw, (w * b).sum() / sw
    da, db = a - ma, b - mb
    cov = (w * da * db).sum() / sw
    va = (w * da * da).sum() / sw
    vb = (w * db * db).sum() / sw
    if va <= 0 or vb <= 0:
        return float("nan")
    return float(cov / np.sqrt(va * vb))


# ---------------------------------------------------------------- per fold
def run_cell(feats, feat_names, close, h, fold, writer):
    tr, _ = g3.fold_rows(fold)
    r_full = g3.forward_return(close, h)
    r = r_full[tr]
    ok = np.isfinite(r)
    r = r[ok]
    rows = tr[ok]
    y = g3.label_3class(r, C_BPS)
    n = len(y)

    cnt = np.array([(y == c).sum() for c in (-1, 0, 1)], dtype=np.float64)
    if (cnt == 0).any():                       # degenerate fold, skip
        print(f"[skip] h{h} fold{fold}: empty class {cnt}", flush=True)
        return
    pi = cnt / n
    w_class = (1.0 / 3.0) / pi                 # uniform-prior weights per class
    w_row = w_class[y + 1]
    n_eff_bal = float(w_row.sum() ** 2 / (w_row ** 2).sum())   # Kish
    flat_frac = float(pi[1])

    # null offsets: deterministic, spread across the slice, never tiny
    offs = [int((j + 1) * n / (NULL_OFFSETS + 1)) + 17 for j in range(NULL_OFFSETS)]
    y_nulls = [np.roll(y, o) for o in offs]
    wn_rows = [w_class[yn + 1] for yn in y_nulls]

    rank_r = rankdata(r)
    rank_r_nulls = [np.roll(rank_r, o) for o in offs]
    act = y != 0
    rank_r_act = rankdata(r[act]) if act.sum() >= 30 else None

    rng = np.random.default_rng(SEED + 1000 * h + fold)
    ctrl = {
        "CTRL_DIR": y.astype(np.float64) + rng.normal(0.0, CTRL_NOISE, n),
        "CTRL_MAG": (y != 0).astype(np.float64) + rng.normal(0.0, CTRL_NOISE, n),
    }

    names = list(feat_names) + list(ctrl)
    t0 = time.time()
    for fi, name in enumerate(names):
        if name in ctrl:
            xv = ctrl[name]
            fin = np.ones(n, dtype=bool)
        else:
            col = feats[rows, fi].astype(np.float64)
            fin = np.isfinite(col)
            if fin.sum() < 1000:
                continue
            xv = col[fin]
        yv, rv, wv = y[fin], r[fin], w_row[fin]

        edges = np.unique(np.quantile(xv, np.linspace(0, 1, NB + 1)[1:-1]))
        if len(edges) < 3:                     # near-constant feature
            continue
        bx = np.searchsorted(edges, xv)
        nb = len(edges) + 1
        idx3 = bx * 3 + (yv + 1)

        C = np.bincount(idx3, minlength=nb * 3).reshape(nb, 3).astype(np.float64)
        mi_nat = _mi_from_table(C)
        mi_bal = _mi_from_table(C * w_class[None, :])
        mi_p1 = _mi_from_table(_binary_table(C, 2))
        mi_m1 = _mi_from_table(_binary_table(C, 0))

        # matched nulls (roll y; recompute both estimators from same table op)
        nat_null, bal_null = [], []
        for yn in y_nulls:
            ynv = yn[fin]
            Cn = (np.bincount(bx * 3 + (ynv + 1), minlength=nb * 3)
                  .reshape(nb, 3).astype(np.float64))
            nat_null.append(_mi_from_table(Cn))
            # null keeps the SAME reweighting rule (weights from rolled y)
            cn = Cn.sum(axis=0)
            wn = np.where(cn > 0, (Cn.sum() / 3.0) / cn, 0.0)
            bal_null.append(_mi_from_table(Cn * wn[None, :]))
        mi_nat_p95 = float(np.quantile(nat_null, 0.95))
        mi_bal_p95 = float(np.quantile(bal_null, 0.95))

        rank_x = rankdata(xv)
        auc_p1 = _auc_from_ranks(rank_x, yv == 1)
        auc_m1 = _auc_from_ranks(rank_x, yv == -1)

        rr = rank_r[fin] if fin.all() else rankdata(rv)
        sx, sy_ = rank_x.std(), rr.std()
        ic_pool = (float(np.corrcoef(rank_x, rr)[0, 1])
                   if sx > 0 and sy_ > 0 else float("nan"))
        ic_null = []
        if fin.all():
            for rrn in rank_r_nulls:
                ic_null.append(abs(float(np.corrcoef(rank_x, rrn)[0, 1])))
        else:
            for o in offs:
                ic_null.append(abs(float(np.corrcoef(rank_x, np.roll(rr, o))[0, 1])))
        ic_pool_null_p95 = float(np.quantile(ic_null, 0.95))

        av = yv != 0
        n_act = int(av.sum())
        if n_act >= 30:
            rx_a = rankdata(xv[av])
            rr_a = (rank_r_act if (fin.all() and rank_r_act is not None
                                   and len(rank_r_act) == n_act)
                    else rankdata(rv[av]))
            ic_act = (float(np.corrcoef(rx_a, rr_a)[0, 1])
                      if rx_a.std() > 0 else float("nan"))
        else:
            ic_act = float("nan")
        ic_bal = _weighted_pearson(rank_x, rr, wv)

        writer.write("\t".join(str(v) for v in [
            name, h, fold, len(xv), round(flat_frac, 4), round(n_eff_bal, 1),
            f"{mi_nat:.6f}", f"{mi_bal:.6f}", f"{mi_p1:.6f}", f"{mi_m1:.6f}",
            f"{mi_nat_p95:.6f}", f"{mi_bal_p95:.6f}",
            f"{auc_p1:.5f}", f"{auc_m1:.5f}",
            f"{ic_pool:.5f}", f"{ic_act:.5f}", f"{ic_bal:.5f}",
            n_act, f"{ic_pool_null_p95:.5f}"]) + "\n")
    writer.flush()
    print(f"[cell] h{h} fold{fold} n={n} flat={flat_frac:.3f} "
          f"n_eff_bal={n_eff_bal:.0f} ({time.time() - t0:.0f}s)", flush=True)


COLUMNS = ["feature", "horizon", "fold", "n", "flat_frac", "n_eff_bal",
           "mi_nat", "mi_bal", "mi_p1", "mi_m1",
           "mi_nat_p95", "mi_bal_p95", "auc_p1", "auc_m1",
           "ic_pool", "ic_act", "ic_bal", "n_act", "ic_pool_null_p95"]


# ---------------------------------------------------------------- rank shift
def rank_shift(results_path: str, out_path: str):
    df = pd.read_csv(results_path, sep="\t")
    real = df[~df.feature.str.startswith("CTRL_")]
    agg = (real.groupby(["feature", "horizon"])
           .median(numeric_only=True).reset_index())
    lines = []
    for h in sorted(agg.horizon.unique()):
        a = agg[agg.horizon == h].set_index("feature")
        pairs = [("mi_nat", "mi_bal"), ("ic_pool", "ic_act"),
                 ("ic_pool", "ic_bal"), ("mi_nat", "mi_p1"),
                 ("mi_nat", "mi_m1")]
        for m1, m2 in pairs:
            v1 = a[m1].abs() if m1.startswith("ic") else a[m1]
            v2 = a[m2].abs() if m2.startswith("ic") else a[m2]
            both = pd.concat([v1, v2], axis=1).dropna()
            rho = float(spearmanr(both.iloc[:, 0], both.iloc[:, 1]).statistic)
            t1 = set(both.iloc[:, 0].nlargest(TOP_K).index)
            t2 = set(both.iloc[:, 1].nlargest(TOP_K).index)
            ov = len(t1 & t2)
            rk1 = both.iloc[:, 0].rank(ascending=False)
            rk2 = both.iloc[:, 1].rank(ascending=False)
            shift = (rk1 - rk2).abs().sort_values(ascending=False)
            movers = ";".join(f"{f}({int(rk1[f])}->{int(rk2[f])})"
                              for f in shift.index[:5])
            lines.append([h, m1, m2, round(rho, 4), f"{ov}/{TOP_K}", movers])
    out = pd.DataFrame(lines, columns=["horizon", "metric_a", "metric_b",
                                       "rank_rho", f"top{TOP_K}_overlap",
                                       "top5_movers_a->b"])
    out.to_csv(out_path, sep="\t", index=False)
    print(out.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="fold 0 only, h=30 only, first 10 features")
    ap.add_argument("--shift-only", action="store_true",
                    help="recompute rank_shift.tsv from existing results.tsv")
    ap.add_argument("--horizons", default=None,
                    help="comma-separated horizon override (bars); when set, "
                         "outputs go to results_h{...}.tsv / rank_shift_h{...}"
                         ".tsv so the canonical h{1,30,240} TSVs stay frozen")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    hs = HORIZONS
    tag = ""
    if args.horizons:
        hs = [int(x) for x in args.horizons.split(",")]
        tag = "_h" + "-".join(str(x) for x in hs)
    res_path = os.path.join(OUT_DIR, f"results{tag}.tsv")
    if args.shift_only:
        rank_shift(res_path, os.path.join(OUT_DIR, f"rank_shift{tag}.tsv"))
        return

    feat_names, close, feats = g3.load_dev("v3")
    if args.smoke:
        feat_names = feat_names[:10]
        feats = feats[:, :10]
        hs, folds = [30], [0]
        res_path = os.path.join(OUT_DIR, "results_smoke.tsv")
    else:
        folds = g3.FOLDS

    with open(res_path, "w") as w:
        w.write("\t".join(COLUMNS) + "\n")
        for h in hs:
            for k in folds:
                run_cell(feats, feat_names, close, h, k, w)
    if not args.smoke:
        rank_shift(res_path, os.path.join(OUT_DIR, f"rank_shift{tag}.tsv"))
    print(f"[done] {res_path}")


if __name__ == "__main__":
    main()
