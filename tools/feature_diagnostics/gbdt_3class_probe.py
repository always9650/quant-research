"""BTC 1MIN x HGB walk-forward 3-class cost-aware label + oversampling probe.

Pre-registered design: autoresearch/btcusdt_1min_gbdt_3class/design.md (frozen
before first run — gates, fold geometry, hyperparams and metric definitions
must NOT be changed here without re-registration).

Grid: arm{W0,W1,W2} x horizon{1,5,30,60,240} x threshold{5,7,10}bps x
fold{0..3} rolling walk-forward on the dev segment of
``Datas/BTCUSDT_1min_v3.npy``. Frozen test (rows >= DEV_END) is never read.

Label: y in {-1,0,+1}; +1 if r_h > +c, -1 if r_h < -c, else 0 (ties -> 0).
Arms:  W0 natural / W1 balanced sample_weight / W2 random oversampling
       (train-only; test always natural distribution).

Per cell:
  * score = P(+1) - P(-1) on prior-corrected probabilities -> Spearman rank IC
    vs r_h (bridge metric vs prior-round regressor rank_ic, same folds).
  * MI_LB (3-class, Barber-Agakov H(y)-CE) raw AND prior-corrected.
  * macro-AUC (ovr, raw probs) + per-class precision/recall (argmax raw).
  * economics: G3 argmax trades (fixed-h exit, 10bps RT, n_trades>=50 guard),
    top-q same-budget readout, E2 position-following readout (hysteresis,
    5bps per side on |dpos|, PnL over the r_1 stream).

Null (3-class label-roll x 20, fast-HGB, cap 120k) and positive control
(random-feature tercile leak, full HGB, expect MI_LB ~ ln3) on W0 x fold 0.

Usage:
    uv run python tools/feature_diagnostics/gbdt_3class_probe.py \
        --out autoresearch/btcusdt_1min_gbdt_3class/results.tsv
    # smoke: --arms W0 --horizons 30 --thresholds 10 --folds 0 \
    #        --max-iter 40 --skip-null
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
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

# ---------------------------------------------------------------- frozen spec
NPY = os.path.join("Datas", "BTCUSDT_1min_v3.npy")
TXT = os.path.join("Datas", "BTCUSDT_1min_v3.txt")
PRIOR_TSV = os.path.join("autoresearch", "btcusdt_1min_gbdt_wf",
                         "gbdt_wf_results.tsv")

HEAD_DROP = 5000
DEV_END = 2292228          # first row with Date >= 2022-01-01 UTC (frozen test)
TRAIN_LEN = 460_000
PURGE = 1440
TEST_LEN = 115_000
STRIDE = 570_262
FOLDS = list(range(4))

HORIZONS = [1, 5, 30, 60, 240]
THRESHOLDS_BPS = [5, 7, 10]
EXEC_COST_BPS = 10.0       # round-trip, decoupled from the label threshold c
E2_SIDE_BPS = 5.0          # per side, charged on |delta position|
MIN_TRADES = 50            # G3 guard: fewer argmax trades -> net_bps = NaN

CLASSES = np.array([-1, 0, 1])
HGB_KW = dict(max_depth=4, max_iter=400, learning_rate=0.03,
              l2_regularization=5.0, min_samples_leaf=40,
              early_stopping=False, random_state=42)
FAST_KW = dict(max_iter=60, learning_rate=0.1, max_leaf_nodes=15,
               l2_regularization=1.0, early_stopping=False)  # null refits
NULL_OFFSETS = 20
NULL_CAP = 120_000
SEED = 42

COLUMNS = ["arm", "horizon", "threshold_bps", "fold",
           "flat_frac_tr", "move_frac_te", "n_train_eff",
           "score_ic", "score_ic_raw", "prior_rank_ic",
           "mi_raw", "mi_corr", "h_y", "mi_corr_pct",
           "macro_auc", "recall_m1", "recall_0", "recall_p1",
           "prec_m1", "prec_p1",
           "n_trades", "net_bps", "n_top", "net_topq_bps",
           "e2_gross_bps", "e2_cost_bps", "e2_net_bps",
           "e2_switches", "e2_tim",
           "mi_null_p95", "sic_null_p95", "mi_posctrl"]


# ---------------------------------------------------------------- data layer
def load_dev():
    """Load dev features (float32) + close. Never touches rows >= DEV_END."""
    cols = [c.strip() for c in open(TXT).read().splitlines() if c.strip()]
    feat_names = cols[5:]                      # Date,O,H,L,C then 94 features
    assert len(feat_names) == 94, len(feat_names)
    arr = np.load(NPY, mmap_mode="r")
    close = np.asarray(arr[:DEV_END, 4], dtype=np.float64)
    feats = np.asarray(arr[:DEV_END, 5:], dtype=np.float32)
    return feat_names, close, feats


def fold_rows(k: int):
    s = HEAD_DROP + k * STRIDE
    tr = np.arange(s, s + TRAIN_LEN)
    te = np.arange(s + TRAIN_LEN + PURGE, s + TRAIN_LEN + PURGE + TEST_LEN)
    return tr, te


def forward_return(close: np.ndarray, h: int) -> np.ndarray:
    """log(C[t+h]/C[t]) within dev; tail rows without full dev-internal
    lookahead -> NaN (labels never cross into frozen test)."""
    r = np.full(len(close), np.nan)
    r[:-h] = np.log(close[h:] / close[:-h])
    return r


def label_3class(r: np.ndarray, c_bps: int) -> np.ndarray:
    thr = c_bps * 1e-4
    y = np.zeros(len(r), dtype=np.int64)
    y[r > thr] = 1
    y[r < -thr] = -1
    return y


def load_prior_baseline():
    """Prior-round bridge baseline: arm A per-(h,fold) rank_ic (continuous-
    label HGB Regressor; threshold-independent, identical fold geometry)."""
    df = pd.read_csv(PRIOR_TSV, sep="\t")
    a = df[df.arm == "A"].groupby(["horizon", "fold"])["rank_ic"].first()
    return {(int(h), int(k)): float(v) for (h, k), v in a.items()}


# ---------------------------------------------------------------- arms
def fit_arm(arm: str, Xtr, ytr, kw, rng):
    """Fit one weighting arm. Oversampling (W2) is train-only."""
    clf = HistGradientBoostingClassifier(**kw)
    if arm == "W0":
        clf.fit(Xtr, ytr)
        n_eff = len(ytr)
    elif arm == "W1":
        sw = compute_sample_weight("balanced", ytr)
        clf.fit(Xtr, ytr, sample_weight=sw)
        n_eff = len(ytr)
    elif arm == "W2":
        counts = {c: int((ytr == c).sum()) for c in CLASSES}
        n_max = max(counts.values())
        parts = []
        for c in CLASSES:
            idx = np.where(ytr == c)[0]
            if len(idx) == 0:
                continue
            if len(idx) < n_max:
                extra = rng.choice(idx, size=n_max - len(idx), replace=True)
                idx = np.concatenate([idx, extra])
            parts.append(idx)
        sel = np.concatenate(parts)
        rng.shuffle(sel)
        clf.fit(Xtr[sel], ytr[sel])
        n_eff = len(sel)
    else:
        raise ValueError(arm)
    return clf, n_eff


def proba_full(clf, X):
    """predict_proba mapped onto fixed CLASSES order [-1,0,1]."""
    p = np.zeros((len(X), 3))
    raw = clf.predict_proba(X)
    for j, c in enumerate(clf.classes_):
        p[:, int(np.where(CLASSES == c)[0][0])] = raw[:, j]
    return p


def prior_correct(p: np.ndarray, arm: str, pi_ref: np.ndarray) -> np.ndarray:
    """p_adj(k) ~ p(k) * pi_ref(k)/pi_train_eff(k), renormalized.

    pi_ref = natural TRAIN class frequencies (test labels never used).
    W0 trains on the natural prior -> identity. W1/W2 train on an effective
    uniform prior -> correction undoes the calibration shift only.
    """
    if arm == "W0":
        return p
    adj = p * pi_ref[None, :] / (1.0 / 3.0)
    s = adj.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return adj / s


# ---------------------------------------------------------------- metrics
def entropy_nats(y: np.ndarray) -> float:
    _, cnt = np.unique(y, return_counts=True)
    q = cnt / cnt.sum()
    return float(-(q * np.log(q)).sum())


def mi_lb_3class(y: np.ndarray, p: np.ndarray) -> float:
    """Barber-Agakov lower bound: H(y) - CE, nats (3-class)."""
    pc = np.clip(p, 1e-9, None)
    pc = pc / pc.sum(axis=1, keepdims=True)
    ce = float(log_loss(y, pc, labels=list(CLASSES)))
    return entropy_nats(y) - ce


def macro_auc_ovr(y: np.ndarray, p: np.ndarray) -> float:
    aucs = []
    for j, c in enumerate(CLASSES):
        yb = (y == c).astype(int)
        if 0 < yb.sum() < len(yb):
            aucs.append(roc_auc_score(yb, p[:, j]))
    return float(np.mean(aucs)) if aucs else float("nan")


def prec_recall(y: np.ndarray, pred: np.ndarray):
    out = {}
    for c in CLASSES:
        tp = int(((pred == c) & (y == c)).sum())
        out[f"recall_{c}"] = tp / max(int((y == c).sum()), 1)
        out[f"prec_{c}"] = tp / max(int((pred == c).sum()), 1)
    return out


# ---------------------------------------------------------------- economics
def econ_argmax(pred: np.ndarray, r_te: np.ndarray):
    """G3 primary readout: fixed-h exit, full RT cost per trade."""
    trade = pred != 0
    n = int(trade.sum())
    if n < MIN_TRADES:
        return n, float("nan")
    net = float(np.mean(pred[trade] * r_te[trade]) * 1e4 - EXEC_COST_BPS)
    return n, net


def econ_topq(score: np.ndarray, r_te: np.ndarray, y_te: np.ndarray):
    """Same-budget readout: n_top = natural move count of this fold's test."""
    n_top = int((y_te != 0).sum())
    if n_top < MIN_TRADES:
        return n_top, float("nan")
    idx = np.argsort(-np.abs(score))[:n_top]
    sgn = np.sign(score[idx])
    live = sgn != 0
    if live.sum() < MIN_TRADES:
        return n_top, float("nan")
    net = float(np.mean(sgn[live] * r_te[idx][live]) * 1e4 - EXEC_COST_BPS)
    return n_top, net


def econ_e2(pred: np.ndarray, r1_te: np.ndarray):
    """E2 position-following: hysteresis mapping (0 = hold current position),
    5bps per side on |dpos|, PnL over the 1-bar return stream, forced flat
    exit at window end."""
    pos = pred.astype(np.float64).copy()
    for t in range(len(pos)):                      # hysteresis fill of zeros
        if pos[t] == 0 and t > 0:
            pos[t] = pos[t - 1]
    # vectorized equivalent of the loop above is ffill of nonzero; keep the
    # explicit loop only if slow -> use pandas ffill on a masked series
    r1 = np.nan_to_num(r1_te, nan=0.0)
    gross = float(np.sum(pos * r1) * 1e4)
    dpos = np.abs(np.diff(np.concatenate([[0.0], pos, [0.0]])))
    switches = float(dpos.sum())                   # half-turns incl. exit
    cost = float(E2_SIDE_BPS * switches)
    tim = float(np.mean(pos != 0))
    return gross, cost, gross - cost, switches, tim


# ---------------------------------------------------------------- null / posctrl
def null_bands(Xtr, ytr, Xte, yte, r_te, rng, tag=""):
    """3-class label-roll null x NULL_OFFSETS (W0, fast-HGB, cap 120k).
    Returns (mi_p95, |score_ic|_p95)."""
    def sub(X, y, r=None):
        if len(X) > NULL_CAP:
            s = rng.choice(len(X), size=NULL_CAP, replace=False)
            s.sort()
            return (X[s], y[s]) if r is None else (X[s], y[s], r[s])
        return (X, y) if r is None else (X, y, r)
    Xtr_s, ytr_s = sub(Xtr, ytr)
    Xte_s, yte_s, rte_s = sub(Xte, yte, r_te)
    n = len(ytr_s)
    mis, sics = [], []
    for j in range(NULL_OFFSETS):
        off = (j + 1) * n // (NULL_OFFSETS + 1)
        yroll = np.roll(ytr_s, off)
        if len(np.unique(yroll)) < 2:
            continue
        clf = HistGradientBoostingClassifier(random_state=j, **FAST_KW)
        clf.fit(Xtr_s, yroll)
        p = proba_full(clf, Xte_s)
        mis.append(mi_lb_3class(yte_s, p))
        sc = p[:, 2] - p[:, 0]
        if np.std(sc) > 0:
            sics.append(abs(float(spearmanr(sc, rte_s)[0])))
    mi95 = float(np.percentile(mis, 95))
    sic95 = float(np.percentile(sics, 95)) if sics else float("nan")
    print(f"    null[{tag}] n={len(mis)} mi_p95={mi95:+.5f} "
          f"sic_p95={sic95:.5f}", flush=True)
    return mi95, sic95


def posctrl_mi(Xtr, Xte, rng, max_iter, tag=""):
    """Tercile leak of a random feature column -> balanced 3-class label;
    full-spec model must recover MI_LB ~ ln3 (probe power check)."""
    j = int(rng.integers(Xtr.shape[1]))
    if np.std(Xtr[:, j]) == 0:
        j = 0
    q1, q2 = np.quantile(Xtr[:, j], [1 / 3, 2 / 3])
    def lab(X):
        y = np.zeros(len(X), dtype=np.int64)
        y[X[:, j] > q2] = 1
        y[X[:, j] <= q1] = -1
        return y
    ytr, yte = lab(Xtr), lab(Xte)
    if len(np.unique(ytr)) < 3 or len(np.unique(yte)) < 3:
        return float("nan")
    kw = dict(HGB_KW)
    kw["max_iter"] = max_iter
    clf = HistGradientBoostingClassifier(**kw)
    clf.fit(Xtr, ytr)
    mi = mi_lb_3class(yte, proba_full(clf, Xte))
    print(f"    posctrl[{tag}] col={j} MI_LB={mi:+.4f} "
          f"(H(y)={entropy_nats(yte):.4f}, ln3={np.log(3):.4f})", flush=True)
    return mi


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_3class", "results.tsv"))
    ap.add_argument("--arms", default="W0,W1,W2")
    ap.add_argument("--horizons", default=",".join(map(str, HORIZONS)))
    ap.add_argument("--thresholds", default=",".join(map(str, THRESHOLDS_BPS)))
    ap.add_argument("--folds", default=",".join(map(str, FOLDS)))
    ap.add_argument("--max-iter", type=int, default=HGB_KW["max_iter"],
                    help="override for smoke tests ONLY (frozen spec = 400)")
    ap.add_argument("--skip-null", action="store_true",
                    help="skip null/posctrl phase (smoke tests only)")
    ap.add_argument("--resume", action="store_true",
                    help="skip (arm,h,c,fold) rows already present in --out")
    args = ap.parse_args()

    arms = args.arms.split(",")
    horizons = [int(x) for x in args.horizons.split(",")]
    thresholds = [int(x) for x in args.thresholds.split(",")]
    folds = [int(x) for x in args.folds.split(",")]
    hgb_kw = dict(HGB_KW)
    hgb_kw["max_iter"] = args.max_iter
    if args.max_iter != HGB_KW["max_iter"]:
        print(f"[WARN] max_iter={args.max_iter} != frozen 400 — smoke only",
              flush=True)

    t0 = time.time()
    feat_names, close, feats = load_dev()
    print(f"[load] dev feats {feats.shape} close {close.shape} "
          f"({time.time()-t0:.0f}s)", flush=True)
    prior = load_prior_baseline()
    r1 = forward_return(close, 1)

    done = set()
    if args.resume and os.path.exists(args.out):
        prev = pd.read_csv(args.out, sep="\t")
        done = {(r.arm, int(r.horizon), int(r.threshold_bps), int(r.fold))
                for r in prev.itertuples()}
        print(f"[resume] {len(done)} rows already present", flush=True)
    if not os.path.exists(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write("\t".join(COLUMNS) + "\n")

    # -------- phase 1: null + posctrl calibration (W0, fold 0) -------------
    null_tab, pos_tab = {}, {}          # (h, c) -> value
    if not args.skip_null and 0 in folds:
        print("\n[phase 1] null / posctrl on W0 x fold 0", flush=True)
        tr, te = fold_rows(0)
        Xtr_full = feats[tr]
        Xte_full = feats[te]
        for h in horizons:
            r = forward_return(close, h)
            rtr, rte = r[tr], r[te]
            vtr, vte = np.isfinite(rtr), np.isfinite(rte)
            for c in thresholds:
                rng = np.random.default_rng(SEED + h * 100 + c)
                ytr = label_3class(rtr[vtr], c)
                yte = label_3class(rte[vte], c)
                null_tab[(h, c)] = null_bands(
                    Xtr_full[vtr], ytr, Xte_full[vte], yte, rte[vte],
                    rng, f"h{h} c{c}")
                pos_tab[(h, c)] = posctrl_mi(
                    Xtr_full[vtr], Xte_full[vte], rng, args.max_iter,
                    f"h{h} c{c}")

    # -------- phase 2: main grid -------------------------------------------
    print("\n[phase 2] main grid", flush=True)
    for h in horizons:
        r = forward_return(close, h)
        for k in folds:
            tr, te = fold_rows(k)
            rtr, rte = r[tr], r[te]
            vtr, vte = np.isfinite(rtr), np.isfinite(rte)
            y_rtr, y_rte = rtr[vtr], rte[vte]
            Xtr = feats[tr][vtr]
            Xte = feats[te][vte]
            r1_te = r1[te][vte]
            pr_ic = prior.get((h, k), float("nan"))
            for c in thresholds:
                ytr = label_3class(y_rtr, c)
                yte = label_3class(y_rte, c)
                flat_tr = float((ytr == 0).mean())
                move_te = float((yte != 0).mean())
                cnt = np.array([(ytr == cc).sum() for cc in CLASSES],
                               dtype=np.float64)
                pi_ref = cnt / cnt.sum()
                for a in arms:
                    if (a, h, c, k) in done:
                        continue
                    t1 = time.time()
                    rng = np.random.default_rng(SEED)
                    clf, n_eff = fit_arm(a, Xtr, ytr, hgb_kw, rng)
                    p_raw = proba_full(clf, Xte)
                    p_cor = prior_correct(p_raw, a, pi_ref)
                    score = p_cor[:, 2] - p_cor[:, 0]
                    score_raw = p_raw[:, 2] - p_raw[:, 0]
                    sic = float(spearmanr(score, y_rte)[0])
                    sic_raw = float(spearmanr(score_raw, y_rte)[0])
                    mi_r = mi_lb_3class(yte, p_raw)
                    mi_c = mi_lb_3class(yte, p_cor)
                    hy = entropy_nats(yte)
                    auc = macro_auc_ovr(yte, p_raw)
                    pred = CLASSES[np.argmax(p_raw, axis=1)]
                    pr = prec_recall(yte, pred)
                    n_tr, net = econ_argmax(pred, y_rte)
                    n_top, net_q = econ_topq(score, y_rte, yte)
                    g, co, net2, sw, tim = econ_e2(pred, r1_te)
                    row = [a, h, c, k,
                           f"{flat_tr:.4f}", f"{move_te:.4f}", n_eff,
                           _f(sic, 5), _f(sic_raw, 5), _f(pr_ic, 5),
                           _f(mi_r, 5), _f(mi_c, 5), f"{hy:.5f}",
                           _f(100 * mi_c / hy if hy > 0 else float("nan"), 3),
                           _f(auc), _f(pr["recall_-1"]), _f(pr["recall_0"]),
                           _f(pr["recall_1"]), _f(pr["prec_-1"]),
                           _f(pr["prec_1"]),
                           n_tr, _f(net, 3), n_top, _f(net_q, 3),
                           _f(g, 1), _f(co, 1), _f(net2, 1),
                           int(sw), _f(tim, 4),
                           _f(null_tab.get((h, c), (float("nan"),) * 2)[0], 5),
                           _f(null_tab.get((h, c), (float("nan"),) * 2)[1], 5),
                           _f(pos_tab.get((h, c), float("nan")), 5)]
                    with open(args.out, "a") as fh:
                        fh.write("\t".join(map(str, row)) + "\n")
                    print(f"    [{a} h{h} c{c} f{k}] sic={sic:+.4f} "
                          f"(prior {pr_ic:+.4f}) miC={mi_c:+.5f} "
                          f"rec+1={pr['recall_1']:.3f} n={n_tr} "
                          f"net={net:+.2f} topq={net_q:+.2f} "
                          f"e2net={net2:+.0f}bps tim={tim:.2f} "
                          f"({time.time()-t1:.0f}s)", flush=True)
    print(f"\n[done] total {(time.time()-t0)/60:.1f} min", flush=True)


def _f(x, nd=4):
    try:
        return "nan" if not np.isfinite(x) else f"{x:+.{nd}f}"
    except TypeError:
        return "nan"


if __name__ == "__main__":
    sys.exit(main())
