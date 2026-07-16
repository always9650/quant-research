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

--pv flag (v5 follow-up campaign, design:
autoresearch/btcusdt_1min_gbdt_3class_v5/design.md; default v3 = frozen
prior-round behavior, unchanged):
  * --pv v5    feature set = Datas/BTCUSDT_1min_v5.npy (139 features after
               the 2026-07-15 MTF dead-spec removal + residual rewiring).
               Fold geometry is Date-realigned (v5 warmup trims 1440 rows vs
               v3's 100 -> constant row offset 1340); calendar windows are
               asserted identical to the prior round at load time.
               Prior baseline = prior-round W0 per-(h,c,fold) score_ic from
               autoresearch/btcusdt_1min_gbdt_3class/results.tsv (the
               prior_rank_ic TSV column then holds that score_ic).
  * --pv junk  junk-dimension control: v3 94 features + 45 roll/shuffle fake
               columns (dims = 139, zero new information), v3 geometry, same
               prior baseline as v5. v5 gains must clearly exceed this arm,
               else they are a high-dimension artifact (L-KEMB-03).
  Arms other than W0 are refused for --pv v5/junk (L-3C02 closed that axis);
  output arm label becomes V5 / JUNK.

w1v5 interaction campaign flags (design:
autoresearch/btcusdt_1min_gbdt_3class_w1v5/design.md; ALL default-off,
--pv v3 default behavior stays byte-identical):
  * --allow-w1      relax the --pv v5/junk arm assert to {W0, W1}; output arm
                    labels become V5W0R (metric-backfill rerun) / V5W1.
  * --hier-metrics  append 4 hierarchical-decomposition columns to the TSV
                    (mi_lb_M, mi_lb_D on corrected probs; auc_ovr_p1,
                    auc_ovr_m1 on raw probs). M = 1{y!=0} magnitude channel,
                    D = sign(y)|move direction channel. Zero extra fits.
  * --posctrl-strict posctrl column retry additionally requires the TEST fold
                    to keep all 3 tercile classes (fixes the v5 round's
                    residual 3/15 NaN cells from test-side class dropout).
  * --posctrl-only  run only the phase-1 posctrl calibration (no null bands,
                    no main grid) — tool-validation runs.

Usage:
    uv run python tools/feature_diagnostics/gbdt_3class_probe.py \
        --out autoresearch/btcusdt_1min_gbdt_3class/results.tsv
    # v5 campaign:
    #   --pv v5 --arms W0 --out autoresearch/btcusdt_1min_gbdt_3class_v5/results.tsv
    # w1v5 interaction campaign:
    #   --pv v5 --arms W0,W1 --allow-w1 --hier-metrics --skip-null \
    #   --out autoresearch/btcusdt_1min_gbdt_3class_w1v5/results.tsv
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
PRIOR_3C_TSV = os.path.join("autoresearch", "btcusdt_1min_gbdt_3class",
                            "results.tsv")

HEAD_DROP = 5000
DEV_END = 2292228          # first row with Date >= 2022-01-01 UTC (frozen test)
TRAIN_LEN = 460_000
PURGE = 1440
TEST_LEN = 115_000
STRIDE = 570_262
FOLDS = list(range(4))

# --pv variants (v3 = frozen prior-round defaults above, do not touch).
# v5 head_drop/dev_end are the v3 anchors shifted by the constant warmup row
# offset (v5 trims 1440 rows, v3 trims 100 -> offset 1340); both anchors are
# re-verified against calendar dates at load time (see load_dev).
V5_ROW_OFFSET = 1340
PV_CFG = {
    "v3":   dict(npy=NPY, txt=TXT, n_feat=94,
                 head_drop=HEAD_DROP, dev_end=DEV_END,
                 prior="wf", arm_label=None, junk_dims=0),
    "v5":   dict(npy=os.path.join("Datas", "BTCUSDT_1min_v5.npy"),
                 txt=os.path.join("Datas", "BTCUSDT_1min_v5.txt"),
                 n_feat=139,
                 head_drop=HEAD_DROP - V5_ROW_OFFSET,
                 dev_end=DEV_END - V5_ROW_OFFSET,
                 prior="3c", arm_label="V5", junk_dims=0),
    "junk": dict(npy=NPY, txt=TXT, n_feat=94,
                 head_drop=HEAD_DROP, dev_end=DEV_END,
                 prior="3c", arm_label="JUNK", junk_dims=45),
}
UTC_2022 = 1640995200      # 2022-01-01T00:00:00Z epoch seconds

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
HIER_COLUMNS = ["mi_lb_M", "mi_lb_D", "auc_ovr_p1", "auc_ovr_m1"]


# ---------------------------------------------------------------- data layer
def load_dev(pv: str = "v3"):
    """Load dev features (float32) + close. Never touches rows >= dev_end.

    pv=v5: asserts the Date-realigned geometry (dev_end row is the first
    2022-01-01 UTC bar; head_drop row matches the v3 anchor's calendar date).
    pv=junk: appends 45 roll/shuffle fake columns (full-dev transform, so
    train/test slices stay consistent; zero information about labels).
    """
    cfg = PV_CFG[pv]
    cols = [c.strip() for c in open(cfg["txt"]).read().splitlines()
            if c.strip()]
    feat_names = cols[5:]                      # Date,O,H,L,C then features
    assert len(feat_names) == cfg["n_feat"], \
        f"{pv}: {len(feat_names)} features != frozen {cfg['n_feat']}"
    arr = np.load(cfg["npy"], mmap_mode="r")
    if pv == "v5":
        # calendar-alignment guards (design step 2, frozen)
        d_end = float(arr[cfg["dev_end"], 0])
        d_prev = float(arr[cfg["dev_end"] - 1, 0])
        assert d_prev < UTC_2022 <= d_end, (d_prev, d_end)
        v3_arr = np.load(NPY, mmap_mode="r")
        assert float(arr[cfg["head_drop"], 0]) == float(v3_arr[HEAD_DROP, 0])
        for kk in FOLDS:                       # fold-boundary calendar check
            s5 = cfg["head_drop"] + kk * STRIDE
            s3 = HEAD_DROP + kk * STRIDE
            assert float(arr[s5, 0]) == float(v3_arr[s3, 0]), kk
            t5 = s5 + TRAIN_LEN + PURGE
            t3 = s3 + TRAIN_LEN + PURGE
            assert float(arr[t5, 0]) == float(v3_arr[t3, 0]), kk
            assert float(arr[t5 + TEST_LEN - 1, 0]) \
                == float(v3_arr[t3 + TEST_LEN - 1, 0]), kk
        del v3_arr
    close = np.asarray(arr[:cfg["dev_end"], 4], dtype=np.float64)
    feats = np.asarray(arr[:cfg["dev_end"], 5:], dtype=np.float32)
    if cfg["junk_dims"]:
        rng = np.random.default_rng(SEED)
        n = len(feats)
        fake = np.empty((n, cfg["junk_dims"]), dtype=np.float32)
        for i in range(cfg["junk_dims"]):
            src = int(rng.integers(feats.shape[1]))
            col = feats[:, src]
            if i % 2 == 0:                     # roll: keeps autocorrelation
                off = int(rng.integers(n // 10, 9 * n // 10))
                fake[:, i] = np.roll(col, off)
            else:                              # shuffle: keeps marginals only
                fake[:, i] = rng.permutation(col)
            feat_names = feat_names + [f"JUNK{i}_{'roll' if i % 2 == 0 else 'shuf'}_{src}"]
        feats = np.concatenate([feats, fake], axis=1)
        print(f"[junk] appended {cfg['junk_dims']} fake cols -> "
              f"{feats.shape[1]} dims", flush=True)
    return feat_names, close, feats


def fold_rows(k: int, head_drop: int = HEAD_DROP):
    s = head_drop + k * STRIDE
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


def load_prior_baseline_3c():
    """v5-campaign bridge baseline: prior-round (3class) W0 per-(h,c,fold)
    corrected score_ic — same calendar folds, do NOT rerun the v3 arm."""
    df = pd.read_csv(PRIOR_3C_TSV, sep="\t")
    a = (df[df.arm == "W0"]
         .groupby(["horizon", "threshold_bps", "fold"])["score_ic"].first())
    return {(int(h), int(c), int(k)): float(v) for (h, c, k), v in a.items()}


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


def hier_metrics(y: np.ndarray, p_cor: np.ndarray, p_raw: np.ndarray):
    """Hierarchical decomposition readouts (w1v5 design §3 P1, zero extra
    fits): M = 1{y!=0} magnitude channel, D = sign(y)|M=1 direction channel.

    mi_lb_M / mi_lb_D use corrected probabilities (calibration tax stripped);
    auc_ovr_p1 / auc_ovr_m1 use raw probabilities (rank-based,
    prevalence-robust — measures discrimination directly)."""
    m = (y != 0).astype(int)
    pm = np.clip(p_cor[:, 0] + p_cor[:, 2], 1e-9, 1 - 1e-9)
    ce_m = float(-np.mean(m * np.log(pm) + (1 - m) * np.log(1 - pm)))
    mi_m = entropy_nats(m) - ce_m
    mv = y != 0
    if mv.sum() > 0 and len(np.unique(y[mv])) == 2:
        d = (y[mv] > 0).astype(int)
        denom = np.clip(p_cor[mv, 0] + p_cor[mv, 2], 1e-12, None)
        pd_ = np.clip(p_cor[mv, 2] / denom, 1e-9, 1 - 1e-9)
        ce_d = float(-np.mean(d * np.log(pd_) + (1 - d) * np.log(1 - pd_)))
        mi_d = entropy_nats(d) - ce_d
    else:
        mi_d = float("nan")

    def _auc(yb, s):
        return (float(roc_auc_score(yb, s))
                if 0 < yb.sum() < len(yb) else float("nan"))
    return (mi_m, mi_d,
            _auc((y == 1).astype(int), p_raw[:, 2]),
            _auc((y == -1).astype(int), p_raw[:, 0]))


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


def posctrl_mi(Xtr, Xte, rng, max_iter, tag="", strict=False):
    """Tercile leak of a random feature column -> balanced 3-class label;
    full-spec model must recover MI_LB ~ ln3 (probe power check).

    Column draw retries until terciles are non-degenerate (fixes the prior
    round's 3/15 ties->NaN cells: heavily tied columns collapse q1==q2).
    strict=True (--posctrl-strict, w1v5 design §3 P2) additionally requires
    the TEST fold to keep all 3 classes (fixes the v5 round's residual 3/15
    NaN cells: cross-window column drift drops a class on the test side)."""
    def lab(X, j, q1, q2):
        y = np.zeros(len(X), dtype=np.int64)
        y[X[:, j] > q2] = 1
        y[X[:, j] <= q1] = -1
        return y
    j, q1, q2 = -1, 0.0, 0.0
    for _ in range(30):
        j = int(rng.integers(Xtr.shape[1]))
        q1, q2 = np.quantile(Xtr[:, j], [1 / 3, 2 / 3])
        if np.std(Xtr[:, j]) > 0 and q1 < q2:
            if not strict or len(np.unique(lab(Xte, j, q1, q2))) == 3:
                break
    ytr, yte = lab(Xtr, j, q1, q2), lab(Xte, j, q1, q2)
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
    ap.add_argument("--pv", default="v3", choices=list(PV_CFG),
                    help="feature-set variant (default v3 = frozen prior-"
                         "round behavior; v5/junk = 3class_v5 campaign)")
    ap.add_argument("--allow-w1", action="store_true",
                    help="w1v5 campaign: relax the --pv v5/junk arm assert "
                         "to {W0,W1}; arm labels become V5W0R / V5W1")
    ap.add_argument("--hier-metrics", action="store_true",
                    help="append hierarchical-decomposition columns "
                         "(mi_lb_M, mi_lb_D, auc_ovr_p1, auc_ovr_m1)")
    ap.add_argument("--posctrl-strict", action="store_true",
                    help="posctrl column retry also requires test-side "
                         "tercile non-degeneracy (w1v5 design §3 P2)")
    ap.add_argument("--posctrl-only", action="store_true",
                    help="run only the phase-1 posctrl calibration, then "
                         "exit (tool-validation runs; no TSV rows written)")
    args = ap.parse_args()

    arms = args.arms.split(",")
    cfg = PV_CFG[args.pv]
    if args.pv != "v3":
        allowed = ["W0", "W1"] if args.allow_w1 else ["W0"]
        assert all(a in allowed for a in arms), \
            (f"--pv {args.pv} only supports {allowed} "
             f"(L-3C02 closed W1/W2; --allow-w1 = w1v5 interaction campaign)")
    horizons = [int(x) for x in args.horizons.split(",")]
    thresholds = [int(x) for x in args.thresholds.split(",")]
    folds = [int(x) for x in args.folds.split(",")]
    hgb_kw = dict(HGB_KW)
    hgb_kw["max_iter"] = args.max_iter
    if args.max_iter != HGB_KW["max_iter"]:
        print(f"[WARN] max_iter={args.max_iter} != frozen 400 — smoke only",
              flush=True)

    t0 = time.time()
    feat_names, close, feats = load_dev(args.pv)
    print(f"[load] pv={args.pv} dev feats {feats.shape} close {close.shape} "
          f"({time.time()-t0:.0f}s)", flush=True)
    prior = (load_prior_baseline() if cfg["prior"] == "wf"
             else load_prior_baseline_3c())
    r1 = forward_return(close, 1)

    out_columns = COLUMNS + (HIER_COLUMNS if args.hier_metrics else [])
    done = set()
    if args.resume and os.path.exists(args.out):
        prev = pd.read_csv(args.out, sep="\t")
        done = {(r.arm, int(r.horizon), int(r.threshold_bps), int(r.fold))
                for r in prev.itertuples()}
        print(f"[resume] {len(done)} rows already present", flush=True)
    if not args.posctrl_only and not os.path.exists(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write("\t".join(out_columns) + "\n")

    # -------- phase 1: null + posctrl calibration (W0, fold 0) -------------
    null_tab, pos_tab = {}, {}          # (h, c) -> value
    if (args.posctrl_only or not args.skip_null) and 0 in folds:
        print("\n[phase 1] null / posctrl on W0 x fold 0", flush=True)
        tr, te = fold_rows(0, cfg["head_drop"])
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
                if not args.posctrl_only:
                    null_tab[(h, c)] = null_bands(
                        Xtr_full[vtr], ytr, Xte_full[vte], yte, rte[vte],
                        rng, f"h{h} c{c}")
                pos_tab[(h, c)] = posctrl_mi(
                    Xtr_full[vtr], Xte_full[vte], rng, args.max_iter,
                    f"h{h} c{c}", strict=args.posctrl_strict)
    if args.posctrl_only:
        print(f"\n[done] posctrl-only, total {(time.time()-t0)/60:.1f} min",
              flush=True)
        return

    # -------- phase 2: main grid -------------------------------------------
    print("\n[phase 2] main grid", flush=True)
    for h in horizons:
        r = forward_return(close, h)
        for k in folds:
            tr, te = fold_rows(k, cfg["head_drop"])
            rtr, rte = r[tr], r[te]
            vtr, vte = np.isfinite(rtr), np.isfinite(rte)
            y_rtr, y_rte = rtr[vtr], rte[vte]
            Xtr = feats[tr][vtr]
            Xte = feats[te][vte]
            r1_te = r1[te][vte]
            for c in thresholds:
                pr_ic = (prior.get((h, k), float("nan"))
                         if cfg["prior"] == "wf"
                         else prior.get((h, c, k), float("nan")))
                ytr = label_3class(y_rtr, c)
                yte = label_3class(y_rte, c)
                flat_tr = float((ytr == 0).mean())
                move_te = float((yte != 0).mean())
                cnt = np.array([(ytr == cc).sum() for cc in CLASSES],
                               dtype=np.float64)
                pi_ref = cnt / cnt.sum()
                for a in arms:
                    if args.allow_w1 and cfg["arm_label"]:
                        # w1v5 campaign labels: V5W0R (backfill rerun) / V5W1
                        a_out = cfg["arm_label"] + ("W0R" if a == "W0" else a)
                    else:
                        a_out = cfg["arm_label"] or a
                    if (a_out, h, c, k) in done:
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
                    row = [a_out, h, c, k,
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
                    if args.hier_metrics:
                        mi_m, mi_d, auc_p1, auc_m1 = hier_metrics(
                            yte, p_cor, p_raw)
                        row += [_f(mi_m, 5), _f(mi_d, 5),
                                _f(auc_p1, 5), _f(auc_m1, 5)]
                    with open(args.out, "a") as fh:
                        fh.write("\t".join(map(str, row)) + "\n")
                    print(f"    [{a_out} h{h} c{c} f{k}] sic={sic:+.4f} "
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
