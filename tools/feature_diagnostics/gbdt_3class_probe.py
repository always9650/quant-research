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

actionlabel campaign flag (design:
autoresearch/btcusdt_1min_gbdt_actionlabel/design.md; default-off, legacy
paths stay byte-identical):
  * --label-form {3c,4c,5c}  action-type labels via leakage-free r_h
    double-threshold quantization (inner threshold eps = c/2, ties inward):
      5c: -2 open-short (r<-c) / -1 close-long (-c<=r<-c/2) / 0 hold
          (|r|<=c/2) / +1 close-short (c/2<r<=c) / +2 open-long (r>c)
      4c: close classes merged into one direction-agnostic code 1
      3c: explicit 3-class (backfill rows in the new schema, e.g. c=20)
    Outer (entry) bins are literally identical to the 3-class +-1 bins.
    When the flag is given (any value) the TSV gains the AL columns
    (mi_lb_X exit-channel MI, x_null_p95 band, auc_cl, score_ic_full,
    recall/prec_cl, close_pred_frac, e2_rt_net), arm labels become
    {FORM}{V3|V5}, prior column = same-pv 3-class baseline score_ic
    (v3 -> gbdt_3class W0, v5 -> gbdt_3class_v5 V5), econ uses |pred|=2
    entries and the E2 close-class mapping (close only fires on a matching
    position, else treated as hold; flat close = free no-op).
    Requires --hier-metrics and arms=W0.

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

# --label-form variants (actionlabel campaign). classes are sorted ascending
# with the entry classes at the extremes, so score = p[:, -1] - p[:, 0] and
# the M/D hierarchical channels bridge 1:1 to the 3-class rounds.
FORM_CFG = {
    "3c": dict(classes=np.array([-1, 0, 1]), close=()),
    "4c": dict(classes=np.array([-2, 0, 1, 2]), close=(1,)),
    "5c": dict(classes=np.array([-2, -1, 0, 1, 2]), close=(-1, 1)),
}
PRIOR_V5_TSV = os.path.join("autoresearch", "btcusdt_1min_gbdt_3class_v5",
                            "results.tsv")

# ------------------------------------------- symbol-generalization override
# (autoresearch/probe_generalization_design.md). Default symbol keeps every
# literal above bit-identical — this block only runs for a non-default
# --symbol / PROBE_SYMBOL, rebuilding geometry/path constants from
# probe_symbols/{symbol}.yaml BEFORE any function definition binds them
# (fold_rows' head_drop default binds at def time).
import probe_symbols as ps

if ps.SPEC is not None:
    _S = ps.SPEC
    NPY, TXT = _S.npy["v3"], _S.txt["v3"]
    PRIOR_TSV = os.path.join(_S.out_dir("wf"), "gbdt_wf_results.tsv")
    PRIOR_3C_TSV = os.path.join(_S.out_dir("3class"), "results.tsv")
    PRIOR_V5_TSV = os.path.join(_S.out_dir("3class_v5"), "results.tsv")
    HEAD_DROP, DEV_END = _S.head_drop["v3"], _S.dev_end["v3"]
    TRAIN_LEN, PURGE, TEST_LEN = _S.train_len, _S.purge, _S.test_len
    STRIDE, FOLDS = _S.stride, list(range(_S.n_folds))
    UTC_2022 = _S.dev_end_utc          # calendar anchor, name kept for greps
    V5_ROW_OFFSET = HEAD_DROP - _S.head_drop.get("v5", HEAD_DROP)
    PV_CFG = {
        "v3":   dict(npy=NPY, txt=TXT, n_feat=_S.n_feat["v3"],
                     head_drop=HEAD_DROP, dev_end=DEV_END,
                     prior="wf", arm_label=None, junk_dims=0),
        "junk": dict(npy=NPY, txt=TXT, n_feat=_S.n_feat["v3"],
                     head_drop=HEAD_DROP, dev_end=DEV_END,
                     prior="3c", arm_label="JUNK", junk_dims=45),
    }
    if "v5" in _S.npy:
        PV_CFG["v5"] = dict(npy=_S.npy["v5"], txt=_S.txt["v5"],
                            n_feat=_S.n_feat["v5"],
                            head_drop=_S.head_drop["v5"],
                            dev_end=_S.dev_end["v5"],
                            prior="3c", arm_label="V5", junk_dims=0)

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
AL_COLUMNS = ["mi_lb_X", "mi_lb_XD", "auc_cl", "score_ic_full",
              "recall_cl", "prec_cl", "close_pred_frac", "e2_rt_net",
              "x_null_p95"]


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


def label_form(r: np.ndarray, c_bps: int, form: str) -> np.ndarray:
    """Action-type labels (design §1, frozen): double-threshold quantization
    of r_h at {-c, -c/2, +c/2, +c}, ties inward (matches the 3-class
    ties-to-0 convention). Entry bins (|code|=2) == 3-class +-1 bins."""
    if form == "3c":
        return label_3class(r, c_bps)
    thr = c_bps * 1e-4
    half = thr / 2.0
    y = np.zeros(len(r), dtype=np.int64)
    y[r > thr] = 2
    y[r < -thr] = -2
    mid = (np.abs(r) > half) & (np.abs(r) <= thr)
    if form == "5c":
        y[mid & (r > 0)] = 1
        y[mid & (r < 0)] = -1
    elif form == "4c":
        y[mid] = 1
    else:
        raise ValueError(form)
    return y


def _anchor_round_no_prior(path):
    """Non-default symbol before its anchor round has no bridge TSV yet:
    prior ranks come out NaN instead of crashing (BTC path unaffected)."""
    if ps.SPEC is not None and not os.path.exists(path):
        print(f"[anchor-round] prior TSV {path} absent -> prior_rank_ic NaN",
              flush=True)
        return True
    return False


def load_prior_baseline_v5_3c():
    """actionlabel campaign v5-side bridge baseline: gbdt_3class_v5 round
    arm V5 per-(h,c,fold) score_ic (same calendar folds, do NOT rerun)."""
    if _anchor_round_no_prior(PRIOR_V5_TSV):
        return {}
    df = pd.read_csv(PRIOR_V5_TSV, sep="\t")
    a = (df[df.arm == "V5"]
         .groupby(["horizon", "threshold_bps", "fold"])["score_ic"].first())
    return {(int(h), int(c), int(k)): float(v) for (h, c, k), v in a.items()}


def load_prior_baseline():
    """Prior-round bridge baseline: arm A per-(h,fold) rank_ic (continuous-
    label HGB Regressor; threshold-independent, identical fold geometry)."""
    if _anchor_round_no_prior(PRIOR_TSV):
        return {}
    df = pd.read_csv(PRIOR_TSV, sep="\t")
    a = df[df.arm == "A"].groupby(["horizon", "fold"])["rank_ic"].first()
    return {(int(h), int(k)): float(v) for (h, k), v in a.items()}


def load_prior_baseline_3c():
    """v5-campaign bridge baseline: prior-round (3class) W0 per-(h,c,fold)
    corrected score_ic — same calendar folds, do NOT rerun the v3 arm."""
    if _anchor_round_no_prior(PRIOR_3C_TSV):
        return {}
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


def proba_full(clf, X, classes: np.ndarray = CLASSES):
    """predict_proba mapped onto a fixed class order (default [-1,0,1])."""
    p = np.zeros((len(X), len(classes)))
    raw = clf.predict_proba(X)
    for j, c in enumerate(clf.classes_):
        p[:, int(np.where(classes == c)[0][0])] = raw[:, j]
    return p


def prior_correct(p: np.ndarray, arm: str, pi_ref: np.ndarray) -> np.ndarray:
    """p_adj(k) ~ p(k) * pi_ref(k)/pi_train_eff(k), renormalized (Saerens
    2002, general K-class form).

    pi_ref = natural TRAIN class frequencies (test labels never used).
    W0 trains on the natural prior -> identity. W1/W2 train on an effective
    uniform prior -> correction undoes the calibration shift only.
    """
    if arm == "W0":
        return p
    adj = p * pi_ref[None, :] / (1.0 / p.shape[1])
    s = adj.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return adj / s


# ---------------------------------------------------------------- metrics
def entropy_nats(y: np.ndarray) -> float:
    _, cnt = np.unique(y, return_counts=True)
    q = cnt / cnt.sum()
    return float(-(q * np.log(q)).sum())


def mi_lb_3class(y: np.ndarray, p: np.ndarray,
                 classes: np.ndarray = CLASSES) -> float:
    """Barber-Agakov lower bound: H(y) - CE, nats (K-class)."""
    pc = np.clip(p, 1e-9, None)
    pc = pc / pc.sum(axis=1, keepdims=True)
    ce = float(log_loss(y, pc, labels=list(classes)))
    return entropy_nats(y) - ce


def macro_auc_ovr(y: np.ndarray, p: np.ndarray,
                  classes: np.ndarray = CLASSES) -> float:
    aucs = []
    for j, c in enumerate(classes):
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


def _bin_mi(x: np.ndarray, px: np.ndarray) -> float:
    """Binary Barber-Agakov MI: H(x) - CE(x, px), nats."""
    if len(x) == 0 or x.sum() == 0 or x.sum() == len(x):
        return float("nan")
    px = np.clip(px, 1e-9, 1 - 1e-9)
    ce = float(-np.mean(x * np.log(px) + (1 - x) * np.log(1 - px)))
    return entropy_nats(x) - ce


def hier_metrics_k(y: np.ndarray, p_cor: np.ndarray, p_raw: np.ndarray,
                   classes: np.ndarray):
    """K-class generalization of hier_metrics (design §4): entry classes are
    the extremes of `classes`, so the M/D channels bridge 1:1 to 3c rounds
    (for 3 classes this reduces exactly to hier_metrics)."""
    lo, hi = int(classes[0]), int(classes[-1])
    entry = np.isin(y, [lo, hi])
    mi_m = _bin_mi(entry.astype(int),
                   np.clip(p_cor[:, 0] + p_cor[:, -1], 1e-9, 1 - 1e-9))
    if entry.sum() > 0 and len(np.unique(y[entry])) == 2:
        d = (y[entry] > 0).astype(int)
        denom = np.clip(p_cor[entry, 0] + p_cor[entry, -1], 1e-12, None)
        mi_d = _bin_mi(d, p_cor[entry, -1] / denom)
    else:
        mi_d = float("nan")

    def _auc(yb, s):
        return (float(roc_auc_score(yb, s))
                if 0 < yb.sum() < len(yb) else float("nan"))
    return (mi_m, mi_d,
            _auc((y == hi).astype(int), p_raw[:, -1]),
            _auc((y == lo).astype(int), p_raw[:, 0]))


def _close_cols(classes: np.ndarray, close_codes):
    return [int(np.where(classes == cc)[0][0]) for cc in close_codes]


def mi_x_channel(y: np.ndarray, p_cor: np.ndarray, classes: np.ndarray,
                 close_codes) -> float:
    """Exit channel (design §4, the round's primary hypothesis readout):
    on inner bars (y not in entry classes), X = 1{y in close classes},
    P(X) = P(close)/(P(close)+P(0)), binary MI on corrected probs."""
    if not close_codes:
        return float("nan")
    lo, hi = int(classes[0]), int(classes[-1])
    inner = ~np.isin(y, [lo, hi])
    if inner.sum() == 0:
        return float("nan")
    yi = y[inner]
    x = np.isin(yi, close_codes).astype(int)
    i0 = int(np.where(classes == 0)[0][0])
    p_close = p_cor[inner][:, _close_cols(classes, close_codes)].sum(axis=1)
    p0 = p_cor[inner][:, i0]
    return _bin_mi(x, p_close / np.clip(p_close + p0, 1e-12, None))


def mi_xd_channel(y: np.ndarray, p_cor: np.ndarray,
                  classes: np.ndarray, close_codes) -> float:
    """Exit-direction channel (5c only): close-long vs close-short binary MI
    on close bars."""
    if len(close_codes) != 2:
        return float("nan")
    cl = np.isin(y, close_codes)
    if cl.sum() == 0 or len(np.unique(y[cl])) < 2:
        return float("nan")
    ip1, im1 = _close_cols(classes, (1, -1))
    d = (y[cl] > 0).astype(int)
    denom = np.clip(p_cor[cl, ip1] + p_cor[cl, im1], 1e-12, None)
    return _bin_mi(d, p_cor[cl, ip1] / denom)


def auc_close(y: np.ndarray, p_raw: np.ndarray, classes: np.ndarray,
              close_codes) -> float:
    """Close-class OvR AUC (raw probs); 5c = nanmean over both classes."""
    if not close_codes:
        return float("nan")
    vals = []
    for cc in close_codes:
        j = int(np.where(classes == cc)[0][0])
        yb = (y == cc).astype(int)
        if 0 < yb.sum() < len(yb):
            vals.append(float(roc_auc_score(yb, p_raw[:, j])))
    return float(np.mean(vals)) if vals else float("nan")


def prec_recall_al(y: np.ndarray, pred: np.ndarray, classes: np.ndarray,
                   close_codes):
    """Entry/hold slots keep the legacy column semantics (m1/-entry, 0,
    p1/+entry); close classes are micro-pooled (direction-agnostic TP)."""
    lo, hi = int(classes[0]), int(classes[-1])
    out = {}
    # legacy key names so the shared TSV columns keep their slot semantics
    # (recall_-1 = -entry class, recall_1 = +entry class)
    for key, cc in (("-1", lo), ("0", 0), ("1", hi)):
        tp = int(((pred == cc) & (y == cc)).sum())
        out[f"recall_{key}"] = tp / max(int((y == cc).sum()), 1)
        out[f"prec_{key}"] = tp / max(int((pred == cc).sum()), 1)
    if close_codes:
        ct, cp = np.isin(y, close_codes), np.isin(pred, close_codes)
        tp = int((ct & cp).sum())
        out["recall_cl"] = tp / max(int(ct.sum()), 1)
        out["prec_cl"] = tp / max(int(cp.sum()), 1)
    else:
        out["recall_cl"] = out["prec_cl"] = float("nan")
    return out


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


def econ_argmax_al(pred: np.ndarray, r_te: np.ndarray, entry_level: int):
    """AL bridge readout: only entry classes (|pred| = entry_level) open a
    fixed-h trade; otherwise identical to econ_argmax."""
    trade = np.abs(pred) == entry_level
    n = int(trade.sum())
    if n < MIN_TRADES:
        return n, float("nan")
    net = float(np.mean(np.sign(pred[trade]) * r_te[trade]) * 1e4
                - EXEC_COST_BPS)
    return n, net


def econ_e2_form(pred: np.ndarray, r1_te: np.ndarray, form: str):
    """E2 with explicit close classes (design §5.2, frozen mapping):
    +-2 build/flip; 0 hold current; 4c code 1 forces flat from any position
    (flat -> free no-op); 5c close-long/-short only fire on the matching
    position, else treated as hold. 5bps per side on |dpos|, PnL over the
    r_1 stream, forced flat at window end. Returns legacy 5-tuple +
    per-round-trip net."""
    entry = 1 if form == "3c" else 2
    pos = np.empty(len(pred), dtype=np.float64)
    cur = 0.0
    for t, p in enumerate(pred):
        if p == entry:
            cur = 1.0
        elif p == -entry:
            cur = -1.0
        elif form == "4c" and p == 1:
            cur = 0.0
        elif form == "5c" and ((p == -1 and cur == 1.0)
                               or (p == 1 and cur == -1.0)):
            cur = 0.0
        pos[t] = cur
    r1 = np.nan_to_num(r1_te, nan=0.0)
    gross = float(np.sum(pos * r1) * 1e4)
    dpos = np.abs(np.diff(np.concatenate([[0.0], pos, [0.0]])))
    switches = float(dpos.sum())
    cost = float(E2_SIDE_BPS * switches)
    net = gross - cost
    tim = float(np.mean(pos != 0))
    rt_net = net / (switches / 2.0) if switches >= 2 else float("nan")
    return gross, cost, net, switches, tim, rt_net


# ---------------------------------------------------------------- null / posctrl
def null_bands(Xtr, ytr, Xte, yte, r_te, rng, tag="",
               classes: np.ndarray = CLASSES, close_codes=()):
    """K-class label-roll null x NULL_OFFSETS (W0, fast-HGB, cap 120k).
    Returns (mi_p95, |score_ic|_p95, x_mi_p95); the exit-channel band is a
    zero-cost by-product of the same null fits (nan when no close classes)."""
    def sub(X, y, r=None):
        if len(X) > NULL_CAP:
            s = rng.choice(len(X), size=NULL_CAP, replace=False)
            s.sort()
            return (X[s], y[s]) if r is None else (X[s], y[s], r[s])
        return (X, y) if r is None else (X, y, r)
    Xtr_s, ytr_s = sub(Xtr, ytr)
    Xte_s, yte_s, rte_s = sub(Xte, yte, r_te)
    n = len(ytr_s)
    mis, sics, xmis = [], [], []
    for j in range(NULL_OFFSETS):
        off = (j + 1) * n // (NULL_OFFSETS + 1)
        yroll = np.roll(ytr_s, off)
        if len(np.unique(yroll)) < 2:
            continue
        clf = HistGradientBoostingClassifier(random_state=j, **FAST_KW)
        clf.fit(Xtr_s, yroll)
        p = proba_full(clf, Xte_s, classes)
        mis.append(mi_lb_3class(yte_s, p, classes))
        sc = p[:, -1] - p[:, 0]
        if np.std(sc) > 0:
            sics.append(abs(float(spearmanr(sc, rte_s)[0])))
        if close_codes:
            xm = mi_x_channel(yte_s, p, classes, close_codes)
            if np.isfinite(xm):
                xmis.append(xm)
    mi95 = float(np.percentile(mis, 95))
    sic95 = float(np.percentile(sics, 95)) if sics else float("nan")
    x95 = float(np.percentile(xmis, 95)) if xmis else float("nan")
    print(f"    null[{tag}] n={len(mis)} mi_p95={mi95:+.5f} "
          f"sic_p95={sic95:.5f}"
          + (f" x_p95={x95:+.5f}" if close_codes else ""), flush=True)
    return mi95, sic95, x95


def posctrl_mi(Xtr, Xte, rng, max_iter, tag="", strict=False, n_classes=3):
    """K-quantile leak of a random feature column -> balanced K-class label;
    full-spec model must recover MI_LB ~ ln(K) (probe power check).

    Column draw retries until quantile cuts are non-degenerate (fixes the
    3class round's 3/15 ties->NaN cells: heavily tied columns collapse the
    cuts). strict=True (--posctrl-strict, w1v5 design §3 P2) additionally
    requires the TEST fold to keep all K classes (fixes the v5 round's
    residual 3/15 NaN cells: cross-window column drift drops a class on the
    test side). n_classes=3 keeps the frozen tercile path; 4/5 = actionlabel
    campaign (expect ~ln4/ln5)."""
    if n_classes == 3:
        def lab(X, j, cuts):
            y = np.zeros(len(X), dtype=np.int64)
            y[X[:, j] > cuts[1]] = 1
            y[X[:, j] <= cuts[0]] = -1
            return y
    else:
        def lab(X, j, cuts):
            # boundary-to-lower-bin convention, same as the tercile path
            return np.searchsorted(cuts, X[:, j], side="left").astype(np.int64)
    probs = [i / n_classes for i in range(1, n_classes)]
    j, cuts = -1, None
    for _ in range(30):
        j = int(rng.integers(Xtr.shape[1]))
        cuts = np.quantile(Xtr[:, j], probs)
        if np.std(Xtr[:, j]) > 0 and np.all(np.diff(cuts) > 0):
            if not strict or len(np.unique(lab(Xte, j, cuts))) == n_classes:
                break
    ytr, yte = lab(Xtr, j, cuts), lab(Xte, j, cuts)
    if len(np.unique(ytr)) < n_classes or len(np.unique(yte)) < n_classes:
        return float("nan")
    kw = dict(HGB_KW)
    kw["max_iter"] = max_iter
    clf = HistGradientBoostingClassifier(**kw)
    clf.fit(Xtr, ytr)
    kcl = CLASSES if n_classes == 3 else np.arange(n_classes)
    mi = mi_lb_3class(yte, proba_full(clf, Xte, kcl), kcl)
    print(f"    posctrl[{tag}] col={j} MI_LB={mi:+.4f} "
          f"(H(y)={entropy_nats(yte):.4f}, "
          f"ln{n_classes}={np.log(n_classes):.4f})", flush=True)
    return mi


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=(os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_3class", "results.tsv")
        if ps.SPEC is None
        else os.path.join(ps.SPEC.out_dir("3class"), "results.tsv")))
    ap.add_argument("--symbol", default=ps.PROBE_SYMBOL,
                    help="probe symbol (default btcusdt_1min keeps every "
                         "frozen literal; non-default loads "
                         "probe_symbols/{symbol}.yaml at import time)")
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
    ap.add_argument("--label-form", default=None, choices=list(FORM_CFG),
                    help="actionlabel campaign: 4c/5c action-type labels "
                         "(3c = explicit backfill rows in the new schema). "
                         "Default None = frozen legacy behavior, "
                         "byte-identical")
    args = ap.parse_args()

    arms = args.arms.split(",")
    cfg = PV_CFG[args.pv]
    form = args.label_form
    al = form is not None
    if al:
        assert args.hier_metrics, "--label-form requires --hier-metrics"
        assert args.pv in ("v3", "v5"), "--label-form supports pv v3/v5 only"
        assert arms == ["W0"], "--label-form is W0-only (L-3C05)"
    classes_arr = FORM_CFG[form]["classes"] if al else CLASSES
    close_codes = FORM_CFG[form]["close"] if al else ()
    if args.pv != "v3" and not al:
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
    if al:
        # bridge baseline = same-pv 3-class score_ic (design §7 G1/G2);
        # cells absent from the prior TSVs (e.g. c=20) -> nan
        prior = (load_prior_baseline_3c() if args.pv == "v3"
                 else load_prior_baseline_v5_3c())
    else:
        prior = (load_prior_baseline() if cfg["prior"] == "wf"
                 else load_prior_baseline_3c())
    r1 = forward_return(close, 1)

    out_columns = (COLUMNS + (HIER_COLUMNS if args.hier_metrics else [])
                   + (AL_COLUMNS if al else []))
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
                if al:
                    ytr = label_form(rtr[vtr], c, form)
                    yte = label_form(rte[vte], c, form)
                else:
                    ytr = label_3class(rtr[vtr], c)
                    yte = label_3class(rte[vte], c)
                if not args.posctrl_only:
                    null_tab[(h, c)] = null_bands(
                        Xtr_full[vtr], ytr, Xte_full[vte], yte, rte[vte],
                        rng, f"h{h} c{c}",
                        classes=classes_arr, close_codes=close_codes)
                pos_tab[(h, c)] = posctrl_mi(
                    Xtr_full[vtr], Xte_full[vte], rng, args.max_iter,
                    f"h{h} c{c}", strict=args.posctrl_strict,
                    n_classes=len(classes_arr))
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
                if al:
                    pr_ic = prior.get((h, c, k), float("nan"))
                    ytr = label_form(y_rtr, c, form)
                    yte = label_form(y_rte, c, form)
                else:
                    pr_ic = (prior.get((h, k), float("nan"))
                             if cfg["prior"] == "wf"
                             else prior.get((h, c, k), float("nan")))
                    ytr = label_3class(y_rtr, c)
                    yte = label_3class(y_rte, c)
                flat_tr = float((ytr == 0).mean())
                lo, hi = int(classes_arr[0]), int(classes_arr[-1])
                move_te = float(np.isin(yte, [lo, hi]).mean())
                cnt = np.array([(ytr == cc).sum() for cc in classes_arr],
                               dtype=np.float64)
                pi_ref = cnt / cnt.sum()
                for a in arms:
                    if al:
                        a_out = form.upper() + \
                            ("V5" if args.pv == "v5" else "V3")
                    elif args.allow_w1 and cfg["arm_label"]:
                        # w1v5 campaign labels: V5W0R (backfill rerun) / V5W1
                        a_out = cfg["arm_label"] + ("W0R" if a == "W0" else a)
                    else:
                        a_out = cfg["arm_label"] or a
                    if (a_out, h, c, k) in done:
                        continue
                    t1 = time.time()
                    rng = np.random.default_rng(SEED)
                    clf, n_eff = fit_arm(a, Xtr, ytr, hgb_kw, rng)
                    p_raw = proba_full(clf, Xte, classes_arr)
                    p_cor = prior_correct(p_raw, a, pi_ref)
                    score = p_cor[:, -1] - p_cor[:, 0]
                    score_raw = p_raw[:, -1] - p_raw[:, 0]
                    sic = float(spearmanr(score, y_rte)[0])
                    sic_raw = float(spearmanr(score_raw, y_rte)[0])
                    mi_r = mi_lb_3class(yte, p_raw, classes_arr)
                    mi_c = mi_lb_3class(yte, p_cor, classes_arr)
                    hy = entropy_nats(yte)
                    auc = macro_auc_ovr(yte, p_raw, classes_arr)
                    pred = classes_arr[np.argmax(p_raw, axis=1)]
                    if al:
                        pr = prec_recall_al(yte, pred, classes_arr,
                                            close_codes)
                        n_tr, net = econ_argmax_al(pred, y_rte, abs(hi))
                        n_top, net_q = econ_topq(
                            score, y_rte, np.isin(yte, [lo, hi]).astype(int))
                        g, co, net2, sw, tim, rt_net = econ_e2_form(
                            pred, r1_te, form)
                    else:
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
                        if al:
                            mi_m, mi_d, auc_p1, auc_m1 = hier_metrics_k(
                                yte, p_cor, p_raw, classes_arr)
                        else:
                            mi_m, mi_d, auc_p1, auc_m1 = hier_metrics(
                                yte, p_cor, p_raw)
                        row += [_f(mi_m, 5), _f(mi_d, 5),
                                _f(auc_p1, 5), _f(auc_m1, 5)]
                    if al:
                        mi_x = mi_x_channel(yte, p_cor, classes_arr,
                                            close_codes)
                        mi_xd = mi_xd_channel(yte, p_cor, classes_arr,
                                              close_codes)
                        acl = auc_close(yte, p_raw, classes_arr, close_codes)
                        if form == "5c":
                            sf = p_cor @ (classes_arr / 2.0)
                            sic_full = float(spearmanr(sf, y_rte)[0])
                        else:
                            sic_full = float("nan")
                        cpf = (float(np.isin(pred, close_codes).mean())
                               if close_codes else 0.0)
                        row += [_f(mi_x, 5), _f(mi_xd, 5), _f(acl, 5),
                                _f(sic_full, 5), _f(pr["recall_cl"]),
                                _f(pr["prec_cl"]), _f(cpf, 5),
                                _f(rt_net, 2),
                                _f(null_tab.get(
                                    (h, c), (float("nan"),) * 3)[2], 5)]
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
