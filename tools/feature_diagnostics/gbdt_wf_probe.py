"""BTC 1MIN × HGB walk-forward supervised probe (Layer 1, no RL).

Pre-registered design: autoresearch/btcusdt_1min_gbdt_wf/design.md (frozen
before first run — gates, fold geometry and hyperparams must NOT be changed
here without re-registration).

Grid: arm{A94,B47,C91} × horizon{1,5,30,60,240} × threshold{5,7,10}bps ×
fold{0..3} rolling walk-forward on the dev segment (2017-08 ~ 2021-12) of
``Datas/BTCUSDT_1min_v3.npy``. Frozen test (rows >= DEV_END) is never read.

Per cell:
  * HGB Regressor on continuous forward log-return -> IC / Rank IC
    (threshold-independent; fitted once per (arm,h,fold)).
  * two-stage cost-band decomposition (tw_1min_featfilter T003):
      y_activity  = 1{|r_h| > c}          (all rows)
      y_direction = 1{r_h > 0} | move     (move subset)
    -> AUC / MI_LB (Barber-Agakov) per stage + net_bps economic readout.
  * best_single = per-(h,fold) max |Spearman| over all 94 features on the
    fold's OOS test rows (gate baseline, arm-independent).

Null (label-roll x 20 offsets, fast-HGB, cap 120k) and positive control
(median-split feature leak, full HGB) are computed on arm A x fold 0 only
(cost-bounded pre-registration; see design.md §8).

Usage:
    uv run python tools/feature_diagnostics/gbdt_wf_probe.py \
        --out autoresearch/btcusdt_1min_gbdt_wf/gbdt_wf_results.tsv
    # smoke: --arms A --horizons 30 --thresholds 10 --folds 0 --max-iter 40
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
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.metrics import roc_auc_score, log_loss

# ---------------------------------------------------------------- frozen spec
NPY = os.path.join("Datas", "BTCUSDT_1min_v3.npy")
TXT = os.path.join("Datas", "BTCUSDT_1min_v3.txt")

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

HGB_KW = dict(max_depth=4, max_iter=400, learning_rate=0.03,
              l2_regularization=5.0, min_samples_leaf=40,
              early_stopping=False, random_state=42)
FAST_KW = dict(max_iter=60, learning_rate=0.1, max_leaf_nodes=15,
               l2_regularization=1.0, early_stopping=False)  # null refits
NULL_OFFSETS = 20
NULL_CAP = 120_000
SEED = 42

# B-arm drop list (47 cols) — verbatim from ablation_plan.md / design.md §2
B_DROP = """BB_Width_20, BB_Width_50, BB_Width_100, RSI_Momentum_20,
Momentum_Acceleration, BB_Position_Momentum_20, BB_Position_Momentum_50,
BB_Position_Momentum_100, Volatility_Ratio, Momentum_Bear_Regime,
Low_Position_vH20, Low_Position_20, MA_Distance_20, MA_Distance_50,
Open_Position_vH100, Low_Position_vH100, Low_Position_100, MA_Distance_100,
HL_Gap, Upper_Shadow, Lower_Shadow, Body, Gap_Volatility, Skew_State_20,
Kurt_State_20, Skew_State_50, Kurt_State_50, Skew_State_100, Kurt_State_100,
HL_Gap_x_Hurst, Regime_VolHigh_20, Regime_VolHigh_50, Regime_VolHigh_100,
Skew_HLC3_State_20, Kurt_HLC3_State_20, Skew_HLC3_State_50,
Kurt_HLC3_State_50, Skew_HLC3_State_100, Kurt_HLC3_State_100, MS_Range_1,
MS_Range_5, MS_Range_30, MS_Range_240, MS_Range_1440, weekday, hour,
minute"""
B_DROP = [c.strip() for c in B_DROP.replace("\n", " ").split(",")]
C_DROP = ["BB_Width_20", "BB_Width_50", "BB_Width_100"]

COLUMNS = ["arm", "n_feat", "horizon", "threshold_bps", "fold", "off_spec",
           "move_frac", "ic", "rank_ic", "best_single_rank_ic",
           "best_single_name", "auc_activity", "auc_direction",
           "mi_activity", "mi_direction", "mi_null_p95", "mi_posctrl",
           "net_bps",
           # additive extras (allowed by _common.md §2); spec columns above
           "n_pred_trades", "mi_null_p95_act", "mi_posctrl_act"]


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
    """log(C[t+h]/C[t]) within dev; rows without full dev-internal lookahead
    -> NaN (dropped downstream; labels never cross into frozen test)."""
    r = np.full(len(close), np.nan)
    r[:-h] = np.log(close[h:] / close[:-h])
    return r


def arm_indices(feat_names, arm: str) -> np.ndarray:
    drop = {"A": [], "B": B_DROP, "C": C_DROP}[arm]
    missing = [c for c in drop if c not in feat_names]
    assert not missing, f"drop cols not in cache: {missing}"
    keep = [i for i, c in enumerate(feat_names) if c not in set(drop)]
    return np.asarray(keep, dtype=np.int64)


# ---------------------------------------------------------------- metrics
def binary_entropy(y: np.ndarray) -> float:
    p = float(np.mean(y))
    if p <= 0 or p >= 1:
        return 0.0
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def mi_lb_binary(y_true: np.ndarray, proba1: np.ndarray) -> float:
    """Barber-Agakov lower bound: H(y) - CE, nats."""
    p = np.clip(proba1, 1e-9, 1 - 1e-9)
    ce = float(log_loss(y_true, p, labels=[0, 1]))
    return binary_entropy(y_true) - ce


def best_single_rank_ic(feats_te: np.ndarray, y: np.ndarray):
    """max |Spearman| over all feature columns on the fold test rows.

    Vectorized: rank columns (average ties) then Pearson on ranks.
    """
    df = pd.DataFrame(feats_te)
    rf = df.rank().to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank().to_numpy(dtype=np.float64)
    rf -= rf.mean(axis=0, keepdims=True)
    ry -= ry.mean()
    denom = np.sqrt((rf ** 2).sum(axis=0)) * np.sqrt((ry ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        ics = (rf * ry[:, None]).sum(axis=0) / denom
    ics = np.nan_to_num(ics, nan=0.0)
    j = int(np.argmax(np.abs(ics)))
    return float(np.abs(ics[j])), j


# ---------------------------------------------------------------- null / posctrl
def null_p95(Xtr, ytr, Xte, yte, rng, tag=""):
    """Label-roll null x NULL_OFFSETS on frozen features (design.md §8)."""
    def sub(X, y):
        if len(X) > NULL_CAP:
            s = rng.choice(len(X), size=NULL_CAP, replace=False)
            s.sort()
            return X[s], y[s]
        return X, y
    Xtr_s, ytr_s = sub(Xtr, ytr)
    Xte_s, yte_s = sub(Xte, yte)
    n = len(ytr_s)
    band = []
    for j in range(NULL_OFFSETS):
        off = (j + 1) * n // (NULL_OFFSETS + 1)
        yroll = np.roll(ytr_s, off)
        if len(np.unique(yroll)) < 2:
            continue
        clf = HistGradientBoostingClassifier(random_state=j, **FAST_KW)
        clf.fit(Xtr_s, yroll)
        band.append(mi_lb_binary(yte_s, clf.predict_proba(Xte_s)[:, 1]))
    band = [b for b in band if np.isfinite(b)]
    print(f"    null[{tag}] n={len(band)} p95={np.percentile(band, 95):+.5f} "
          f"max={max(band):+.5f}", flush=True)
    return float(np.percentile(band, 95))


def posctrl_mi(Xtr, Xte, rng, max_iter, tag=""):
    """Leak a median-split of a random feature column into the label; the
    full-spec model must recover MI_LB ~ H(y) (probe power check)."""
    j = int(rng.integers(Xtr.shape[1]))
    med = float(np.median(Xtr[:, j]))
    if not np.isfinite(med) or np.std(Xtr[:, j]) == 0:
        j, med = 0, float(np.median(Xtr[:, 0]))
    ytr = (Xtr[:, j] > med).astype(np.int64)
    yte = (Xte[:, j] > med).astype(np.int64)
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return float("nan")
    kw = dict(HGB_KW)
    kw["max_iter"] = max_iter
    clf = HistGradientBoostingClassifier(**kw)
    clf.fit(Xtr, ytr)
    mi = mi_lb_binary(yte, clf.predict_proba(Xte)[:, 1])
    print(f"    posctrl[{tag}] col={j} MI_LB={mi:+.4f} "
          f"(H(y)={binary_entropy(yte):.4f})", flush=True)
    return mi


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        "autoresearch", "btcusdt_1min_gbdt_wf", "gbdt_wf_results.tsv"))
    ap.add_argument("--arms", default="A,B,C")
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

    arm_idx = {a: arm_indices(feat_names, a) for a in arms}
    for a in arms:
        print(f"[arm {a}] n_feat={len(arm_idx[a])}", flush=True)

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

    # -------- phase 1: null + posctrl calibration (arm A, fold 0) ----------
    null_tab, pos_tab = {}, {}          # (h, c, stage) -> value
    if not args.skip_null and "A" in arms and 0 in folds:
        print("\n[phase 1] null / posctrl on arm A x fold 0", flush=True)
        tr, te = fold_rows(0)
        Xtr_full = feats[np.ix_(tr, arm_idx["A"])]
        Xte_full = feats[np.ix_(te, arm_idx["A"])]
        for h in horizons:
            r = forward_return(close, h)
            rtr, rte = r[tr], r[te]
            vtr, vte = np.isfinite(rtr), np.isfinite(rte)
            for c in thresholds:
                thr = c * 1e-4
                rng = np.random.default_rng(SEED + h * 100 + c)
                ya_tr = (np.abs(rtr[vtr]) > thr).astype(np.int64)
                ya_te = (np.abs(rte[vte]) > thr).astype(np.int64)
                Xa_tr, Xa_te = Xtr_full[vtr], Xte_full[vte]
                null_tab[(h, c, "act")] = null_p95(
                    Xa_tr, ya_tr, Xa_te, ya_te, rng, f"act h{h} c{c}")
                pos_tab[(h, c, "act")] = posctrl_mi(
                    Xa_tr, Xa_te, rng, args.max_iter, f"act h{h} c{c}")
                mtr, mte = ya_tr == 1, ya_te == 1
                yd_tr = (rtr[vtr][mtr] > 0).astype(np.int64)
                yd_te = (rte[vte][mte] > 0).astype(np.int64)
                null_tab[(h, c, "dir")] = null_p95(
                    Xa_tr[mtr], yd_tr, Xa_te[mte], yd_te, rng,
                    f"dir h{h} c{c}")
                pos_tab[(h, c, "dir")] = posctrl_mi(
                    Xa_tr[mtr], Xa_te[mte], rng, args.max_iter,
                    f"dir h{h} c{c}")

    # -------- phase 2: main grid -------------------------------------------
    print("\n[phase 2] main grid", flush=True)
    for h in horizons:
        r = forward_return(close, h)
        for k in folds:
            tr, te = fold_rows(k)
            rtr, rte = r[tr], r[te]
            vtr, vte = np.isfinite(rtr), np.isfinite(rte)
            y_tr, y_te = rtr[vtr], rte[vte]
            # best_single on ALL 94 features (arm-independent)
            bs_ic, bs_j = best_single_rank_ic(feats[te][vte], y_te)
            bs_name = feat_names[bs_j]
            print(f"  [h{h} f{k}] best_single {bs_name} |rIC|={bs_ic:.4f}",
                  flush=True)
            for a in arms:
                idx = arm_idx[a]
                Xtr = feats[np.ix_(tr, idx)][vtr]
                Xte = feats[np.ix_(te, idx)][vte]
                todo_c = [c for c in thresholds
                          if (a, h, c, k) not in done]
                if not todo_c:
                    continue
                t1 = time.time()
                reg = HistGradientBoostingRegressor(**hgb_kw)
                reg.fit(Xtr, y_tr)
                pred = reg.predict(Xte)
                ic = float(pearsonr(pred, y_te)[0])
                ric = float(spearmanr(pred, y_te)[0])
                print(f"    [{a} h{h} f{k}] reg ic={ic:+.4f} "
                      f"rank_ic={ric:+.4f} ({time.time()-t1:.0f}s)",
                      flush=True)
                for c in todo_c:
                    thr = c * 1e-4
                    t2 = time.time()
                    ya_tr = (np.abs(y_tr) > thr).astype(np.int64)
                    ya_te = (np.abs(y_te) > thr).astype(np.int64)
                    move_frac = float(ya_te.mean())
                    # activity stage
                    if len(np.unique(ya_tr)) < 2 or len(np.unique(ya_te)) < 2:
                        auc_a = mi_a = float("nan")
                        pa = np.zeros(len(Xte))
                    else:
                        ca = HistGradientBoostingClassifier(**hgb_kw)
                        ca.fit(Xtr, ya_tr)
                        pa = ca.predict_proba(Xte)[:, 1]
                        auc_a = float(roc_auc_score(ya_te, pa))
                        mi_a = mi_lb_binary(ya_te, pa)
                    # direction | move stage
                    mtr, mte = ya_tr == 1, ya_te == 1
                    yd_tr = (y_tr[mtr] > 0).astype(np.int64)
                    yd_te = (y_te[mte] > 0).astype(np.int64)
                    if (mtr.sum() < 200 or mte.sum() < 80
                            or len(np.unique(yd_tr)) < 2
                            or len(np.unique(yd_te)) < 2):
                        auc_d = mi_d = float("nan")
                        cd = None
                    else:
                        cd = HistGradientBoostingClassifier(**hgb_kw)
                        cd.fit(Xtr[mtr], yd_tr)
                        pd_move = cd.predict_proba(Xte[mte])[:, 1]
                        auc_d = float(roc_auc_score(yd_te, pd_move))
                        mi_d = mi_lb_binary(yd_te, pd_move)
                    # economic readout: trade where P(move)>0.5, sign from
                    # direction model, fixed 10bps round-trip cost
                    if cd is None:
                        net_bps, n_trades = float("nan"), 0
                    else:
                        trade = pa > 0.5
                        n_trades = int(trade.sum())
                        if n_trades == 0:
                            net_bps = float("nan")
                        else:
                            sgn = np.where(
                                cd.predict_proba(Xte[trade])[:, 1] > 0.5,
                                1.0, -1.0)
                            net_bps = float(
                                np.mean(sgn * y_te[trade]) * 1e4
                                - EXEC_COST_BPS)
                    off_spec = (a == "B" and h in (1, 240))
                    row = [a, len(idx), h, c, k, str(off_spec).lower(),
                           f"{move_frac:.4f}", f"{ic:+.5f}", f"{ric:+.5f}",
                           f"{bs_ic:.5f}", bs_name,
                           _f(auc_a), _f(auc_d), _f(mi_a, 5), _f(mi_d, 5),
                           _f(null_tab.get((h, c, "dir"), float("nan")), 5),
                           _f(pos_tab.get((h, c, "dir"), float("nan")), 5),
                           _f(net_bps, 3), n_trades,
                           _f(null_tab.get((h, c, "act"), float("nan")), 5),
                           _f(pos_tab.get((h, c, "act"), float("nan")), 5)]
                    with open(args.out, "a") as fh:
                        fh.write("\t".join(map(str, row)) + "\n")
                    print(f"    [{a} h{h} c{c} f{k}] mf={move_frac:.3f} "
                          f"aucA={auc_a:.4f} aucD={auc_d:.4f} "
                          f"miA={mi_a:+.5f} miD={mi_d:+.5f} "
                          f"net={net_bps:+.2f}bps n={n_trades} "
                          f"({time.time()-t2:.0f}s)", flush=True)
    print(f"\n[done] total {(time.time()-t0)/60:.1f} min", flush=True)


def _f(x, nd=4):
    return "nan" if not np.isfinite(x) else f"{x:+.{nd}f}"


if __name__ == "__main__":
    sys.exit(main())
