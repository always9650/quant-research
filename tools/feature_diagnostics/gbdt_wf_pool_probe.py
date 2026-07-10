"""Crypto 1MIN pooled × HGB walk-forward supervised probe (Layer 1, no RL).

Pre-registered design: autoresearch/crypto_1min_gbdt_wf_pool/design.md (frozen
before first run — gates, fold geometry, entry rule and hyperparams must NOT
be changed here without re-registration).

Inherits the full frozen spec of the previous BTC-only round
(autoresearch/btcusdt_1min_gbdt_wf/design.md): arms A94/B47/C91, h∈{1,5,30,
60,240}, c∈{5,7,10}bps, two-stage activity/direction decomposition, HGB
hyperparams, 10bps round-trip cost, label-roll null ×20 + posctrl. The single
new variable is the observation universe: 9 symbols pooled per calendar fold
window (per-symbol labels computed on each symbol's own continuous series —
L-FF01 — then concatenated).

Universes / scopes per (arm, h, [c,] fold):
  * P_full pooled  — all in-fold symbols, train+eval (main readout, gates)
  * P_full btc     — same model, eval on the BTC test slice (Δ_BTC anchor)
  * P_full sym:*   — same model, per-symbol eval slices  -> persym tsv
  * P_fix pooled_fix — regressor retrained on the fixed all-4-fold subset
    (composition-invariant decay readout; classifier stages not run)

This is a NEW file: the previous-round tool gbdt_wf_probe.py is untouched
(its default BTC-only behaviour is preserved by construction).

Usage (repo root, background):
    uv run python tools/feature_diagnostics/gbdt_wf_pool_probe.py \
        --out-dir autoresearch/crypto_1min_gbdt_wf_pool
    # smoke: --arms A --horizons 30 --thresholds 10 --folds 0 --max-iter 40 --skip-null
"""
from __future__ import annotations

import argparse
import json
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
DATAS = "Datas"
SYMBOLS = ["ADA", "AVAX", "BNB", "BTC", "DOGE", "ETH", "SOL", "TRX", "XRP"]
REF_TXT = os.path.join(DATAS, "BTCUSDT_1min_v3.txt")

HEAD_DROP = 5000
FROZEN_TS = int(pd.Timestamp("2022-01-01 00:00:00").timestamp())

# design.md §3 — calendar fold windows (UTC, closed intervals)
FOLD_WINDOWS = [
    ("2017-08-20 17:00", "2018-07-08 20:30", "2018-07-09 20:31", "2018-09-27 17:10"),
    ("2018-09-23 10:13", "2019-08-10 00:23", "2019-08-11 00:24", "2019-10-30 05:03"),
    ("2019-10-25 22:06", "2020-09-10 04:10", "2020-09-11 04:11", "2020-11-30 00:50"),
    ("2020-11-25 17:53", "2021-10-12 03:17", "2021-10-13 03:18", "2021-12-31 23:57"),
]
FOLDS = list(range(4))
TRAIN_COV_MIN, TEST_COV_MIN = 0.50, 0.99   # design.md §4 entry rule

# Frozen pool (design.md §12, produced by pool_phase_a.py validate).
# The probe re-derives the pool from the entry rule at runtime and asserts
# equality — a mismatch means data or spec drift: abort.
FROZEN_POOL: dict | None = {
    0: ["BNB", "BTC", "ETH"],
    1: ["ADA", "BNB", "BTC", "ETH", "TRX", "XRP"],
    2: ["ADA", "BNB", "BTC", "DOGE", "ETH", "TRX", "XRP"],
    3: ["ADA", "AVAX", "BNB", "BTC", "DOGE", "ETH", "SOL", "TRX", "XRP"],
}
FIX_SUBSET: list | None = ["BNB", "BTC", "ETH"]   # present in all 4 folds

HORIZONS = [1, 5, 30, 60, 240]
THRESHOLDS_BPS = [5, 7, 10]
EXEC_COST_BPS = 10.0

HGB_KW = dict(max_depth=4, max_iter=400, learning_rate=0.03,
              l2_regularization=5.0, min_samples_leaf=40,
              early_stopping=False, random_state=42)
FAST_KW = dict(max_iter=60, learning_rate=0.1, max_leaf_nodes=15,
               l2_regularization=1.0, early_stopping=False)
NULL_OFFSETS = 20
NULL_CAP = 120_000
SEED = 42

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

POOL_COLUMNS = ["universe", "scope", "arm", "n_feat", "horizon",
                "threshold_bps", "fold", "off_spec", "n_symbols",
                "n_train_rows", "n_test_rows", "move_frac", "ic", "rank_ic",
                "best_single_rank_ic", "best_single_name", "auc_activity",
                "auc_direction", "mi_activity", "mi_direction",
                "mi_null_p95", "mi_posctrl", "net_bps", "n_pred_trades",
                "mi_null_p95_act", "mi_posctrl_act"]
PERSYM_COLUMNS = ["universe", "arm", "horizon", "threshold_bps", "fold",
                  "symbol", "n_test_rows", "move_frac", "ic", "rank_ic",
                  "best_single_rank_ic", "best_single_name", "auc_activity",
                  "auc_direction", "mi_activity", "mi_direction", "net_bps",
                  "n_pred_trades"]

BTC_EXPECT = dict(train=460_000, test=115_000)   # previous-round geometry


# ---------------------------------------------------------------- data layer
class SymData:
    def __init__(self, sym: str, ref_names):
        stem = f"{sym}USDT_1min_v3"
        names = [l.strip() for l in
                 open(os.path.join(DATAS, f"{stem}.txt")).read().splitlines()
                 if l.strip()]
        assert names == ref_names, f"{sym}: v3 txt differs from BTC reference"
        self.arr = np.load(os.path.join(DATAS, f"{stem}.npy"), mmap_mode="r")
        assert self.arr.shape[1] == 99, (sym, self.arr.shape)
        self.dates = np.asarray(self.arr[:, 0], dtype=np.int64)
        self.close = np.asarray(self.arr[:, 4], dtype=np.float64)

    def window_rows(self, s_ts: int, e_ts: int):
        lo = int(np.searchsorted(self.dates, s_ts, side="left"))
        hi = int(np.searchsorted(self.dates, e_ts, side="right"))
        return max(lo, HEAD_DROP), hi

    def feats(self, lo: int, hi: int) -> np.ndarray:
        return np.asarray(self.arr[lo:hi, 5:], dtype=np.float32)

    def fwd_return_slice(self, h: int, lo: int, hi: int) -> np.ndarray:
        """r_h on this symbol's own continuous series (L-FF01), NaN where the
        lookahead leaves the series or crosses into frozen test (>=2022)."""
        n = len(self.close)
        r = np.full(hi - lo, np.nan)
        end = min(hi, n - h)
        if end > lo:
            seg = slice(lo, end)
            r[:end - lo] = np.log(self.close[lo + h:end + h] / self.close[seg])
            bad = self.dates[lo + h:end + h] >= FROZEN_TS
            r[:end - lo][bad] = np.nan
        return r


def window_ts(k: int):
    trs, tre, tes, tee = FOLD_WINDOWS[k]
    return tuple(int(pd.Timestamp(x).timestamp()) for x in (trs, tre, tes, tee))


def derive_pool(data: dict):
    pool = {}
    for k in FOLDS:
        trs, tre, tes, tee = window_ts(k)
        members = []
        for sym in SYMBOLS:
            d = data[sym]
            covs = []
            for (s, e) in ((trs, tre), (tes, tee)):
                lo, hi = d.window_rows(s, e)
                covs.append(max(0, hi - lo) / ((e - s) // 60 + 1))
            if covs[0] >= TRAIN_COV_MIN and covs[1] >= TEST_COV_MIN:
                members.append(sym)
        pool[k] = members
    fix = sorted(set.intersection(*[set(pool[k]) for k in FOLDS]))
    return pool, fix


# ---------------------------------------------------------------- metrics
def binary_entropy(y):
    p = float(np.mean(y))
    if p <= 0 or p >= 1:
        return 0.0
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def mi_lb_binary(y_true, proba1):
    p = np.clip(proba1, 1e-9, 1 - 1e-9)
    ce = float(log_loss(y_true, p, labels=[0, 1]))
    return binary_entropy(y_true) - ce


def best_single_rank_ic(feats_te, y):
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


def reg_scores(pred, y):
    if len(y) < 100:
        return float("nan"), float("nan")
    return float(pearsonr(pred, y)[0]), float(spearmanr(pred, y)[0])


# ---------------------------------------------------------------- null / posctrl
def null_p95(Xtr, ytr, Xte, yte, rng, tag=""):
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


def _f(x, nd=4):
    try:
        return "nan" if not np.isfinite(x) else f"{x:+.{nd}f}"
    except TypeError:
        return "nan"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(
        "autoresearch", "crypto_1min_gbdt_wf_pool"))
    ap.add_argument("--arms", default="A,B,C")
    ap.add_argument("--horizons", default=",".join(map(str, HORIZONS)))
    ap.add_argument("--thresholds", default=",".join(map(str, THRESHOLDS_BPS)))
    ap.add_argument("--folds", default=",".join(map(str, FOLDS)))
    ap.add_argument("--max-iter", type=int, default=HGB_KW["max_iter"],
                    help="override for smoke tests ONLY (frozen spec = 400)")
    ap.add_argument("--skip-null", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="skip units whose pooled-scope rows already exist")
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

    pool_tsv = os.path.join(args.out_dir, "pool_results.tsv")
    persym_tsv = os.path.join(args.out_dir, "persym_results.tsv")
    null_json = os.path.join(args.out_dir, "null_calibration.json")
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    ref_names = [l.strip() for l in open(REF_TXT).read().splitlines()
                 if l.strip()]
    feat_names = ref_names[5:]
    assert len(feat_names) == 94, len(feat_names)
    data = {s: SymData(s, ref_names) for s in SYMBOLS}
    print(f"[load] 9 symbols mmapped ({time.time()-t0:.0f}s)", flush=True)

    pool, fix = derive_pool(data)
    print(f"[pool] derived: { {k: v for k, v in pool.items()} } fix={fix}",
          flush=True)
    if FROZEN_POOL is not None:
        assert pool == FROZEN_POOL and fix == FIX_SUBSET, \
            f"pool drift vs design.md §12: {pool} / {fix}"
    else:
        print("[WARN] FROZEN_POOL not pasted yet — smoke mode only",
              flush=True)

    # BTC geometry must reproduce the previous round exactly
    for k in FOLDS:
        trs, tre, tes, tee = window_ts(k)
        d = data["BTC"]
        ntr = np.subtract(*d.window_rows(trs, tre)[::-1])
        nte = np.subtract(*d.window_rows(tes, tee)[::-1])
        assert (ntr, nte) == (BTC_EXPECT["train"], BTC_EXPECT["test"]), \
            f"BTC fold {k} geometry {ntr}/{nte} != 460000/115000"
    print("[geom] BTC fold geometry reproduces previous round", flush=True)

    arm_idx = {}
    for a in arms:
        drop = {"A": [], "B": B_DROP, "C": C_DROP}[a]
        missing = [c for c in drop if c not in feat_names]
        assert not missing, f"drop cols not in cache: {missing}"
        arm_idx[a] = np.asarray(
            [i for i, c in enumerate(feat_names) if c not in set(drop)],
            dtype=np.int64)
        print(f"[arm {a}] n_feat={len(arm_idx[a])}", flush=True)

    done_pool, done_fix = set(), set()
    if args.resume and os.path.exists(pool_tsv):
        prev = pd.read_csv(pool_tsv, sep="\t")
        for r in prev.itertuples():
            key = (r.arm, int(r.horizon), int(r.threshold_bps), int(r.fold))
            if r.scope == "pooled":
                done_pool.add(key)
            elif r.scope == "pooled_fix":
                done_fix.add(key)
        print(f"[resume] pooled={len(done_pool)} fix={len(done_fix)} done",
              flush=True)
    for path, cols in ((pool_tsv, POOL_COLUMNS), (persym_tsv, PERSYM_COLUMNS)):
        if not os.path.exists(path):
            with open(path, "w") as fh:
                fh.write("\t".join(cols) + "\n")

    def wrow(path, row):
        with open(path, "a") as fh:
            fh.write("\t".join(map(str, row)) + "\n")

    # ---------------- fold-block assembly helpers --------------------------
    def fold_blocks(k, members):
        trs, tre, tes, tee = window_ts(k)
        blk = {}
        for sym in members:
            d = data[sym]
            a, b = d.window_rows(trs, tre)
            c_, e = d.window_rows(tes, tee)
            blk[sym] = dict(tr=(a, b), te=(c_, e),
                            Xtr=d.feats(a, b), Xte=d.feats(c_, e))
        return blk

    def assemble(blk, members, h, which):
        Xs, ys, ids = [], [], []
        for si, sym in enumerate(members):
            d = data[sym]
            lo, hi = blk[sym][which if which in ("tr", "te") else "tr"]
            r = d.fwd_return_slice(h, lo, hi)
            v = np.isfinite(r)
            X = blk[sym]["Xtr" if which == "tr" else "Xte"]
            Xs.append(X[v])
            ys.append(r[v])
            ids.append(np.full(int(v.sum()), si, dtype=np.int16))
        return (np.concatenate(Xs), np.concatenate(ys),
                np.concatenate(ids))

    # ---------------- phase 1: null / posctrl (P_full, arm A, fold 0) ------
    null_tab, pos_tab = {}, {}
    if os.path.exists(null_json):
        cached = json.load(open(null_json))
        null_tab = {tuple(json.loads(k)): v for k, v in cached["null"].items()}
        pos_tab = {tuple(json.loads(k)): v for k, v in cached["pos"].items()}
        print(f"[phase 1] loaded cached null table ({len(null_tab)})",
              flush=True)
    elif not args.skip_null and "A" in arms and 0 in folds:
        print("\n[phase 1] null / posctrl on P_full arm A x fold 0",
              flush=True)
        members = pool[0]
        blk = fold_blocks(0, members)
        for h in horizons:
            Xtr, rtr, _ = assemble(blk, members, h, "tr")
            Xte, rte, _ = assemble(blk, members, h, "te")
            for c in thresholds:
                thr = c * 1e-4
                rng = np.random.default_rng(SEED + h * 100 + c)
                ya_tr = (np.abs(rtr) > thr).astype(np.int64)
                ya_te = (np.abs(rte) > thr).astype(np.int64)
                null_tab[(h, c, "act")] = null_p95(
                    Xtr, ya_tr, Xte, ya_te, rng, f"act h{h} c{c}")
                pos_tab[(h, c, "act")] = posctrl_mi(
                    Xtr, Xte, rng, args.max_iter, f"act h{h} c{c}")
                mtr, mte = ya_tr == 1, ya_te == 1
                yd_tr = (rtr[mtr] > 0).astype(np.int64)
                yd_te = (rte[mte] > 0).astype(np.int64)
                null_tab[(h, c, "dir")] = null_p95(
                    Xtr[mtr], yd_tr, Xte[mte], yd_te, rng, f"dir h{h} c{c}")
                pos_tab[(h, c, "dir")] = posctrl_mi(
                    Xtr[mtr], Xte[mte], rng, args.max_iter, f"dir h{h} c{c}")
            del Xtr, Xte, rtr, rte
        json.dump({"null": {json.dumps(list(k)): v
                            for k, v in null_tab.items()},
                   "pos": {json.dumps(list(k)): v
                           for k, v in pos_tab.items()}},
                  open(null_json, "w"))
        del blk

    # ---------------- phase 2: main grid ------------------------------------
    print("\n[phase 2] main grid", flush=True)
    for k in folds:
        members = pool[k]
        fix_here = [s for s in members if s in (FIX_SUBSET or fix)]
        fix_is_pool = set(fix_here) == set(members)
        blk = fold_blocks(k, members)
        print(f"\n[fold {k}] pool={members} fix≡pool={fix_is_pool}",
              flush=True)
        for h in horizons:
            todo_any = any((a, h, c, k) not in done_pool
                           for a in arms for c in thresholds) or \
                any((a, h, 0, k) not in done_fix for a in arms)
            if not todo_any:
                continue
            Xtr, y_tr, id_tr = assemble(blk, members, h, "tr")
            Xte, y_te, id_te = assemble(blk, members, h, "te")
            btc_i = members.index("BTC")
            m_btc = id_te == btc_i
            fix_tr = np.isin(id_tr, [members.index(s) for s in fix_here])
            fix_te = np.isin(id_te, [members.index(s) for s in fix_here])
            t1 = time.time()
            # pooled + per-symbol best_single (arm-independent, all 94 feats)
            bs_ic, bs_j = best_single_rank_ic(Xte, y_te)
            bs_name = feat_names[bs_j]
            bs_sym = {}
            for si, sym in enumerate(members):
                m = id_te == si
                b_ic, b_j = best_single_rank_ic(Xte[m], y_te[m])
                bs_sym[sym] = (b_ic, feat_names[b_j])
            print(f"  [h{h} f{k}] pooled best_single {bs_name} "
                  f"|rIC|={bs_ic:.4f} ({time.time()-t1:.0f}s) "
                  f"n_tr={len(y_tr):,} n_te={len(y_te):,}", flush=True)
            for a in arms:
                idx = arm_idx[a]
                todo_c = [c for c in thresholds
                          if (a, h, c, k) not in done_pool]
                need_fix = (a, h, 0, k) not in done_fix
                if not todo_c and not need_fix:
                    continue
                Xtr_a = Xtr[:, idx]
                Xte_a = Xte[:, idx]
                off_spec = (a == "B" and h in (1, 240))
                # ---- P_full regressor ---------------------------------
                t1 = time.time()
                reg = HistGradientBoostingRegressor(**hgb_kw)
                reg.fit(Xtr_a, y_tr)
                pred = reg.predict(Xte_a)
                ic_p, ric_p = reg_scores(pred, y_te)
                ic_b, ric_b = reg_scores(pred[m_btc], y_te[m_btc])
                print(f"    [{a} h{h} f{k}] pooled rank_ic={ric_p:+.4f} "
                      f"btc rank_ic={ric_b:+.4f} ({time.time()-t1:.0f}s)",
                      flush=True)
                sym_reg = {}
                for si, sym in enumerate(members):
                    m = id_te == si
                    sym_reg[sym] = reg_scores(pred[m], y_te[m])
                # ---- P_fix regressor ----------------------------------
                if need_fix:
                    if fix_is_pool:
                        pred_fx, ic_fx, ric_fx = pred, ic_p, ric_p
                        n_fx_tr = len(y_tr)
                    else:
                        regf = HistGradientBoostingRegressor(**hgb_kw)
                        regf.fit(Xtr_a[fix_tr], y_tr[fix_tr])
                        pred_fx = regf.predict(Xte_a[fix_te])
                        ic_fx, ric_fx = reg_scores(pred_fx, y_te[fix_te])
                        n_fx_tr = int(fix_tr.sum())
                        del regf
                    bs_fx, bs_fx_j = best_single_rank_ic(
                        Xte[fix_te], y_te[fix_te])
                    wrow(pool_tsv, [
                        "fix", "pooled_fix", a, len(idx), h, 0, k,
                        str(off_spec).lower(), len(fix_here), n_fx_tr,
                        int(fix_te.sum()), "nan", _f(ic_fx, 5), _f(ric_fx, 5),
                        f"{bs_fx:.5f}", feat_names[bs_fx_j],
                        "nan", "nan", "nan", "nan", "nan", "nan", "nan", 0,
                        "nan", "nan"])
                    y_fx = y_te[fix_te]
                    id_fx = id_te[fix_te]
                    for si, sym in enumerate(members):
                        if sym not in fix_here:
                            continue
                        m = id_fx == si
                        ics, rics = reg_scores(pred_fx[m], y_fx[m])
                        wrow(persym_tsv, [
                            "fix", a, h, 0, k, sym, int(m.sum()), "nan",
                            _f(ics, 5), _f(rics, 5),
                            f"{bs_sym[sym][0]:.5f}", bs_sym[sym][1],
                            "nan", "nan", "nan", "nan", "nan", 0])
                    done_fix.add((a, h, 0, k))
                    if not fix_is_pool:
                        del pred_fx
                # ---- P_full two-stage classifiers per threshold --------
                for c in todo_c:
                    thr = c * 1e-4
                    t2 = time.time()
                    ya_tr = (np.abs(y_tr) > thr).astype(np.int64)
                    ya_te = (np.abs(y_te) > thr).astype(np.int64)
                    if len(np.unique(ya_tr)) < 2 or len(np.unique(ya_te)) < 2:
                        pa = np.zeros(len(Xte_a))
                        ca = None
                    else:
                        ca = HistGradientBoostingClassifier(**hgb_kw)
                        ca.fit(Xtr_a, ya_tr)
                        pa = ca.predict_proba(Xte_a)[:, 1]
                    mtr = ya_tr == 1
                    yd_tr = (y_tr[mtr] > 0).astype(np.int64)
                    cd = None
                    if (mtr.sum() >= 200 and len(np.unique(yd_tr)) >= 2):
                        cd = HistGradientBoostingClassifier(**hgb_kw)
                        cd.fit(Xtr_a[mtr], yd_tr)
                    pd_all = (cd.predict_proba(Xte_a)[:, 1]
                              if cd is not None else None)

                    def scope_metrics(m):
                        """metrics on a boolean test-row mask"""
                        y_s, ya_s, pa_s = y_te[m], ya_te[m], pa[m]
                        move_frac = float(ya_s.mean()) if len(ya_s) else float("nan")
                        auc_a = mi_a = float("nan")
                        if ca is not None and len(np.unique(ya_s)) == 2:
                            auc_a = float(roc_auc_score(ya_s, pa_s))
                            mi_a = mi_lb_binary(ya_s, pa_s)
                        auc_d = mi_d = float("nan")
                        if cd is not None:
                            mm = ya_s == 1
                            yd_s = (y_s[mm] > 0).astype(np.int64)
                            if mm.sum() >= 80 and len(np.unique(yd_s)) == 2:
                                pd_s = pd_all[m][mm]
                                auc_d = float(roc_auc_score(yd_s, pd_s))
                                mi_d = mi_lb_binary(yd_s, pd_s)
                        net, ntr_ = float("nan"), 0
                        if cd is not None:
                            trade = pa_s > 0.5
                            ntr_ = int(trade.sum())
                            if ntr_ > 0:
                                sgn = np.where(pd_all[m][trade] > 0.5,
                                               1.0, -1.0)
                                net = float(np.mean(sgn * y_s[trade]) * 1e4
                                            - EXEC_COST_BPS)
                        return move_frac, auc_a, auc_d, mi_a, mi_d, net, ntr_

                    # per-symbol rows first, btc row, pooled row last
                    for si, sym in enumerate(members):
                        m = id_te == si
                        mf, aa, ad, ma, md, net, ntr_ = scope_metrics(m)
                        wrow(persym_tsv, [
                            "full", a, h, c, k, sym, int(m.sum()),
                            f"{mf:.4f}", _f(sym_reg[sym][0], 5),
                            _f(sym_reg[sym][1], 5),
                            f"{bs_sym[sym][0]:.5f}", bs_sym[sym][1],
                            _f(aa), _f(ad), _f(ma, 5), _f(md, 5),
                            _f(net, 3), ntr_])
                    mf, aa, ad, ma, md, net, ntr_ = scope_metrics(m_btc)
                    wrow(pool_tsv, [
                        "full", "btc", a, len(idx), h, c, k,
                        str(off_spec).lower(), len(members), len(y_tr),
                        int(m_btc.sum()), f"{mf:.4f}", _f(ic_b, 5),
                        _f(ric_b, 5),
                        f"{bs_sym['BTC'][0]:.5f}", bs_sym["BTC"][1],
                        _f(aa), _f(ad), _f(ma, 5), _f(md, 5),
                        _f(null_tab.get((h, c, "dir"), float("nan")), 5),
                        _f(pos_tab.get((h, c, "dir"), float("nan")), 5),
                        _f(net, 3), ntr_,
                        _f(null_tab.get((h, c, "act"), float("nan")), 5),
                        _f(pos_tab.get((h, c, "act"), float("nan")), 5)])
                    m_all = np.ones(len(y_te), dtype=bool)
                    mf, aa, ad, ma, md, net, ntr_ = scope_metrics(m_all)
                    wrow(pool_tsv, [
                        "full", "pooled", a, len(idx), h, c, k,
                        str(off_spec).lower(), len(members), len(y_tr),
                        len(y_te), f"{mf:.4f}", _f(ic_p, 5), _f(ric_p, 5),
                        f"{bs_ic:.5f}", bs_name,
                        _f(aa), _f(ad), _f(ma, 5), _f(md, 5),
                        _f(null_tab.get((h, c, "dir"), float("nan")), 5),
                        _f(pos_tab.get((h, c, "dir"), float("nan")), 5),
                        _f(net, 3), ntr_,
                        _f(null_tab.get((h, c, "act"), float("nan")), 5),
                        _f(pos_tab.get((h, c, "act"), float("nan")), 5)])
                    done_pool.add((a, h, c, k))
                    print(f"    [{a} h{h} c{c} f{k}] pooled mf={mf:.3f} "
                          f"aucA={aa:.4f} aucD={ad:.4f} net={net:+.2f}bps "
                          f"n={ntr_} ({time.time()-t2:.0f}s)", flush=True)
                    del ca, cd, pd_all
                del Xtr_a, Xte_a, reg, pred
            del Xtr, Xte, y_tr, y_te, id_tr, id_te
        del blk
    print(f"\n[done] total {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
