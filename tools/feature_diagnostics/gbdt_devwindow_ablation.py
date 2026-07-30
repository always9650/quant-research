"""Dev-face training-window-length ablation (user-proposed, 2026-07-29).

Question: does a LONGER (expanding) training window beat the frozen
per-fold rolling 460k window? Comparison lives entirely INSIDE the dev
period (pre-2022) so the frozen test is not touched again:

  fold k in {1,2,3}:
    CONTROL  = original fold-k model (published npz stream, train =
               fold-k inner-train 343,560 bars) at tau literal
               tau(pi_bar) = {1: 0.475, 2: 0.645, 3: 0.645}
    EXPANDED = one HGB C00 fit on ALL data from row HEAD_DROP (2017-08)
               up to fold-k test start - PURGE, minus the SAME final
               115,000-bar inner-val (identical inner-val rows as the
               original fold); tau re-derived via the frozen R-CT01
               recipe (isotonic on inner-val, pi_bar = 0.5107 frozen).
    readout  = fold-k original test window (same rows as npz pos):
               p_side bins (0.60+, 0.05 steps): n / hit / hit_c;
               at tau: n_live, bar hit, cluster-dedup med/mean net@mk2.

Fold 0 has no expandable past -> excluded. HGB hyperparams stay the C00
literal (part of the arm definition; not re-tuned for the larger n).
Dev test faces have been consumed repeatedly by the saga — this is a
named diagnostic, not an OOS claim.

Usage:  uv run python tools/feature_diagnostics/gbdt_devwindow_ablation.py
"""
from __future__ import annotations

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbdt_3class_probe as g3
import gbdt_execdom_probe as x10
import gbdt_hgbparam_probe as h7
import gbdt_labelcalib_probe as lc

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_frozen_test")
P_BIN = os.path.join(OUT_DIR, "results_devwin_bins.tsv")
P_TAU = os.path.join(OUT_DIR, "results_devwin_tau.tsv")

H = 60
PI_BAR = 0.5107
TAU_CTRL = {1: 0.475, 2: 0.645, 3: 0.645}
BINS = [(0.60, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 0.80),
        (0.80, 0.85), (0.85, 1.001)]
BIN_COLS = ["fold", "arm", "bin", "n_bars", "hit", "hit_c",
            "gross_mean_bps"]
TAU_COLS = ["fold", "arm", "train_bars", "tau", "n_live", "hit_live",
            "n_clu", "clu_med_mk2", "clu_mean_mk2"]


def bin_rows(fold, arm, ps, sgn, r):
    rows = []
    for lo, hi in BINS:
        m = (ps >= lo) & (ps < hi) & (sgn != 0) & np.isfinite(r)
        n = int(m.sum())
        lab = f"[{lo:.2f},{hi if hi <= 1 else 1.00:.2f})"
        if n == 0:
            rows.append([f"f{fold}", arm, lab, 0, "nan", "nan", "nan"])
            continue
        s, rv = sgn[m].astype(np.float64), r[m]
        mv = np.sign(rv) != 0
        hit = float((s[mv] == np.sign(rv[mv])).mean()) if mv.any() \
            else float("nan")
        big = np.abs(rv) >= lc.C_BPS * 1e-4
        hit_c = float((s[big] == np.sign(rv[big])).mean()) if big.any() \
            else float("nan")
        rows.append([f"f{fold}", arm, lab, n, g3._f(hit, 4),
                     g3._f(hit_c, 4),
                     g3._f(float((s * rv).mean() * 1e4), 2)])
    return rows


def tau_row(fold, arm, n_train, tau, ps, sgn, r, pos):
    if not np.isfinite(tau):
        return [f"f{fold}", arm, n_train, "nan", 0, "nan", 0, "nan", "nan"]
    live = (ps >= tau) & (sgn != 0) & np.isfinite(r)
    n_live = int(live.sum())
    s, rv, pv = sgn[live].astype(np.float64), r[live], pos[live]
    mv = np.sign(rv) != 0
    hit = float((s[mv] == np.sign(rv[mv])).mean()) if mv.any() \
        else float("nan")
    if n_live:
        first = np.concatenate([[True], np.diff(pv) > 1])
        net = s[first] * rv[first] * 1e4 - 2.0
        med, mean = float(np.median(net)), float(np.mean(net))
        n_clu = int(first.sum())
    else:
        med = mean = float("nan")
        n_clu = 0
    return [f"f{fold}", arm, n_train, g3._f(tau, 3), n_live,
            g3._f(hit, 4), n_clu, g3._f(med, 2), g3._f(mean, 2)]


def derive_tau(p_iv, r_iv):
    _, sgn_iv, ps_iv = x10.coord_streams(p_iv)
    lab_iv = g3.label_3class(r_iv, lc.C_BPS)
    live = sgn_iv != 0
    iso = lc.fit_iso(ps_iv[live].astype(np.float64),
                     (lab_iv[live] == sgn_iv[live]).astype(np.float64))
    return lc.iso_inverse(iso, PI_BAR)


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier

    arr = x10.v3_arr()
    close_dev = np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64)
    r60 = g3.forward_return(close_dev, H)
    y = g3.label_3class(np.nan_to_num(r60), lc.C_BPS)

    bin_out, tau_out = [], []
    for k in (1, 2, 3):
        tr, te = g3.fold_rows(k)
        ts_row = int(te[0])
        z = x10.load_npz(H, k)
        pos_te = z["pos"]
        r_te = x10.r64_at(arr, pos_te, H)

        # ---- control: published npz stream at tau literal
        _, sgn_c, ps_c = x10.coord_streams(z["p"])
        bin_out += bin_rows(k, "ctrl460k", ps_c, sgn_c, r_te)
        tau_out.append(tau_row(k, "ctrl460k", h7.INNER_TRAIN, TAU_CTRL[k],
                               ps_c, sgn_c, r_te, pos_te))
        print(f"[f{k}] control done", flush=True)

        # ---- expanded: train from HEAD_DROP, same inner-val rows
        iv0 = ts_row - g3.PURGE - h7.INNER_VAL
        itr0, itr1 = g3.HEAD_DROP, iv0 - g3.PURGE
        t0 = time.time()
        X_itr = np.asarray(arr[itr0:itr1, 5:], dtype=np.float32)
        clf = HistGradientBoostingClassifier(**g3.HGB_KW)
        clf.fit(X_itr, y[itr0:itr1])
        n_train = itr1 - itr0
        del X_itr
        X_iv = np.asarray(arr[iv0:iv0 + h7.INNER_VAL, 5:],
                          dtype=np.float32)
        p_iv = g3.proba_full(clf, X_iv)
        del X_iv
        r_iv = g3.forward_return(close_dev, H)[iv0:iv0 + h7.INNER_VAL]
        tau_e = derive_tau(p_iv, r_iv)
        X_te = np.asarray(arr[pos_te, 5:], dtype=np.float32)
        p_te = g3.proba_full(clf, X_te)
        del X_te
        _, sgn_e, ps_e = x10.coord_streams(p_te)
        bin_out += bin_rows(k, "expand", ps_e, sgn_e, r_te)
        tau_out.append(tau_row(k, "expand", n_train, tau_e,
                               ps_e, sgn_e, r_te, pos_te))
        print(f"[f{k}] expand train {n_train} bars tau {tau_e} "
              f"({time.time() - t0:.0f}s)", flush=True)

    for p, cols, rows in ((P_BIN, BIN_COLS, bin_out),
                          (P_TAU, TAU_COLS, tau_out)):
        if os.path.exists(p):
            os.remove(p)
        h7.ensure_tsv(p, cols)
        for r in rows:
            h7.write_row(p, r)
    print(f"[done] wrote {P_BIN} + {P_TAU}", flush=True)
    for r in tau_out:
        print("\t".join(str(v) for v in r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
