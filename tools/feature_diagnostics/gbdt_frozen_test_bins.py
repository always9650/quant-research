"""p_side confidence-bin diagnostics — three faces (descriptive only).

User request 2026-07-29: bins of the classification threshold (p_side,
the 3-class softmax probability of the chosen direction class) at 0.05
steps above 0.65 (one reference bin 0.60-0.65 included), per bin:
bar count and direction accuracy, on three faces:

  A. static fold-3 model, dev test window (2021-10-13..2021-12-31)
     — published npz stream, zero fit
  B. static fold-3 model, frozen test 2022-01-01..2025-05-01
     — model re-instantiated (same anchored recipe as read #1)
  C. walk-forward retrained 16-fold models, frozen test
     — same geometry/recipe as read #2

Accuracy definitions (battery conventions):
  hit   = P(sgn == sign(r60)) over moved bars (sign(r60) != 0)
  hit_c = same over |r60| >= 10 bps bars (label-threshold moves)
Bar-level live rows (sgn != 0), NOT cluster-dedup — this measures the
classifier's discrimination, not trade capacity.

Descriptive diagnostic on already-consumed faces; no selection feedback.

Usage:  uv run python tools/feature_diagnostics/gbdt_frozen_test_bins.py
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
from gbdt_frozen_test_read import rebuild_model, predict_test, H

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_frozen_test")
P_OUT = os.path.join(OUT_DIR, "results_ft_bins.tsv")

PI_BAR = 0.5107
BINS = [(0.60, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 0.80),
        (0.80, 0.85), (0.85, 1.001)]
COLS = ["face", "bin", "n_bars", "hit", "hit_c", "gross_mean_bps",
        "gross_med_bps"]


def bin_rows(face, ps, sgn, r60v):
    rows = []
    for lo, hi in BINS:
        m = (ps >= lo) & (ps < hi) & (sgn != 0) & np.isfinite(r60v)
        n = int(m.sum())
        lab = f"[{lo:.2f},{hi if hi <= 1 else 1.00:.2f})"
        if n == 0:
            rows.append([face, lab, 0, "nan", "nan", "nan", "nan"])
            continue
        s, r = sgn[m].astype(np.float64), r60v[m]
        mv = np.sign(r) != 0
        hit = float((s[mv] == np.sign(r[mv])).mean()) if mv.any() \
            else float("nan")
        big = np.abs(r) >= lc.C_BPS * 1e-4
        hit_c = float((s[big] == np.sign(r[big])).mean()) if big.any() \
            else float("nan")
        g = s * r * 1e4
        rows.append([face, lab, n, g3._f(hit, 4), g3._f(hit_c, 4),
                     g3._f(float(g.mean()), 2),
                     g3._f(float(np.median(g)), 2)])
    return rows


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier

    arr = x10.v3_arr()
    n = arr.shape[0]
    all_rows = []

    # ---- face A: static f3 on dev test window (published npz, zero fit)
    z = x10.load_npz(H, 3)
    _, sgn_a, ps_a = x10.coord_streams(z["p"])
    r_a = x10.r64_at(arr, z["pos"], H)
    all_rows += bin_rows("A_static_dev2021Q4", ps_a, sgn_a, r_a)
    print("[A] dev test face done", flush=True)

    # ---- face B: static f3 on frozen test (anchored rebuild, read #1)
    clf = rebuild_model(arr)
    ps_b, sg_b, r60_b, _, _ = predict_test(clf, arr)
    all_rows += bin_rows("B_static_2022plus", ps_b,
                         sg_b.astype(np.int64), r60_b)
    print("[B] static frozen-test face done", flush=True)

    # ---- face C: retrained 16-fold models on frozen test (read #2 geometry)
    t_end = n - H
    close = np.asarray(arr[:, 4], dtype=np.float64)
    r60 = np.full(n, np.nan)
    r60[:-H] = np.log(close[H:] / close[:-H])
    y_all = g3.label_3class(np.nan_to_num(r60), lc.C_BPS)
    ps_c, sg_c, r_c = [], [], []
    for i, ts_row in enumerate(range(g3.DEV_END, t_end, g3.TEST_LEN)):
        te_row = min(ts_row + g3.TEST_LEN, t_end)
        tr0 = ts_row - g3.PURGE - g3.TRAIN_LEN
        itr1 = tr0 + h7.INNER_TRAIN
        t0 = time.time()
        X_itr = np.asarray(arr[tr0:itr1, 5:], dtype=np.float32)
        clf_i = HistGradientBoostingClassifier(**g3.HGB_KW)
        clf_i.fit(X_itr, y_all[tr0:itr1])
        del X_itr
        X_te = np.asarray(arr[ts_row:te_row, 5:], dtype=np.float32)
        p_te = g3.proba_full(clf_i, X_te)
        del X_te
        _, sgn_te, ps_te = x10.coord_streams(p_te)
        ps_c.append(ps_te)
        sg_c.append(sgn_te)
        r_c.append(r60[ts_row:te_row])
        print(f"[C] fold {i} done ({time.time() - t0:.0f}s)", flush=True)
    all_rows += bin_rows("C_retrain_2022plus", np.concatenate(ps_c),
                         np.concatenate(sg_c).astype(np.int64),
                         np.concatenate(r_c))

    if os.path.exists(P_OUT):
        os.remove(P_OUT)
    h7.ensure_tsv(P_OUT, COLS)
    for r in all_rows:
        h7.write_row(P_OUT, r)
    print(f"[done] wrote {P_OUT}", flush=True)
    for r in all_rows:
        print("\t".join(str(v) for v in r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
