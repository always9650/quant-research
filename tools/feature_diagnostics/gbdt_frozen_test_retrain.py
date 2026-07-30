"""Frozen-test walk-forward RETRAIN extension — R-CT01 only (read #2).

Second, separately-named read of the 2022+ frozen region (read #1 =
gbdt_frozen_test_read.py, static fold-3 model). Pre-registered BEFORE any
number is read:

  * cadence = the frozen dev literal TEST_LEN = 115,000 bars (~80 days):
    test windows tile [DEV_END, N-H) contiguously; the last window is
    truncated. One retrain per window.
  * per fold i: train = the 460,000 bars ending PURGE=1440 before the
    test window (rolling, dev literal); inner-train 343,560 / purge 1,440
    / inner-val 115,000 (h7 literals). Training labels (h60, c=10bps)
    never read test-window prices (h=60 < PURGE).
  * R-CT01 recipe, zero freedom: fit HGB C00 on inner-train; isotonic
    calibration on inner-val live rows; tau_i = iso_inverse(iso, 0.5107)
    (pi_bar stays the frozen Phase-0 constant). iso unreachable -> tau
    NaN -> fold trades ZERO (deployment-honest flat).
  * accounting / portfolio conventions identical to read #1 (h60 Close,
    mk2/tk10, cluster-dedup entries, sequential non-overlap full-equity
    compounding chained ACROSS folds, daily UTC marks, sqrt(365)).
  * cluster runs crossing a fold boundary may re-head at the boundary
    (window-local dedup); recorded, not corrected.

Single consumption: refuses to run if the output TSV already exists.

Usage:  uv run python tools/feature_diagnostics/gbdt_frozen_test_retrain.py
"""
from __future__ import annotations

import datetime as dt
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
from gbdt_frozen_test_read import (cluster_heads, run_portfolio,
                                   daily_equity, curve_metrics,
                                   trade_stats, trade_level_dd,
                                   H, COST_BPS, SUM_COLS)

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_frozen_test")
P_SUM = os.path.join(OUT_DIR, "results_ft_retrain.tsv")
P_FLD = os.path.join(OUT_DIR, "results_ft_retrain_folds.tsv")

PI_BAR = 0.5107
FLD_COLS = ["fold", "test_start", "test_end", "tau", "n_events",
            "ev_med_mk2", "ev_mean_mk2", "ev_q1_mk2", "hit"]


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier

    assert not os.path.exists(P_SUM), \
        f"{P_SUM} exists — retrain read already spent"
    os.makedirs(OUT_DIR, exist_ok=True)

    arr = x10.v3_arr()
    n = arr.shape[0]
    t_end = n - H                              # last permissible entry row
    close = np.asarray(arr[:, 4], dtype=np.float64)
    r60 = np.full(n, np.nan)
    r60[:-H] = np.log(close[H:] / close[:-H])
    y_all = g3.label_3class(np.nan_to_num(r60), lc.C_BPS)

    starts = list(range(g3.DEV_END, t_end, g3.TEST_LEN))
    print(f"[plan] {len(starts)} folds, cadence {g3.TEST_LEN} bars",
          flush=True)

    all_heads, all_sides, fld_rows = [], [], []
    taus = {}
    for i, ts_row in enumerate(starts):
        te_row = min(ts_row + g3.TEST_LEN, t_end)
        tr0 = ts_row - g3.PURGE - g3.TRAIN_LEN
        itr0, itr1 = tr0, tr0 + h7.INNER_TRAIN
        iv0 = itr1 + g3.PURGE
        iv1 = iv0 + h7.INNER_VAL
        assert iv1 == ts_row - g3.PURGE
        t0 = time.time()

        X_itr = np.asarray(arr[itr0:itr1, 5:], dtype=np.float32)
        clf = HistGradientBoostingClassifier(**g3.HGB_KW)
        clf.fit(X_itr, y_all[itr0:itr1])
        del X_itr

        X_iv = np.asarray(arr[iv0:iv1, 5:], dtype=np.float32)
        p_iv = g3.proba_full(clf, X_iv)
        del X_iv
        _, sgn_iv, ps_iv = x10.coord_streams(p_iv)
        live = sgn_iv != 0
        y_iv = y_all[iv0:iv1]
        iso = lc.fit_iso(ps_iv[live].astype(np.float64),
                         (y_iv[live] == sgn_iv[live]).astype(np.float64))
        tau = lc.iso_inverse(iso, PI_BAR)
        taus[i] = tau

        X_te = np.asarray(arr[ts_row:te_row, 5:], dtype=np.float32)
        p_te = g3.proba_full(clf, X_te)
        del X_te
        _, sgn_te, ps_te = x10.coord_streams(p_te)

        if np.isfinite(tau):
            sel = (ps_te >= tau) & (sgn_te != 0)
            heads_loc = cluster_heads(sel)
        else:
            heads_loc = np.zeros(0, dtype=np.int64)
        heads = ts_row + heads_loc
        sides = sgn_te[heads_loc].astype(np.float64)
        g_ev = sides * r60[heads] * 1e4 if len(heads) else np.zeros(0)
        net = g_ev - COST_BPS["mk2"]
        mv = np.sign(r60[heads]) != 0 if len(heads) else np.zeros(0, bool)
        hit = (float((sides[mv] == np.sign(r60[heads][mv])).mean())
               if len(heads) and mv.any() else float("nan"))

        def _d(row):
            return dt.datetime.fromtimestamp(
                float(arr[row, 0]), dt.timezone.utc).strftime("%Y-%m-%d")

        fld_rows.append([
            f"f{i}", _d(ts_row), _d(te_row - 1), g3._f(tau, 3),
            len(heads),
            g3._f(float(np.median(net)) if len(net) else float("nan"), 2),
            g3._f(float(np.mean(net)) if len(net) else float("nan"), 2),
            g3._f(float(np.percentile(net, 25))
                  if len(net) else float("nan"), 2),
            g3._f(hit, 4)])
        all_heads.append(heads)
        all_sides.append(sides)
        print(f"[f{i}] {_d(ts_row)}..{_d(te_row - 1)} tau "
              f"{tau if np.isfinite(tau) else float('nan'):.3f} "
              f"n_ev {len(heads)} med {np.median(net) if len(net) else 0:+.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    heads = np.concatenate(all_heads)
    sides = np.concatenate(all_sides)
    gross = sides * r60[heads] * 1e4
    dts = np.asarray(arr[g3.DEV_END:t_end, 0], dtype=np.float64)
    day = (dts // 86400.0).astype(np.int64)
    day0 = int(day[0])
    n_days = int(day[-1]) - day0 + 1
    day_year = np.array(
        [dt.datetime.fromtimestamp((day0 + d) * 86400.0,
                                   dt.timezone.utc).year
         for d in range(n_days)])
    heads_rel = heads - g3.DEV_END
    ev_day = day[heads_rel] - day0
    n_rows = t_end - g3.DEV_END

    sum_rows = []
    for cost, cbps in COST_BPS.items():
        net_ev = gross - cbps
        # run_portfolio expects window-local rows + r60 slice; pass rel
        exec_i, eq_path = run_portfolio(heads_rel, sides,
                                        r60[g3.DEV_END:], cbps)
        exec_net = net_ev[exec_i]
        exit_day_idx = day[np.minimum(heads_rel[exec_i] + H, n_rows - 1)] \
            - day0
        eq_day = daily_equity(eq_path, exit_day_idx, n_days)
        cm = curve_metrics(eq_day)
        win, pf = trade_stats(exec_net)
        sum_rows.append([
            "R-CT01rt", cost, "FULL", n_days, len(heads), len(exec_i),
            g3._f(len(exec_i) * H / n_rows, 4),
            g3._f(float(np.median(net_ev)), 2),
            g3._f(float(np.mean(net_ev)), 2),
            g3._f(float(np.percentile(net_ev, 25)), 2),
            g3._f(win, 4), g3._f(pf, 3),
            g3._f(cm["sharpe"], 3), g3._f(cm["sortino"], 3),
            g3._f(cm["cagr"], 2), g3._f(cm["max_dd"], 2),
            g3._f(trade_level_dd(eq_path), 2), g3._f(cm["final_eq"], 4)])
        print(f"[FULL] {cost}: trades {len(exec_i)}, final_eq "
              f"{cm['final_eq']:.4f}, sharpe {cm['sharpe']:.3f}", flush=True)

        for yr in sorted(set(day_year.tolist())):
            d_idx = np.flatnonzero(day_year == yr)
            eq_yr = eq_day[d_idx]
            prev = eq_day[d_idx[0] - 1] if d_idx[0] > 0 else 1.0
            cm_y = curve_metrics(eq_yr / prev)
            em = (ev_day[exec_i] >= d_idx[0]) & (ev_day[exec_i] <= d_idx[-1])
            evm = (ev_day >= d_idx[0]) & (ev_day <= d_idx[-1])
            win_y, pf_y = trade_stats(exec_net[em])
            yr_path = eq_path[em] / prev if em.any() else np.zeros(0)
            sum_rows.append([
                "R-CT01rt", cost, str(yr), len(d_idx),
                int(evm.sum()), int(em.sum()),
                g3._f(int(em.sum()) * H / (len(d_idx) * 1440.0), 4),
                g3._f(float(np.median(net_ev[evm]))
                      if evm.any() else float("nan"), 2),
                g3._f(float(np.mean(net_ev[evm]))
                      if evm.any() else float("nan"), 2),
                g3._f(float(np.percentile(net_ev[evm], 25))
                      if evm.any() else float("nan"), 2),
                g3._f(win_y, 4), g3._f(pf_y, 3),
                g3._f(cm_y["sharpe"], 3), g3._f(cm_y["sortino"], 3),
                g3._f(cm_y["cagr"], 2), g3._f(cm_y["max_dd"], 2),
                g3._f(trade_level_dd(yr_path), 2),
                g3._f(cm_y["final_eq"], 4)])

    h7.ensure_tsv(P_SUM, SUM_COLS)
    h7.ensure_tsv(P_FLD, FLD_COLS)
    for r in sum_rows:
        h7.write_row(P_SUM, r)
    for r in fld_rows:
        h7.write_row(P_FLD, r)
    print(f"[done] wrote {P_SUM} + {P_FLD}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
