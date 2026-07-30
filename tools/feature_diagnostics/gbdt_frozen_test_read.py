"""Frozen-test (2022-01-01+) one-shot deployment read — R-CT01 / R-DC01.

User-requested portfolio-metric read (2026-07-29): Sharpe / Sortino / CAGR /
MaxDD / win_rate / PF of the two surviving supervised operating points on the
frozen test region (rows >= g3.DEV_END, 2022-01-01 .. data end), which no
prior campaign ever touched.

Deployment semantics (zero new freedom):
  * model  = fold-3 v3_C00_h60 HGB (g3.HGB_KW), re-instantiated from the
    frozen recipe; ANCHOR: recomputed inner-val proba must match the
    published npz stream v3_C00_h60_f3.npz bit-close (max|d| < 1e-6), else
    abort. No retraining inside the frozen test (staleness is part of the
    honest read).
  * R-CT01 = calib_pi0.5107, fold-3 tau literal 0.645 (tau_calib closure).
  * R-DC01 = tau_dir^cap,   fold-3 tau literal 0.627 (extremum supp C2).
    Soft anchors: both literals re-derived from the frozen recipes on the
    fold-3 inner-val face and asserted equal.
  * coordinate = p_side >= tau, live = sgn != 0 (execdom coord protocol);
    cluster-dedup entries (first bar of a consecutive-row run).
  * economics = h60 Close exit; net@mk2 (2 bps round-trip) main,
    net@tk10 (10 bps) stress. Close accounting (no tape; R-L201 notes
    Close accounting is tape-honest for this family).
  * portfolio = sequential NON-OVERLAPPING trades (take a cluster entry
    only when flat; hold exactly 60 bars), full equity per trade,
    multiplicative compounding, no leverage. Daily (UTC) equity marks at
    trade exits; Sharpe/Sortino annualized sqrt(365); CAGR 365d; MaxDD on
    daily equity (FULL row also reports trade-level MaxDD in the report);
    win_rate/PF on executed trades.

Single consumption: refuses to run if the output TSV already exists.

Usage:  uv run python tools/feature_diagnostics/gbdt_frozen_test_read.py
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
import gbdt_3class_probe as g3      # frozen: folds, HGB_KW, labels, proba
import gbdt_execdom_probe as x10    # frozen: coord_streams, npz, v3_arr
import gbdt_hgbparam_probe as h7    # frozen: INNER_TRAIN/INNER_VAL, TSV
import gbdt_labelcalib_probe as lc  # frozen: fit_iso, iso_inverse, C_BPS
from gbdt_extremum_probe import _tau_at_capacity, DC_CAP_LIT

OUT_DIR = os.path.join("autoresearch", "btcusdt_1min_frozen_test")
P_SUM = os.path.join(OUT_DIR, "results_ft.tsv")
P_TRD = os.path.join(OUT_DIR, "results_ft_trades.tsv")

H = 60
K = 3                                   # deploy fold (latest dev fold)
TAU_LIT = {"R-CT01": 0.645, "R-DC01": 0.627}
COST_BPS = {"mk2": 2.0, "tk10": 10.0}
CHUNK = 250_000
ANN = 365.0                             # crypto 24/7 day-count

SUM_COLS = ["carrier", "cost", "period", "n_days", "n_events", "n_trades",
            "exposure", "ev_med_bps", "ev_mean_bps", "ev_q1_bps",
            "win_rate", "pf", "sharpe", "sortino", "cagr_pct",
            "max_dd_pct", "max_dd_trade_pct", "final_equity"]
TRD_COLS = ["carrier", "cost", "entry_row", "entry_date", "side",
            "gross_bps", "net_bps", "equity_after"]


# ------------------------------------------------------------ model rebuild
def rebuild_model(arr):
    from sklearn.ensemble import HistGradientBoostingClassifier

    tr, _ = g3.fold_rows(K)
    itr = tr[:h7.INNER_TRAIN]
    ival = tr[h7.INNER_TRAIN + g3.PURGE:]
    assert len(ival) == h7.INNER_VAL

    close_dev = np.asarray(arr[:g3.DEV_END, 4], dtype=np.float64)
    r60_dev = g3.forward_return(close_dev, H)
    y = g3.label_3class(r60_dev, lc.C_BPS)

    t0 = time.time()
    X_itr = np.asarray(arr[itr[0]:itr[-1] + 1, 5:], dtype=np.float32)
    clf = HistGradientBoostingClassifier(**g3.HGB_KW)
    clf.fit(X_itr, y[itr[0]:itr[-1] + 1])
    del X_itr
    print(f"[fit] f{K} HGB C00 done ({time.time() - t0:.0f}s)", flush=True)

    # hard anchor: inner-val proba vs published npz stream
    X_iv = np.asarray(arr[ival[0]:ival[-1] + 1, 5:], dtype=np.float32)
    p_iv = g3.proba_full(clf, X_iv)
    del X_iv
    z = x10.load_npz(H, K)
    d = float(np.max(np.abs(p_iv - z["p_iv"])))
    print(f"[anchor] p_iv vs npz max|d| = {d:.3e}", flush=True)
    assert d < 1e-6, "model re-instantiation NOT bit-close to npz — abort"

    # soft anchor 1: R-CT01 tau literal via frozen iso recipe
    r64_iv = x10.r64_at(arr, z["pos_iv"], H)
    lab_iv = g3.label_3class(r64_iv, lc.C_BPS)
    _, sgn_iv, ps_iv = x10.coord_streams(p_iv)
    live = sgn_iv != 0
    iso = lc.fit_iso(ps_iv[live].astype(np.float64),
                     (lab_iv[live] == sgn_iv[live]).astype(np.float64))
    tau_ct = lc.iso_inverse(iso, 0.5107)
    print(f"[anchor] R-CT01 tau(pi_bar) re-derived = {tau_ct:.3f} "
          f"(literal {TAU_LIT['R-CT01']})", flush=True)
    assert abs(tau_ct - TAU_LIT["R-CT01"]) < 1e-9

    # soft anchor 2: R-DC01 tau_dir^cap literal
    tau_dc = _tau_at_capacity(ps_iv, live, DC_CAP_LIT[K])
    print(f"[anchor] R-DC01 tau_cap re-derived = {tau_dc:.3f} "
          f"(literal {TAU_LIT['R-DC01']})", flush=True)
    assert abs(round(tau_dc, 3) - TAU_LIT["R-DC01"]) < 1e-9
    return clf


# ------------------------------------------------------------- test predict
def predict_test(clf, arr):
    n = arr.shape[0]
    t0_row, t1_row = g3.DEV_END, n - H          # entries must exit by n-1
    ps = np.empty(t1_row - t0_row, dtype=np.float64)
    sg = np.empty(t1_row - t0_row, dtype=np.int8)
    t0 = time.time()
    for s in range(t0_row, t1_row, CHUNK):
        e = min(s + CHUNK, t1_row)
        X = np.asarray(arr[s:e, 5:], dtype=np.float32)
        p = g3.proba_full(clf, X)
        _, sgn, p_side = x10.coord_streams(p)
        ps[s - t0_row:e - t0_row] = p_side
        sg[s - t0_row:e - t0_row] = sgn.astype(np.int8)
        print(f"[pred] rows {s}..{e} ({time.time() - t0:.0f}s)", flush=True)
    c0 = np.asarray(arr[t0_row:t1_row, 4], dtype=np.float64)
    ch = np.asarray(arr[t0_row + H:t1_row + H, 4], dtype=np.float64)
    r60 = np.log(ch / c0)                       # log fwd return per entry row
    dts = np.asarray(arr[t0_row:t1_row, 0], dtype=np.float64)
    return ps, sg, r60, dts, t0_row


# --------------------------------------------------------------- portfolio
def cluster_heads(sel):
    idx = np.flatnonzero(sel)
    if not len(idx):
        return idx
    first = np.concatenate([[True], np.diff(idx) > 1])
    return idx[first]


def run_portfolio(heads, sides, r60, cost_bps):
    """Sequential non-overlap; returns executed head-index list + equity."""
    exec_i, eq_path = [], []
    eq, nxt = 1.0, -1
    cost_f = cost_bps * 1e-4
    for j, t in enumerate(heads):
        if t < nxt:
            continue
        eq *= float(np.exp(sides[j] * r60[t])) * (1.0 - cost_f)
        nxt = t + H
        exec_i.append(j)
        eq_path.append(eq)
    return np.array(exec_i, dtype=np.int64), np.array(eq_path)


def daily_equity(eq_path, exit_day_idx, n_days):
    """Equity marked at trade exits, forward-filled onto UTC day grid."""
    eq_day = np.ones(n_days)
    if len(eq_path):
        pos = np.searchsorted(exit_day_idx, np.arange(n_days), side="right")
        eq_day = np.where(pos > 0,
                          eq_path[np.maximum(pos - 1, 0)], 1.0)
    return eq_day


def curve_metrics(eq_day):
    """Sharpe / Sortino / CAGR / MaxDD from a daily equity already
    re-based so that 1.0 = equity at the period start."""
    base = np.concatenate([[1.0], eq_day])
    lr = np.diff(np.log(base))
    mu, sd = float(lr.mean()), float(lr.std(ddof=1))
    dn = float(np.sqrt(np.mean(np.minimum(lr, 0.0) ** 2)))
    n_days = len(eq_day)
    out = dict(
        sharpe=mu / sd * np.sqrt(ANN) if sd > 0 else float("nan"),
        sortino=mu / dn * np.sqrt(ANN) if dn > 0 else float("nan"),
        cagr=(base[-1] ** (ANN / n_days) - 1.0) * 100.0,
        final_eq=float(base[-1]))
    dd = 1.0 - base / np.maximum.accumulate(base)
    out["max_dd"] = float(dd.max()) * 100.0
    return out


def trade_stats(net):
    n = len(net)
    win = float((net > 0).mean()) if n else float("nan")
    pos = float(net[net > 0].sum()) if n else 0.0
    neg = float(-net[net < 0].sum()) if n else 0.0
    pf = pos / neg if neg > 0 else (float("inf") if pos > 0 else float("nan"))
    return win, pf


def trade_level_dd(eq_path):
    path = np.concatenate([[1.0], eq_path]) if len(eq_path) else np.ones(1)
    dd = 1.0 - path / np.maximum.accumulate(path)
    return float(dd.max()) * 100.0


def main():
    assert not os.path.exists(P_SUM), \
        f"{P_SUM} exists — frozen-test consumption already spent"
    os.makedirs(OUT_DIR, exist_ok=True)

    arr = x10.v3_arr()
    assert float(arr[g3.DEV_END, 0]) >= g3.UTC_2022
    clf = rebuild_model(arr)
    ps, sg, r60, dts, t0_row = predict_test(clf, arr)
    n_rows = len(ps)

    day = (dts // 86400.0).astype(np.int64)     # UTC epoch day per row
    day0 = int(day[0])
    n_days = int(day[-1]) - day0 + 1
    day_year = np.array(
        [dt.datetime.fromtimestamp((day0 + d) * 86400.0,
                                   dt.timezone.utc).year
         for d in range(n_days)])

    def dstr(ts):
        return dt.datetime.fromtimestamp(ts, dt.timezone.utc) \
            .strftime("%Y-%m-%d")

    sum_rows, trd_rows = [], []

    for carrier, tau in TAU_LIT.items():
        sel = (ps >= tau) & (sg != 0)
        heads = cluster_heads(sel)
        sides = sg[heads].astype(np.float64)
        gross = sides * r60[heads] * 1e4
        ev_day = day[heads] - day0
        print(f"[{carrier}] tau {tau}: n_events {len(heads)}", flush=True)

        for cost, cbps in COST_BPS.items():
            net_ev = gross - cbps
            exec_i, eq_path = run_portfolio(heads, sides, r60, cbps)
            exec_net = net_ev[exec_i]
            exit_day_idx = day[np.minimum(heads[exec_i] + H, n_rows - 1)] \
                - day0
            eq_day = daily_equity(eq_path, exit_day_idx, n_days)

            for t_i, j in enumerate(exec_i):
                trd_rows.append([
                    carrier, cost, int(t0_row + heads[j]),
                    dstr(float(dts[heads[j]])), int(sides[j]),
                    g3._f(float(gross[j]), 2), g3._f(float(net_ev[j]), 2),
                    g3._f(float(eq_path[t_i]), 6)])

            cm = curve_metrics(eq_day)
            win, pf = trade_stats(exec_net)
            sum_rows.append([
                carrier, cost, "FULL", n_days, len(heads), len(exec_i),
                g3._f(len(exec_i) * H / n_rows, 4),
                g3._f(float(np.median(net_ev)), 2),
                g3._f(float(np.mean(net_ev)), 2),
                g3._f(float(np.percentile(net_ev, 25)), 2),
                g3._f(win, 4), g3._f(pf, 3),
                g3._f(cm["sharpe"], 3), g3._f(cm["sortino"], 3),
                g3._f(cm["cagr"], 2), g3._f(cm["max_dd"], 2),
                g3._f(trade_level_dd(eq_path), 2),
                g3._f(cm["final_eq"], 4)])
            print(f"[{carrier}] {cost} FULL: trades {len(exec_i)}, "
                  f"final_eq {cm['final_eq']:.4f}, "
                  f"sharpe {cm['sharpe']:.3f}", flush=True)

            for yr in sorted(set(day_year.tolist())):
                dmask = day_year == yr
                d_idx = np.flatnonzero(dmask)
                eq_yr = eq_day[d_idx]
                prev = eq_day[d_idx[0] - 1] if d_idx[0] > 0 else 1.0
                cm_y = curve_metrics(eq_yr / prev)
                em = (ev_day[exec_i] >= d_idx[0]) \
                    & (ev_day[exec_i] <= d_idx[-1])
                evm = (ev_day >= d_idx[0]) & (ev_day <= d_idx[-1])
                win_y, pf_y = trade_stats(exec_net[em])
                yr_path = eq_path[em] / prev if em.any() else np.zeros(0)
                sum_rows.append([
                    carrier, cost, str(yr), int(dmask.sum()),
                    int(evm.sum()), int(em.sum()),
                    g3._f(int(em.sum()) * H / (int(dmask.sum()) * 1440.0),
                          4),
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
    h7.ensure_tsv(P_TRD, TRD_COLS)
    for r in sum_rows:
        h7.write_row(P_SUM, r)
    for r in trd_rows:
        h7.write_row(P_TRD, r)
    print(f"[done] wrote {P_SUM} + {P_TRD}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
