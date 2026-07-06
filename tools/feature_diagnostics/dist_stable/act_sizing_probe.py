"""Per-session realized-vol / activity sizing-axis probe (tw_1min_actsizing).

Follow-up to tw_1min_l3session closure future-work (1): does the h60
activity/vol-clustering component (sess-MI +0.0225, ~2% H(y)) carry any
*incremental* predictive value for sizing/vol-targeting — where the kill
prior from the BTC sizing axis is that absolute vol predictability is
worthless (vol residual IC 0.6-0.8 yet zero increment over Trailing_RV).
Every verdict here is therefore an increment over trailing-family baselines,
never a raw IC/MI. Entirely Train-internal (pre-2022); Test is never touched.

--stage targets   (T001)
  No ML features. Per-session targets (L-L3S01: h>=60 labels must be
  session-pure; labels computed on the FULL series before any subsampling,
  L-FF01):
    rv60    forward 60-bar per-bar realized vol, rows with t+60 in-session
    rvrest  rest-of-session per-bar RV, rows with >=30 bars remaining
    rvnext  next session's whole-session per-bar RV, one row per session
            (sampled at each session's last bar)
    act60   fraction of nonzero 1-bar returns over the next 60 bars (in-session)
  Baseline matrix: trailing per-bar RV (multi-window), EWMA RV, HAR-session
  (prev-session / 5-session / 22-session per-bar RV, the day/week/month
  analog), activity analogs for act60, plus OLS combos. Each cell reports
  late-fold QLIKE / R2(log) / Spearman / MI_LB(tercile). Strongest baseline
  per target is the frontier the feature stage must beat. Target early/late
  fold drift is recorded.

--stage increment   (T002, campaign kill gate)
  {stable101(cacheref), full111, rank1350 arm, prefill arm} stacked on the
  full baseline matrix vs baseline-only, HGB regressor (QLIKE on log target)
  + HGB classifier (MI_LB on terciles). Delta with label-roll null band and a
  leak positive control (forward rv5, overlaps the target). Delta inside the
  null band -> honest NoGo (BTC Trailing_RV lesson replicated on TW 1min).

Caches reused from tw_1min_featfilter (.diag_cache/tw1min_featfilter/):
*_v3_hm.npz (deployed zscore100) and *_v3_rawnf_hm.npz (NaN-preserving raw,
for the rank1350 / prefill post-hoc arms via l3_session_sweep.transform_raw).

Examples
--------
    uv run python tools/feature_diagnostics/dist_stable/act_sizing_probe.py \
        --stage targets --max-symbols 3 \
        --out autoresearch/feature_diag/tw_1min_actsizing/smoke_targets.json

    uv run python tools/feature_diagnostics/dist_stable/act_sizing_probe.py \
        --stage targets \
        --out autoresearch/feature_diag/tw_1min_actsizing/as_001_targets.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tools.feature_diagnostics.dist_stable.family_sweep import (
    DEFAULT_CACHE, cache_path as zs_cache_path,
)
from tools.feature_diagnostics.dist_stable.l3_session_sweep import (
    capped_fit_read, parse_variant, raw_cache_path, transform_raw,
)
from tools.feature_diagnostics.tw_supervised_lstm_probe import (
    discretize, mi_lb_readout, tercile_edges,
)

NS_DAY = 86_400_000_000_000
# Zero-RV windows are real on illiquid symbols (60 consecutive zero returns):
# log(0+eps) with a tiny eps puts -18σ outliers into the pooled OLS and blows
# mean QLIKE up by 1e5x. Floor per-bar vol at 1e-5 (0.1bp/bar — far below any
# tradable level) on BOTH targets and predictors; pre-registered before T002.
VOL_FLOOR = 1e-5
ZERO_TOL = 1e-12
MIN_REST_BARS = 30          # rvrest: minimum remaining bars in session
MIN_SESS_BARS = 30          # rvnext: minimum finite returns for a session RV

RV_TRAIL_WINDOWS = (30, 60, 120, 270, 1350)
RV_EWMA_HALFLIVES = (30, 120, 600)
ACT_TRAIL_WINDOWS = (60, 270, 1350)
HAR_LAGS = {"d": 1, "w": 5, "m": 22}   # sessions (day / week / month analog)

RV_TARGETS = ("rv60", "rvrest", "rvnext")
ALL_TARGETS = RV_TARGETS + ("act60",)


# ───────────────────────── per-symbol target/baseline build ─────────────────
def list_cached_symbols(cache_dir: str) -> list[str]:
    syms = []
    for p in sorted(glob.glob(os.path.join(cache_dir, "*_v3_hm.npz"))):
        stem = os.path.basename(p)[: -len("_v3_hm.npz")]
        syms.append(stem.lower().replace("_", "."))
    return syms


def build_symbol_frame(close: np.ndarray, date: np.ndarray) -> dict:
    """Full-series targets + baseline predictors for one symbol (L-FF01:
    everything computed on the complete series; subsampling happens later)."""
    n = len(close)
    r = np.full(n, np.nan)
    r[1:] = np.log(close[1:] / close[:-1])
    day = date // NS_DAY
    new_sess = np.zeros(n, dtype=bool)
    new_sess[0] = True
    new_sess[1:] = day[1:] != day[:-1]
    sess_id = np.cumsum(new_sess) - 1
    n_sess = sess_id[-1] + 1

    r_within = r.copy()
    r_within[new_sess] = np.nan            # overnight gap return excluded
    r2 = np.where(np.isfinite(r_within), r_within ** 2, 0.0)
    act = np.where(np.isfinite(r_within),
                   (np.abs(r_within) > ZERO_TOL).astype(float), 0.0)
    fin = np.isfinite(r_within).astype(float)

    c_r2 = np.concatenate([[0.0], np.cumsum(r2)])
    c_act = np.concatenate([[0.0], np.cumsum(act)])
    c_fin = np.concatenate([[0.0], np.cumsum(fin)])

    idx = np.arange(n)

    # rv60 / act60: forward 60-bar window, session-pure (t+60 same session
    # implies every return in (t, t+60] is a within-session return)
    h = 60
    tgt_rv60 = np.full(n, np.nan)
    tgt_act60 = np.full(n, np.nan)
    ok = idx + h < n
    same = np.zeros(n, dtype=bool)
    same[ok] = day[np.minimum(idx + h, n - 1)][ok] == day[ok]
    j = idx[same]
    cnt = c_fin[j + h + 1] - c_fin[j + 1]          # finite returns in (t, t+h]
    s_r2 = c_r2[j + h + 1] - c_r2[j + 1]
    s_ac = c_act[j + h + 1] - c_act[j + 1]
    good = cnt >= h  # all h returns present
    jj = j[good]
    tgt_rv60[jj] = np.sqrt(s_r2[good] / h)
    tgt_act60[jj] = s_ac[good] / h

    # rest-of-session per-bar RV
    sess_end = np.zeros(n_sess, dtype=np.int64)
    sess_end[sess_id] = idx                # last write wins -> last bar index
    end_of = sess_end[sess_id]
    remaining = end_of - idx
    tgt_rvrest = np.full(n, np.nan)
    m = remaining >= MIN_REST_BARS
    tgt_rvrest[m] = np.sqrt((c_r2[end_of[m] + 1] - c_r2[idx[m] + 1])
                            / remaining[m])

    # per-session per-bar RV / activity series (for HAR + rvnext)
    sess_start = np.zeros(n_sess, dtype=np.int64)
    for_first = np.where(new_sess)[0]
    sess_start[sess_id[for_first]] = for_first
    s_cnt = c_fin[sess_end + 1] - c_fin[sess_start]
    s_rv2 = c_r2[sess_end + 1] - c_r2[sess_start]
    s_act = c_act[sess_end + 1] - c_act[sess_start]
    with np.errstate(invalid="ignore", divide="ignore"):
        sess_rv = np.where(s_cnt >= MIN_SESS_BARS,
                           np.sqrt(s_rv2 / np.maximum(s_cnt, 1)), np.nan)
        sess_af = np.where(s_cnt >= MIN_SESS_BARS,
                           s_act / np.maximum(s_cnt, 1), np.nan)

    # rvnext: sampled at each session's last bar, target = next session RV
    tgt_rvnext = np.full(n, np.nan)
    last_bars = sess_end[:-1]
    nxt = sess_rv[1:]
    tgt_rvnext[last_bars] = nxt

    # ── baselines (trailing only; deployable) ──
    sr2 = pd.Series(np.where(np.isfinite(r_within), r_within ** 2, np.nan))
    sac = pd.Series(np.where(np.isfinite(r_within), act, np.nan))
    P: dict[str, np.ndarray] = {}
    for w in RV_TRAIL_WINDOWS:
        mp = max(10, w // 2)
        P[f"trail_rv_{w}"] = np.sqrt(
            sr2.rolling(w, min_periods=mp).mean().to_numpy())
    for hl in RV_EWMA_HALFLIVES:
        P[f"ewma_rv_{hl}"] = np.sqrt(
            sr2.ewm(halflife=hl, min_periods=30).mean().to_numpy())
    for w in ACT_TRAIL_WINDOWS:
        mp = max(10, w // 2)
        P[f"trail_act_{w}"] = sac.rolling(w, min_periods=mp).mean().to_numpy()

    # HAR-session aggregates, broadcast to bars of the *current* session
    srv = pd.Series(sess_rv)
    saf = pd.Series(sess_af)
    har = {
        "har_rv_d": srv.shift(1),
        "har_rv_w": srv.shift(1).rolling(HAR_LAGS["w"], min_periods=3).mean(),
        "har_rv_m": srv.shift(1).rolling(HAR_LAGS["m"], min_periods=10).mean(),
        "har_act_d": saf.shift(1),
        "har_act_w": saf.shift(1).rolling(HAR_LAGS["w"], min_periods=3).mean(),
        "har_act_m": saf.shift(1).rolling(HAR_LAGS["m"], min_periods=10).mean(),
    }
    for k, v in har.items():
        P[k] = v.to_numpy()[sess_id]

    # deterministic time-structure extras (T002b baseline amendment: intraday
    # vol seasonality is free knowledge — the U-shaped time-of-day profile must
    # sit in the baseline, not be credited to the feature set via hour/minute)
    tod_min = (date % NS_DAY) // 60_000_000_000
    tod_frac = ((tod_min - 540) / 270.0).astype(float)     # 09:00→0, 13:30→1
    days_ep = date // NS_DAY
    extras = {
        "tod_frac": tod_frac,
        "tod_sin": np.sin(np.pi * tod_frac),
        "tod_cos": np.cos(np.pi * tod_frac),
        "bars_left_log": np.log1p(np.maximum(remaining, 0)),
        "weekday": ((days_ep + 3) % 7).astype(float),
    }

    # leak positive control: forward 5-bar RV overlapping every target
    leak = np.full(n, np.nan)
    ok5 = idx + 5 < n
    same5 = np.zeros(n, dtype=bool)
    same5[ok5] = day[np.minimum(idx + 5, n - 1)][ok5] == day[ok5]
    j5 = idx[same5]
    cnt5 = c_fin[j5 + 6] - c_fin[j5 + 1]
    s5 = c_r2[j5 + 6] - c_r2[j5 + 1]
    g5 = cnt5 >= 5
    leak[j5[g5]] = np.sqrt(s5[g5] / 5)

    fold = (idx * 3 // max(n, 1)).clip(0, 2)
    return {
        "n": n, "fold": fold, "sess_id": sess_id,
        "targets": {"rv60": tgt_rv60, "rvrest": tgt_rvrest,
                    "rvnext": tgt_rvnext, "act60": tgt_act60},
        "preds": P, "extras": extras, "leak_rv5": leak,
    }


BASELINE_GROUPS = {
    "rv": [f"trail_rv_{w}" for w in RV_TRAIL_WINDOWS]
          + [f"ewma_rv_{hl}" for hl in RV_EWMA_HALFLIVES]
          + ["har_rv_d", "har_rv_w", "har_rv_m"],
    "act": [f"trail_act_{w}" for w in ACT_TRAIL_WINDOWS]
           + ["har_act_d", "har_act_w", "har_act_m"],
}


EXTRA_NAMES = ("tod_frac", "tod_sin", "tod_cos", "bars_left_log", "weekday")


def target_pred_names(target: str, extra_tod: bool = False) -> list[str]:
    names = list(BASELINE_GROUPS["rv" if target in RV_TARGETS else "act"])
    if extra_tod:
        names += list(EXTRA_NAMES)
    return names


def to_model_scale(name_or_target: str, x: np.ndarray, is_rv: bool) -> np.ndarray:
    return np.log(np.maximum(x, VOL_FLOOR)) if is_rv else x


# ───────────────────────── pooling ─────────────────────────
def pool_symbols(syms, cache_dir, max_rows_per_sym, seed, extra_tod=False):
    """Load caches, build full-series frames, subsample bar-based rows
    (rvnext keeps all session rows), pool across symbols."""
    frames, usable = {}, []
    for sym in syms:
        cp = zs_cache_path(cache_dir, sym)
        if not os.path.exists(cp):
            print(f"  pool: {sym} no zscore cache — skip", flush=True)
            continue
        with np.load(cp, allow_pickle=True) as z:
            close, date = z["close"], z["date"]
        fr = build_symbol_frame(close, date)
        n = fr["n"]
        sel = (np.unique(np.linspace(0, n - 1, max_rows_per_sym).astype(int))
               if n > max_rows_per_sym else np.arange(n))
        sess_rows = np.where(np.isfinite(fr["targets"]["rvnext"]))[0]
        fr["sel_bar"] = sel
        fr["sel_sess"] = sess_rows
        frames[sym] = fr
        usable.append(sym)

    pooled = {}
    for target in ALL_TARGETS:
        is_rv = target in RV_TARGETS
        selkey = "sel_sess" if target == "rvnext" else "sel_bar"
        names = target_pred_names(target, extra_tod)
        ys, Ps, folds, symid, y3s, leaks = [], [], [], [], [], []
        for si, sym in enumerate(usable):
            fr = frames[sym]
            sel = fr[selkey]
            y_full = fr["targets"][target]
            ym = to_model_scale(target, y_full, is_rv)
            # per-symbol tercile edges on fit folds (0,1), full series (L-FF01)
            fitm = (fr["fold"] < 2) & np.isfinite(ym)
            edges = tercile_edges(ym[fitm])
            y3 = (discretize(ym, edges) if np.isfinite(edges[0])
                  else np.full(fr["n"], -1, np.int64))
            y3[~np.isfinite(ym)] = -1
            Pm = np.column_stack([
                fr["extras"][nm] if nm in EXTRA_NAMES
                else to_model_scale(nm, fr["preds"][nm], is_rv)
                for nm in names])
            ys.append(ym[sel]); Ps.append(Pm[sel]); folds.append(fr["fold"][sel])
            symid.append(np.full(len(sel), si)); y3s.append(y3[sel])
            leaks.append(to_model_scale("leak", fr["leak_rv5"], True)[sel])
        pooled[target] = {
            "y": np.concatenate(ys), "P": np.vstack(Ps),
            "fold": np.concatenate(folds), "sym": np.concatenate(symid),
            "y3": np.concatenate(y3s), "leak": np.concatenate(leaks),
            "pred_names": names, "is_rv": is_rv,
        }
    return pooled, usable


# ───────────────────────── metrics ─────────────────────────
def qlike(y_log, yhat_log):
    """QLIKE on the variance scale, >= 0, 0 iff perfect."""
    ratio = np.exp(2.0 * (y_log - yhat_log))
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def qlike_trim(y_log, yhat_log, trim=0.005):
    """QLIKE with the top `trim` fraction of per-row losses removed —
    robustness readout against residual outlier rows."""
    ratio = np.exp(2.0 * (y_log - yhat_log))
    loss = ratio - np.log(ratio) - 1.0
    k = int(len(loss) * (1.0 - trim))
    return float(np.mean(np.sort(loss)[:max(k, 1)]))


def eval_predictions(y, yhat, is_rv):
    m = np.isfinite(y) & np.isfinite(yhat)
    if m.sum() < 100:
        return {"n": int(m.sum())}
    yv, pv = y[m], yhat[m]
    tss = float(np.sum((yv - yv.mean()) ** 2))
    r2 = 1.0 - float(np.sum((yv - pv) ** 2)) / tss if tss > 0 else float("nan")
    rho = float(spearmanr(yv, pv)[0])
    out = {"n": int(m.sum()), "r2": r2, "spearman": rho}
    out["qlike"] = qlike(yv, pv) if is_rv else float("nan")
    out["qlike_trim"] = qlike_trim(yv, pv) if is_rv else float("nan")
    return out


def ols_fit_predict(P_fit, y_fit, P_read):
    m = np.isfinite(y_fit) & np.isfinite(P_fit).all(axis=1)
    if m.sum() < 200:
        return np.full(len(P_read), np.nan)
    X = np.column_stack([np.ones(m.sum()), P_fit[m]])
    beta, *_ = np.linalg.lstsq(X, y_fit[m], rcond=None)
    Xr = np.column_stack([np.ones(len(P_read)), P_read])
    out = Xr @ beta
    out[~np.isfinite(P_read).all(axis=1)] = np.nan
    return out


def mi_of_cols(Xcols, y3, fit_m, read_m, fit_cap, read_cap, rng, seed):
    finite = np.isfinite(Xcols).all(axis=1)
    valid = finite & (y3 >= 0)
    Xf, yf, Xr, yr = capped_fit_read(Xcols, y3, fit_m & valid, read_m & valid,
                                     fit_cap, read_cap, rng)
    if len(yr) < 3000 or len(np.unique(yr)) < 2:
        return float("nan"), int(len(yr))
    return float(mi_lb_readout(Xf, yf, Xr, yr, seed=seed)), int(len(yr))


def mi_null_band_cols(Xcols, y3, fit_m, read_m, n_offsets, cap, rng, seed):
    finite = np.isfinite(Xcols).all(axis=1)
    valid = finite & (y3 >= 0)
    Xf, yf = Xcols[fit_m & valid], y3[fit_m & valid]
    Xr, yr = Xcols[read_m & valid], y3[read_m & valid]
    def sub(X, y):
        if cap and len(X) > cap:
            s = rng.choice(len(X), cap, replace=False); s.sort()
            return X[s], y[s]
        return X, y
    Xf, yf = sub(Xf, yf)
    Xr, yr = sub(Xr, yr)
    band = []
    for j in range(n_offsets):
        off = (j + 1) * len(yf) // (n_offsets + 1)
        band.append(mi_lb_readout(Xf, np.roll(yf, off), Xr, yr,
                                  fast=True, seed=j))
    return [b for b in band if np.isfinite(b)]


# ───────────────────────── stage: targets (T001) ─────────────────────────
def run_targets(args, syms):
    rng = np.random.default_rng(args.seed)
    pooled, usable = pool_symbols(syms, args.cache_dir,
                                  args.max_rows_per_sym, args.seed,
                                  extra_tod=args.baseline_extra == "tod")
    print(f"pooled: {len(usable)} symbols", flush=True)

    out_targets = {}
    for target in ALL_TARGETS:
        d = pooled[target]
        y, P, fold, names, is_rv = (d["y"], d["P"], d["fold"],
                                    d["pred_names"], d["is_rv"])
        fit_m, read_m = fold < 2, fold == 2
        early_m = fold == 0

        # target drift early vs late (log/raw scale)
        yv_e, yv_l = y[early_m & np.isfinite(y)], y[read_m & np.isfinite(y)]
        drift = {
            "mean_early": float(yv_e.mean()), "mean_late": float(yv_l.mean()),
            "std_early": float(yv_e.std()), "std_late": float(yv_l.std()),
            "n_early": int(len(yv_e)), "n_late": int(len(yv_l)),
        }

        cells = {}
        combos = {nm: [names.index(nm)] for nm in names}
        combos["har_combo"] = [names.index(n2) for n2 in names
                               if n2.startswith("har_")]
        combos["all_combo"] = list(range(len(names)))
        combos["const"] = []               # no-skill floor: fit-mean forecast
        for cname, cidx in combos.items():
            t0 = time.time()
            Pc = P[:, cidx]
            yhat = ols_fit_predict(Pc[fit_m], y[fit_m], Pc)
            met = eval_predictions(y[read_m], yhat[read_m], is_rv)
            mi, n_read = (mi_of_cols(Pc, d["y3"], fit_m, read_m, args.fit_cap,
                                     args.read_cap, rng, args.seed)
                          if cidx else (float("nan"), 0))
            met.update({"mi_lb": mi, "n_read_mi": n_read,
                        "seconds": round(time.time() - t0, 1)})
            cells[cname] = met
            print(f"  [{target}] {cname:14s} "
                  f"qlike={met.get('qlike', float('nan')):.4f} "
                  f"r2={met.get('r2', float('nan')):.4f} "
                  f"rho={met.get('spearman', float('nan')):.3f} "
                  f"MI={mi:+.5f} ({met['seconds']}s)", flush=True)

        # strongest baseline: min QLIKE for rv targets, max R2 for act
        # (const is the no-skill floor, excluded from best)
        def keyfun(item):
            met = item[1]
            if is_rv:
                q = met.get("qlike", float("nan"))
                return q if np.isfinite(q) else np.inf
            r2v = met.get("r2", float("nan"))
            return -(r2v if np.isfinite(r2v) else -np.inf)
        best = sorted([c for c in cells.items() if c[0] != "const"],
                      key=keyfun)[0][0]

        # probe power on this target: null band + leak posctrl vs best cell
        Pb = P[:, combos[best]]
        band = mi_null_band_cols(Pb, d["y3"], fit_m, read_m,
                                 args.null_offsets, args.null_cap, rng,
                                 args.seed)
        leak_mi, _ = mi_of_cols(
            np.column_stack([Pb, d["leak"]]), d["y3"], fit_m, read_m,
            args.fit_cap, args.read_cap, rng, args.seed)
        # regression-space posctrl: leak col stacked on best combo (QLIKE/R2
        # is the metric that will adjudicate T002 — document its power here)
        PL = np.column_stack([Pb, d["leak"]])
        yhatL = ols_fit_predict(PL[fit_m], y[fit_m], PL)
        met_leak = eval_predictions(y[read_m], yhatL[read_m], is_rv)
        out_targets[target] = {
            "n_rows": int(len(y)), "drift": drift, "cells": cells,
            "best_baseline": best,
            "null_band": {"mean": float(np.mean(band)) if band else None,
                          "p95": float(np.quantile(band, 0.95)) if band
                          else None, "n": len(band)},
            "posctrl_leak_rv5_mi": leak_mi,
            "posctrl_leak_rv5_reg": met_leak,
        }
        print(f"  [{target}] BEST={best}  null_p95="
              f"{out_targets[target]['null_band']['p95']}  "
              f"posctrl={leak_mi}", flush=True)

    out = {"stage": "targets", "config": vars(args), "symbols": usable,
           "targets": out_targets}
    verdict = "; ".join(f"{t}: best={v['best_baseline']}"
                        for t, v in out_targets.items())
    return out, verdict


# ───────────────────────── stage: increment (T002) ─────────────────────────
def run_increment(args, syms):
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(args.seed)
    pooled, usable = pool_symbols(syms, args.cache_dir,
                                  args.max_rows_per_sym, args.seed,
                                  extra_tod=args.baseline_extra == "tod")
    with open(args.sets_json) as fh:
        raw_sets = json.load(fh)

    # feature matrices per arm, aligned to the same per-symbol row selection
    feats = None
    for sym in usable:
        with np.load(zs_cache_path(args.cache_dir, sym), allow_pickle=True) as z:
            feats = list(z["feat_cols"])
        break
    arms = [a for a in args.arms.split(",") if a]
    targets = [t for t in args.inc_targets.split(",") if t]

    # row-selection replication (must mirror pool_symbols exactly)
    def _sym_sel(sym, n, selkey):
        if selkey == "sel_bar":
            return (np.unique(np.linspace(0, n - 1,
                                          args.max_rows_per_sym).astype(int))
                    if n > args.max_rows_per_sym else np.arange(n))
        # sel_sess is target-dependent; rebuild from frame — cheap enough
        with np.load(zs_cache_path(args.cache_dir, sym), allow_pickle=True) as z:
            fr = build_symbol_frame(z["close"], z["date"])
        return np.where(np.isfinite(fr["targets"]["rvnext"]))[0]

    arm_cache: dict[tuple, np.ndarray] = {}

    def arm_matrix(arm, selkey):
        key = (arm, selkey)
        if key in arm_cache:
            return arm_cache[key]
        t0 = time.time()
        pool = []
        for sym in usable:
            if arm == "cacheref":
                with np.load(zs_cache_path(args.cache_dir, sym),
                             allow_pickle=True) as z:
                    F = z["feat"]
                    n = len(z["close"])
            else:
                spec = parse_variant(arm)
                with np.load(raw_cache_path(args.cache_dir, sym),
                             allow_pickle=True) as z:
                    F = transform_raw(z["feat"], feats, spec)
                    n = len(F)
            pool.append(F[_sym_sel(sym, n, selkey)])
        arm_cache[key] = np.vstack(pool)
        print(f"  arm[{arm}|{selkey}] built {arm_cache[key].shape} "
              f"({time.time()-t0:.0f}s)", flush=True)
        return arm_cache[key]

    def hgb_eval(Bf, yf, Br, yr, is_rv, seed, max_iter=300):
        m = np.isfinite(yf) & np.isfinite(Bf).all(axis=1)
        mr = np.isfinite(yr) & np.isfinite(Br).all(axis=1)
        if m.sum() < 1000 or mr.sum() < 1000:
            return {"n": int(mr.sum())}
        reg = HistGradientBoostingRegressor(
            max_iter=max_iter, learning_rate=0.08, max_depth=None,
            max_leaf_nodes=31, early_stopping=True, validation_fraction=0.1,
            random_state=seed)
        reg.fit(Bf[m], yf[m])
        return eval_predictions(yr[mr], reg.predict(Br[mr]), is_rv)

    def delta_qlike_null(Pf, Ff, yf, Pr, Fr, yr, is_rv, n_offsets, cap):
        """Null band for the stacked-vs-baseline delta on the PRIMARY metric:
        roll the fit-set feature block against (P, y) — same marginals, no
        alignment — refit stacked, compare to a same-budget baseline-only fit.
        Expected ~>=0 (garbage features can only overfit)."""
        if cap and len(yf) > cap:
            s = rng.choice(len(yf), cap, replace=False); s.sort()
            Pf, Ff, yf = Pf[s], Ff[s], yf[s]
        if cap and len(yr) > cap:
            s = rng.choice(len(yr), cap, replace=False); s.sort()
            Pr, Fr, yr = Pr[s], Fr[s], yr[s]
        key = "qlike_trim" if is_rv else "r2"
        m_ref = hgb_eval(Pf, yf, Pr, yr, is_rv, args.seed, max_iter=150)
        if key not in m_ref:
            return None, None
        deltas = []
        for j in range(n_offsets):
            off = (j + 1) * len(yf) // (n_offsets + 1)
            Xnull = np.column_stack([Pf, np.roll(Ff, off, axis=0)])
            m1 = hgb_eval(Xnull, yf, np.column_stack([Pr, Fr]), yr,
                          is_rv, j, max_iter=150)
            if key in m1:
                deltas.append(m1[key] - m_ref[key])
        if not deltas:
            return None, None
        # same orientation as delta_primary. Real increment requires:
        # rv targets (qlike_trim): delta_primary < p05; act (r2): > p95
        return (float(np.quantile(deltas, 0.05)),
                float(np.quantile(deltas, 0.95)))

    results = {}
    for target in targets:
        d = pooled[target]
        y, P, fold, is_rv = d["y"], d["P"], d["fold"], d["is_rv"]
        fit_m, read_m = fold < 2, fold == 2
        selkey = "sel_sess" if target == "rvnext" else "sel_bar"
        pkey = "qlike_trim" if is_rv else "r2"

        # M0: baseline-only GBDT (the frontier every feature arm must beat)
        mi0, _ = mi_of_cols(P, d["y3"], fit_m, read_m, args.fit_cap,
                            args.read_cap, rng, args.seed)
        va0 = np.isfinite(y) & np.isfinite(P).all(axis=1)
        Xf0, yf0, Xr0, yr0 = capped_fit_read(P, y, fit_m & va0, read_m & va0,
                                             args.fit_cap, args.read_cap, rng)
        m0 = hgb_eval(Xf0, yf0, Xr0, yr0, is_rv, args.seed)
        p0 = m0.get(pkey, float("nan"))
        print(f"[{target}] M0 baseline-only GBDT: MI={mi0:+.5f} "
              f"{pkey}={p0:.4f} (qlike={m0.get('qlike', float('nan')):.4f} "
              f"r2={m0.get('r2', float('nan')):.4f})", flush=True)
        tres = {"m0": {"mi": mi0, **m0}, "primary_metric": pkey, "arms": {}}

        for arm in arms:
            F = arm_matrix(arm, selkey)
            for sname in [s for s in args.inc_sets.split(",") if s]:
                cols = (feats if sname == "full_v3"
                        else [c for c in raw_sets[sname] if c in feats])
                cidx = [feats.index(c) for c in cols]
                Fs = F[:, cidx]
                XA = np.column_stack([P, Fs])
                t0 = time.time()
                mi1, _ = mi_of_cols(XA, d["y3"], fit_m, read_m, args.fit_cap,
                                    args.read_cap, rng, args.seed)
                va = np.isfinite(y) & np.isfinite(XA).all(axis=1)
                Xf, yf, Xr, yr = capped_fit_read(XA, y, fit_m & va, read_m & va,
                                                 args.fit_cap, args.read_cap,
                                                 rng)
                m1 = hgb_eval(Xf, yf, Xr, yr, is_rv, args.seed)
                p1 = m1.get(pkey, float("nan"))
                band_mi = _delta_mi_null(P, XA, d["y3"], fit_m, read_m,
                                         args.null_offsets, args.null_cap,
                                         rng, args.seed)
                Pv, Fv, yv = P[va], Fs[va], y[va]
                fv, rv_ = fit_m[va], read_m[va]
                q_lo, q_hi = delta_qlike_null(Pv[fv], Fv[fv], yv[fv],
                                              Pv[rv_], Fv[rv_], yv[rv_],
                                              is_rv, args.null_offsets_q,
                                              args.null_cap)
                dprim = p1 - p0 if np.isfinite(p1) else None
                tres["arms"][f"{arm}|{sname}"] = {
                    "n_features": len(cols), "mi": mi1, **m1,
                    "delta_primary": dprim,
                    "delta_mi": mi1 - mi0 if np.isfinite(mi1) else None,
                    "delta_qlike": (m1.get("qlike", float("nan"))
                                    - m0.get("qlike", float("nan"))),
                    "delta_r2": (m1.get("r2", float("nan"))
                                 - m0.get("r2", float("nan"))),
                    "delta_mi_null_p95": band_mi,
                    "delta_primary_null_p05": q_lo,
                    "delta_primary_null_p95": q_hi,
                    "seconds": round(time.time() - t0, 1),
                }
                print(f"  [{target}] {arm}|{sname}: {pkey}={p1:.4f} "
                      f"(Δ{(dprim if dprim is not None else float('nan')):+.4f}, "
                      f"nullΔ[{q_lo},{q_hi}]) MI={mi1:+.5f} "
                      f"(Δ{mi1-mi0:+.5f}, nullΔp95={band_mi}) "
                      f"({time.time()-t0:.0f}s)", flush=True)

        # posctrl: leak col (forward rv5, overlaps target) stacked on M0
        leak_ok = np.isfinite(d["leak"])
        if leak_ok.sum() > 10_000:
            XL = np.column_stack([P, d["leak"]])
            miL, _ = mi_of_cols(XL, d["y3"], fit_m, read_m, args.fit_cap,
                                args.read_cap, rng, args.seed)
            vaL = np.isfinite(y) & np.isfinite(XL).all(axis=1)
            XfL, yfL, XrL, yrL = capped_fit_read(XL, y, fit_m & vaL,
                                                 read_m & vaL, args.fit_cap,
                                                 args.read_cap, rng)
            mL = hgb_eval(XfL, yfL, XrL, yrL, is_rv, args.seed)
            tres["posctrl_leak"] = {
                "mi": miL, "delta_mi": miL - mi0, **mL,
                "delta_primary": mL.get(pkey, float("nan")) - p0,
            }
            print(f"  [{target}] posctrl leak: Δ{pkey}="
                  f"{tres['posctrl_leak']['delta_primary']:+.4f} "
                  f"ΔMI={miL-mi0:+.5f}", flush=True)
        results[target] = tres

    out = {"stage": "increment", "config": vars(args), "symbols": usable,
           "results": results}
    return out, "increment stage done"


def _delta_mi_null(P, XA, y3, fit_m, read_m, n_offsets, cap, rng, seed):
    """p95 of (MI_stacked - MI_baseline) under label-roll on the fit labels."""
    valid = (y3 >= 0) & np.isfinite(XA).all(axis=1)
    Pf, yf = P[fit_m & valid], y3[fit_m & valid]
    Af = XA[fit_m & valid]
    Pr, yr = P[read_m & valid], y3[read_m & valid]
    Ar = XA[read_m & valid]
    if cap and len(yf) > cap:
        s = rng.choice(len(yf), cap, replace=False); s.sort()
        Pf, Af, yf = Pf[s], Af[s], yf[s]
    if cap and len(yr) > cap:
        s = rng.choice(len(yr), cap, replace=False); s.sort()
        Pr, Ar, yr = Pr[s], Ar[s], yr[s]
    deltas = []
    for j in range(n_offsets):
        off = (j + 1) * len(yf) // (n_offsets + 1)
        yroll = np.roll(yf, off)
        m0 = mi_lb_readout(Pf, yroll, Pr, yr, fast=True, seed=j)
        m1 = mi_lb_readout(Af, yroll, Ar, yr, fast=True, seed=j)
        if np.isfinite(m0) and np.isfinite(m1):
            deltas.append(m1 - m0)
    return float(np.quantile(deltas, 0.95)) if deltas else None


# ───────────────────────── main ─────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="per-session RV/activity sizing-axis probe (Train-internal)")
    ap.add_argument("--stage", required=True, choices=["targets", "increment"])
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--symbols", default="",
                    help="comma list; default = every *_v3_hm.npz in cache dir")
    ap.add_argument("--max-symbols", type=int, default=0)
    ap.add_argument("--max-rows-per-sym", type=int, default=15000)
    ap.add_argument("--fit-cap", type=int, default=150_000)
    ap.add_argument("--read-cap", type=int, default=300_000)
    ap.add_argument("--baseline-extra", default="none", choices=["none", "tod"],
                    help="tod = add deterministic time-structure columns "
                         "(tod_frac/sin/cos, bars_left_log, weekday) to the "
                         "baseline matrix — intraday seasonality belongs to "
                         "the baseline, not the feature set (T002b)")
    ap.add_argument("--null-offsets", type=int, default=8)
    ap.add_argument("--null-offsets-q", type=int, default=4,
                    help="offsets for the regression-space (primary metric) "
                         "feature-block-roll delta null")
    ap.add_argument("--null-cap", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=0)
    # increment stage
    ap.add_argument("--arms", default="cacheref,rank1350,prefill_zscore100")
    ap.add_argument("--inc-sets", default="msr_short_no_stat,full_v3")
    ap.add_argument("--inc-targets", default="rv60,act60")
    ap.add_argument("--sets-json", default=os.path.join(
        "autoresearch", "feature_diag", "tw_1min_featfilter", "t004_sets.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    syms = ([s for s in args.symbols.split(",") if s] if args.symbols
            else list_cached_symbols(args.cache_dir))
    if args.max_symbols:
        syms = syms[: args.max_symbols]
    print(f"=== act_sizing_probe stage={args.stage} | {len(syms)} symbols ===",
          flush=True)

    if args.stage == "targets":
        out, verdict = run_targets(args, syms)
    else:
        out, verdict = run_increment(args, syms)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n{verdict}\n-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
