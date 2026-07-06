"""Regime-conditioning diagnostics (tw_regime_conditioning campaign).

Question: instead of chasing a single distribution-stable dataset (L1 dead,
L2 stuck at the 0.807 residual floor, L3 weak — drift is a market-wide
within-name regime non-stationarity), condition on an observable, causally
computable regime state z and honestly test:

  A. within-state P(x) stability   — per-state early/late pooled domain-AUC
                                     vs the unconditional baseline;
  B. within-state P(y|x,z)         — per-state late-fold MI_LB vs P(y|x);
  C. online usability of z         — occupancy / episode run-length structure.

Discipline (preregistered in autoresearch/feature_diag/tw_regime_conditioning/
rc_design.md):
* Train-internal only (cache holds pre-2022 rows); frozen Test is a separate
  one-shot stage that only runs if a preregistered lever criterion is met.
* z thresholds are calibrated on the EARLY third of Train only; no expanding
  ranks (L3 lesson: expanding percentile injects time).
* Every conditional comparison carries a shuffled-z null: circularly roll the
  z series (market z: one calendar offset per replicate shared by the pool;
  per-symbol z: independent per-symbol offsets). Rolling preserves occupancy
  and episode run structure while destroying alignment with x — the null is
  size-matched AND calendar-episode-matched by construction (L-UG01/02).
* Primary split within a cell = per-symbol relative time terciles (protocol of
  the 0.807 baseline); a pooled-calendar-tercile control split is reported per
  state (divergence flags fold-geometry artifacts, L-UG02).

Subcommands
-----------
zbuild  z candidates: thresholds, occupancy, episode run lengths -> JSON.
sweep   Question A: within-state domain-AUC (+ full109 mechanism cells,
        calendar-split control, shuffled-z null) -> JSON.
mi      Question B: conditional late-fold MI_LB (per-state fit/read, global-fit
        diagnostic, shuffled-z null) -> JSON.

Example
-------
    uv run python tools/feature_diagnostics/dist_stable/regime_conditioning.py \
        sweep --metrics autoresearch/feature_diag/tw_universe_gate/symbol_metrics.csv \
        --out autoresearch/feature_diag/tw_regime_conditioning/rc_001_sweep.json
"""
from __future__ import annotations

import argparse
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

from tools.feature_diagnostics.dist_stable import domain_diag as dd
from tools.feature_diagnostics.dist_stable.universe_gate import (
    PRIOR_CACHE, STABLE49_CAP, STABLE49_DROP, load_symbol_cache,
)
from tools.feature_diagnostics.tw_supervised_lstm_probe import (
    _hgb, _proba3, discretize, mi_lb_readout, mi_lower_bound, tercile_edges,
)

Z_CANDIDATES = ("mkt_vol2", "mkt_quad4", "sym_quad4")
HORIZONS = (1, 5, 20)
VOL_Q = 0.66          # regime_atr_high_quantile default, kept for comparability
SIG_W, SMA_W = 20, 50  # sigma20 / SMA50 windows (causal, rolling only)
N_FOLDS = 3
MIN_XSEC = 100         # min cross-section count for a valid market-z date


# ───────────────────────── pool + per-symbol base ─────────────────────────
def pool_symbols(metrics_csv: str, liq_pct: float) -> list:
    df = pd.read_csv(metrics_csv)
    dv = df["dollar_vol_med_train"]
    floor = np.nanpercentile(dv, liq_pct)
    return sorted(df.loc[dv >= floor, "symbol"].tolist())


def per_symbol_base(close: np.ndarray):
    """sigma20 (rolling std of log-close returns) and trend (Close/SMA50 - 1).
    Causal rolling windows only."""
    s = pd.Series(close, dtype=float)
    logret = np.log(s / s.shift(1))
    sigma = logret.rolling(SIG_W, min_periods=10).std()
    sma = s.rolling(SMA_W, min_periods=25).mean()
    trend = s / sma - 1.0
    return sigma.to_numpy(), trend.to_numpy()


def quadrant(trend: np.ndarray, volhigh: np.ndarray, valid: np.ndarray):
    """0=BullHigh 1=BullLow 2=BearHigh 3=BearLow (regime_features semantics)."""
    z = np.full(len(trend), -1, dtype=np.int64)
    bull = trend > 0
    z[valid & bull & volhigh] = 0
    z[valid & bull & ~volhigh] = 1
    z[valid & ~bull & volhigh] = 2
    z[valid & ~bull & ~volhigh] = 3
    return z


def sym_quad_z(sigma: np.ndarray, trend: np.ndarray) -> np.ndarray:
    """Per-symbol quadrant; vol threshold = q0.66 of the symbol's OWN fold0."""
    n = len(sigma)
    f0 = (np.arange(n) * N_FOLDS // max(n, 1)) == 0
    v0 = sigma[f0]
    v0 = v0[np.isfinite(v0)]
    if len(v0) < 30:
        return np.full(n, -1, dtype=np.int64)
    thr = float(np.quantile(v0, VOL_Q))
    valid = np.isfinite(sigma) & np.isfinite(trend)
    return quadrant(trend, sigma > thr, valid)


def build_market(symbols: list, cache_tag: str) -> pd.DataFrame:
    """Cross-sectional median sigma20 / trend per trading date over the pool."""
    frames = []
    for sym in symbols:
        c = load_symbol_cache(sym, tag=cache_tag)
        if c is None:
            continue
        sig, tr = per_symbol_base(c["close"])
        frames.append(pd.DataFrame(
            {"date": c["date"], "sig": sig, "tr": tr}))
    g = pd.concat(frames).groupby("date").agg(
        V=("sig", "median"), T=("tr", "median"), n=("sig", "count"))
    g = g.sort_index()
    g.loc[g["n"] < MIN_XSEC, ["V", "T"]] = np.nan
    return g


def market_z(mkt: pd.DataFrame) -> dict:
    """Market z series (per calendar date). Threshold from the EARLY third of
    the Train calendar only. Returns {name: pd.Series[int state]} + meta."""
    # Coverage cliff: only ~44 pool symbols reach back to 2012; the
    # cross-section clears MIN_XSEC from ~2017-06. Calibrate on the early
    # third of the VALID market calendar (still Train-early-only, causal);
    # rows on invalid dates carry z = -1 and drop out of every cell.
    valid_dates = mkt.index[mkt["V"].notna() & mkt["T"].notna()].to_numpy()
    if len(valid_dates) < 300:
        raise RuntimeError(
            f"only {len(valid_dates)} valid market dates (cross-section "
            f"under MIN_XSEC={MIN_XSEC}) — cache incomplete or pool too small")
    t1 = valid_dates[len(valid_dates) // 3]
    early_v = mkt.loc[(mkt.index < t1), "V"].dropna()
    thr = float(np.quantile(early_v, VOL_Q))
    valid = mkt["V"].notna() & mkt["T"].notna()
    volhigh = (mkt["V"] > thr).to_numpy()
    z2 = np.full(len(mkt), -1, dtype=np.int64)
    z2[valid.to_numpy()] = volhigh[valid.to_numpy()].astype(int)
    z4 = quadrant(mkt["T"].to_numpy(), volhigh, valid.to_numpy())
    return {
        "mkt_vol2": pd.Series(z2, index=mkt.index),
        "mkt_quad4": pd.Series(z4, index=mkt.index),
        "meta": {"vol_thr": thr, "calib_end_date": str(pd.to_datetime(t1)),
                 "n_dates": int(len(mkt)),
                 "n_valid_dates": int(valid.sum())},
    }


def run_lengths(z: np.ndarray) -> dict:
    """Episode run-length stats per state of one integer series."""
    out = {}
    if len(z) == 0:
        return out
    change = np.flatnonzero(np.diff(z) != 0)
    starts = np.r_[0, change + 1]
    ends = np.r_[change, len(z) - 1]
    for s in sorted(set(z[starts]) - {-1}):
        m = z[starts] == s
        L = (ends - starts + 1)[m]
        out[str(s)] = {"n_episodes": int(m.sum()),
                       "len_p25": float(np.percentile(L, 25)),
                       "len_med": float(np.median(L)),
                       "len_p75": float(np.percentile(L, 75))}
    return out


# ───────────────────────── pooled panel with z ─────────────────────────
def load_panel(symbols, mktz: dict, cache_tag: str, horizons=HORIZONS,
               max_rows_per_sym=2000):
    """Single pooled load. Per symbol: features, close, date, unconditional
    per-symbol folds, all z candidates, and FULL-LENGTH forward log returns
    (labels computed before subsampling — L-FF01 methodology)."""
    F, DATE, FOLD, SYM, kept = [], [], [], [], []
    Z = {c: [] for c in Z_CANDIDATES}
    FUT = {h: [] for h in horizons}
    feats = None
    mkt_map = {c: dict(zip(mktz[c].index.to_numpy(), mktz[c].to_numpy()))
               for c in ("mkt_vol2", "mkt_quad4")}
    for sym in symbols:
        c = load_symbol_cache(sym, tag=cache_tag)
        if c is None:
            continue
        if feats is None:
            feats = c["cols"]
        if c["cols"] != feats:
            continue
        feat, close, date = c["feat"], c["close"], c["date"]
        n = len(feat)
        sig, tr = per_symbol_base(close)
        zs = {"sym_quad4": sym_quad_z(sig, tr)}
        for cand in ("mkt_vol2", "mkt_quad4"):
            zs[cand] = np.array([mkt_map[cand].get(d, -1) for d in date],
                                dtype=np.int64)
        futs = {}
        for h in horizons:
            f = np.log(np.roll(close, -h) / close)
            f[-h:] = np.nan
            futs[h] = f
        fold = (np.arange(n) * N_FOLDS // max(n, 1)).clip(0, N_FOLDS - 1)
        if max_rows_per_sym and n > max_rows_per_sym:
            sel = np.linspace(0, n - 1, max_rows_per_sym).astype(int)
            feat, close, date, fold = feat[sel], close[sel], date[sel], fold[sel]
            zs = {k: v[sel] for k, v in zs.items()}
            futs = {h: v[sel] for h, v in futs.items()}
        F.append(feat); DATE.append(date); FOLD.append(fold)
        SYM.append(np.full(len(feat), len(kept)))
        for cand in Z_CANDIDATES:
            Z[cand].append(zs[cand])
        for h in horizons:
            FUT[h].append(futs[h])
        kept.append(sym)
    return {
        "X": np.vstack(F), "date": np.concatenate(DATE),
        "fold": np.concatenate(FOLD), "sym": np.concatenate(SYM),
        "z": {c: np.concatenate(Z[c]) for c in Z_CANDIDATES},
        "fut": {h: np.concatenate(FUT[h]) for h in horizons},
        "feats": feats, "symbols": kept,
    }


def relative_folds(sym_id: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-symbol relative time terciles over the rows in `mask` (panel rows
    are chronological per symbol). Returns fold ids aligned to mask rows."""
    s = sym_id[mask]
    df = pd.DataFrame({"s": s})
    k = df.groupby("s").cumcount().to_numpy()
    cnt = df.groupby("s")["s"].transform("size").to_numpy()
    return (k * N_FOLDS // np.maximum(cnt, 1)).clip(0, N_FOLDS - 1)


def calendar_folds(date_masked: np.ndarray) -> np.ndarray:
    """Pooled calendar terciles over the rows of one cell (control split)."""
    q1, q2 = np.quantile(date_masked, [1 / 3, 2 / 3])
    return np.where(date_masked <= q1, 0,
                    np.where(date_masked <= q2, 1, 2)).astype(np.int64)


def roll_z(panel: dict, cand: str, mktz: dict, rng: np.random.RandomState):
    """Shuffled-z null draw: circularly roll z, preserving occupancy and
    episode structure while destroying alignment with x."""
    if cand.startswith("mkt"):
        ser = mktz[cand]
        k = rng.randint(250, len(ser) - 250)
        rolled = dict(zip(ser.index.to_numpy(), np.roll(ser.to_numpy(), k)))
        return np.array([rolled.get(d, -1) for d in panel["date"]],
                        dtype=np.int64)
    z = panel["z"][cand].copy()
    sym = panel["sym"]
    for s in np.unique(sym):
        m = sym == s
        n = int(m.sum())
        if n < 150:
            continue
        z[m] = np.roll(z[m], rng.randint(60, n - 60))
    return z


# ───────────────────────── stage: zbuild ─────────────────────────
def stage_zbuild(args):
    symbols = pool_symbols(args.metrics, args.liq_pct)
    print(f"pool: {len(symbols)} symbols (liq >= p{args.liq_pct:g})", flush=True)
    mkt = build_market(symbols, args.cache_tag)
    mktz = market_z(mkt)
    panel = load_panel(symbols, mktz, args.cache_tag)
    out = {"config": vars(args), "n_symbols": len(panel["symbols"]),
           "n_rows": int(len(panel["X"])), "market_meta": mktz["meta"],
           "candidates": {}}
    years = np.asarray(pd.to_datetime(panel["date"]).year)
    for cand in Z_CANDIDATES:
        z = panel["z"][cand]
        valid = z >= 0
        occ = {str(s): float((z == s).sum() / max(valid.sum(), 1))
               for s in sorted(set(z[valid]))}
        occ_fold = {f"fold{f}": {str(s): float(
            ((z == s) & (panel["fold"] == f)).sum()
            / max((valid & (panel["fold"] == f)).sum(), 1))
            for s in sorted(set(z[valid]))} for f in range(N_FOLDS)}
        occ_year = {}
        for y in sorted(set(years)):
            m = valid & (years == y)
            if m.sum() < 1000:
                continue
            occ_year[str(y)] = {str(s): round(float((z[m] == s).mean()), 3)
                                for s in sorted(set(z[valid]))}
        if cand.startswith("mkt"):
            runs = run_lengths(mktz[cand].to_numpy())
        else:  # pooled per-symbol run lengths
            med = {}
            for s in np.unique(panel["sym"]):
                r = run_lengths(z[panel["sym"] == s])
                for st, d in r.items():
                    med.setdefault(st, []).append(d["len_med"])
            runs = {st: {"n_symbols": len(v),
                         "len_med_of_med": float(np.median(v))}
                    for st, v in med.items()}
        out["candidates"][cand] = {
            "valid_frac": float(valid.mean()), "occupancy": occ,
            "occupancy_by_fold": occ_fold, "occupancy_by_year": occ_year,
            "episode_runs": runs,
        }
    json.dump(out, open(args.out, "w"), indent=1, default=str)
    print(json.dumps({c: out["candidates"][c]["occupancy"]
                      for c in Z_CANDIDATES}, indent=1))
    print(f"wrote {args.out}")


# ───────────────────────── stage: sweep (question A) ─────────────────────────
def eval_states_auc(panel, z, fidx, max_pool, seed, with_extras=False,
                    feats=None):
    """Per-state within-state domain-AUC (+ optional KL / calendar control /
    calendar span). Returns per-state dict + occupancy-weighted AUC."""
    X, date, sym = panel["X"], panel["date"], panel["sym"]
    states = sorted(set(z[z >= 0]))
    cells, w_auc, w_n = {}, 0.0, 0
    for s in states:
        m = z == s
        n = int(m.sum())
        cell = {"n_rows": n}
        if n >= 3000:
            folds = relative_folds(sym, m)
            auc, n_auc = dd.domain_classifier_auc(
                X[m][:, fidx], folds, n_folds=N_FOLDS, max_pool=max_pool,
                seed=seed)
            cell.update({"auc": auc, "n_auc_rows": n_auc})
            if np.isfinite(auc):
                w_auc += auc * n
                w_n += n
            if with_extras:
                cal = calendar_folds(date[m])
                cauc, _ = dd.domain_classifier_auc(
                    X[m][:, fidx], cal, n_folds=N_FOLDS, max_pool=max_pool,
                    seed=seed)
                kls = dd.per_feature_kl(X[m][:, fidx], folds, feats,
                                        n_folds=N_FOLDS)
                d = pd.Series(pd.to_datetime(date[m]))
                cell.update({
                    "auc_calendar_split": cauc,
                    "mean_kl": float(np.mean([k for _, k in kls])),
                    "top_drift": [[f, round(k, 4)] for f, k in kls[:3]],
                    "date_med_f0": str(d[folds == 0].median().date()),
                    "date_med_f2": str(d[folds == 2].median().date()),
                    "span_days": int((d.max() - d.min()).days),
                })
        cells[str(s)] = cell
    return cells, (w_auc / w_n if w_n else float("nan")), w_n


def stage_sweep(args):
    symbols = pool_symbols(args.metrics, args.liq_pct)
    mkt = build_market(symbols, args.cache_tag)
    mktz = market_z(mkt)
    panel = load_panel(symbols, mktz, args.cache_tag)
    feats = panel["feats"]
    st49 = dd.filter_features(feats, STABLE49_CAP, STABLE49_DROP)
    fs_map = {"stable49": np.array([feats.index(f) for f in st49]),
              "full109": np.arange(len(feats))}
    names_map = {"stable49": st49, "full109": feats}
    cands = [c.strip() for c in args.z_candidates.split(",") if c.strip()]
    results = {"config": vars(args), "n_symbols": len(panel["symbols"]),
               "n_rows": int(len(panel["X"])), "market_meta": mktz["meta"],
               "candidates": {}}
    t0 = time.time()
    for cand in cands:
        z = panel["z"][cand]
        valid = z >= 0
        r = {"valid_rows": int(valid.sum())}
        # unconditional baseline on the SAME eligible rows, same protocol
        for fs, fidx in fs_map.items():
            folds = relative_folds(panel["sym"], valid)
            auc, n_auc = dd.domain_classifier_auc(
                panel["X"][valid][:, fidx], folds, n_folds=N_FOLDS,
                max_pool=args.max_pool, seed=args.seed)
            r[f"uncond_auc_{fs}"] = auc
            print(f"[{time.time()-t0:6.0f}s] {cand} uncond {fs}: {auc:.4f}",
                  flush=True)
        # real conditional cells
        for fs, fidx in fs_map.items():
            cells, w, w_n = eval_states_auc(
                panel, np.where(valid, z, -1), fidx, args.max_pool, args.seed,
                with_extras=(fs == "stable49"), feats=names_map[fs])
            r[f"states_{fs}"] = cells
            r[f"cond_auc_w_{fs}"] = w
            r[f"cond_w_n_{fs}"] = w_n
            r[f"delta_{fs}"] = r[f"uncond_auc_{fs}"] - w
            print(f"[{time.time()-t0:6.0f}s] {cand} cond {fs}: weighted "
                  f"{w:.4f} (uncond {r[f'uncond_auc_{fs}']:.4f})", flush=True)
        # shuffled-z null (stable49 only, primary judgment set)
        rng = np.random.RandomState(7)
        null_w, null_unc, null_delta = [], [], []
        for rep in range(args.null_reps):
            zn = roll_z(panel, cand, mktz, rng)
            vn = zn >= 0
            foldsn = relative_folds(panel["sym"], vn)
            unc, _ = dd.domain_classifier_auc(
                panel["X"][vn][:, fs_map["stable49"]], foldsn,
                n_folds=N_FOLDS, max_pool=args.max_pool, seed=args.seed + rep)
            _, w, _ = eval_states_auc(panel, zn, fs_map["stable49"],
                                      args.max_pool, args.seed + rep)
            null_w.append(w); null_unc.append(unc)
            null_delta.append(unc - w)
            print(f"[{time.time()-t0:6.0f}s] {cand} null#{rep}: cond_w "
                  f"{w:.4f} uncond {unc:.4f}", flush=True)
        r["null_cond_w"] = null_w
        r["null_uncond"] = null_unc
        r["null_delta"] = null_delta
        r["null_cond_w_p5"] = float(np.percentile(null_w, 5))
        r["null_delta_p95"] = float(np.percentile(null_delta, 95))
        # preregistered A criterion (rc_design.md §5)
        r["A_lever"] = bool(
            (r["delta_stable49"] >= 0.03)
            and (r["cond_auc_w_stable49"] < r["null_cond_w_p5"]))
        results["candidates"][cand] = r
    json.dump(results, open(args.out, "w"), indent=1, default=str)
    print(f"wrote {args.out}")
    for cand in cands:
        r = results["candidates"][cand]
        print(f"{cand}: uncond {r['uncond_auc_stable49']:.4f} -> cond_w "
              f"{r['cond_auc_w_stable49']:.4f} (null_p5 "
              f"{r['null_cond_w_p5']:.4f}) A_lever={r['A_lever']}")


# ───────────────────────── stage: mi (question B) ─────────────────────────
def labels_for(panel, h, valid):
    """Per-symbol tercile labels of forward-h log return over `valid` rows;
    edges fit on the early unconditional folds of the valid rows only."""
    y = np.full(len(panel["fut"][h]), -1, dtype=np.int64)
    fut, sym = panel["fut"][h], panel["sym"]
    folds = np.full(len(y), -1, dtype=np.int64)
    folds[valid] = relative_folds(sym, valid)
    for s in np.unique(sym[valid]):
        m = valid & (sym == s)
        edges = tercile_edges(fut[m & (folds < N_FOLDS - 1)])
        if not np.isfinite(edges[0]):
            continue
        y[m] = discretize(fut[m], edges)
    return y, folds


def mi_cell(X, y, folds, fidx, fit_cap, read_cap, seed, fast=False):
    fit_m = (folds < N_FOLDS - 1) & (folds >= 0) & (y >= 0)
    read_m = (folds == N_FOLDS - 1) & (y >= 0)
    Xf, yf = X[fit_m][:, fidx], y[fit_m]
    Xr, yr = X[read_m][:, fidx], y[read_m]
    rng = np.random.RandomState(seed)
    if len(yf) > fit_cap:
        i = rng.choice(len(yf), fit_cap, replace=False)
        Xf, yf = Xf[i], yf[i]
    if len(yr) > read_cap:
        i = rng.choice(len(yr), read_cap, replace=False)
        Xr, yr = Xr[i], yr[i]
    return float(mi_lb_readout(Xf, yf, Xr, yr, fast=fast, seed=seed)), \
        int(read_m.sum())


def stage_mi(args):
    symbols = pool_symbols(args.metrics, args.liq_pct)
    mkt = build_market(symbols, args.cache_tag)
    mktz = market_z(mkt)
    panel = load_panel(symbols, mktz, args.cache_tag)
    feats = panel["feats"]
    st49 = dd.filter_features(feats, STABLE49_CAP, STABLE49_DROP)
    fidx = np.array([feats.index(f) for f in st49])
    cands = [c.strip() for c in args.z_candidates.split(",") if c.strip()]
    horizons = [int(h) for h in args.horizons.split(",") if h]
    X, sym = panel["X"], panel["sym"]
    results = {"config": vars(args), "n_symbols": len(panel["symbols"]),
               "candidates": {}}
    t0 = time.time()
    for cand in cands:
        z = panel["z"][cand]
        valid = z >= 0
        r = {}
        for h in horizons:
            y, folds = labels_for(panel, h, valid)
            hres = {}
            # unconditional P(y|x): fit early, read late, same eligible rows
            mi_u, n_read = mi_cell(X, y, folds, fidx, args.fit_cap,
                                   args.read_cap, args.seed)
            hres["mi_uncond"] = mi_u
            # global-fit / per-state-read diagnostic
            fit_m = (folds >= 0) & (folds < N_FOLDS - 1) & (y >= 0)
            Xf, yf = X[fit_m][:, fidx], y[fit_m]
            rng = np.random.RandomState(args.seed)
            if len(yf) > args.fit_cap:
                i = rng.choice(len(yf), args.fit_cap, replace=False)
                Xf, yf = Xf[i], yf[i]
            gclf = _hgb(False, args.seed).fit(Xf, yf)
            # per-state fit/read (the conditioning claim)
            states = sorted(set(z[valid]))
            w_mi, w_n, cells = 0.0, 0, {}
            for s in states:
                sm = z == s
                sf = np.full(len(z), -1, dtype=np.int64)
                sf[sm] = relative_folds(sym, sm)
                mi_s, n_s = mi_cell(X, y, sf, fidx, args.fit_cap,
                                    args.read_cap, args.seed)
                read_m = (sf == N_FOLDS - 1) & (y >= 0)
                gmi = float(mi_lower_bound(
                    y[read_m], _proba3(gclf, X[read_m][:, fidx]))) \
                    if read_m.sum() >= 80 else float("nan")
                cells[str(s)] = {"mi_state_fit": mi_s, "n_read": n_s,
                                 "mi_global_fit": gmi}
                if np.isfinite(mi_s):
                    w_mi += mi_s * n_s
                    w_n += n_s
            hres["states"] = cells
            hres["mi_cond_w"] = w_mi / w_n if w_n else float("nan")
            hres["delta"] = hres["mi_cond_w"] - mi_u
            print(f"[{time.time()-t0:6.0f}s] {cand} h{h}: uncond {mi_u:.5f} "
                  f"cond_w {hres['mi_cond_w']:.5f}", flush=True)
            # shuffled-z null on the conditional gain
            rng = np.random.RandomState(7)
            null_d = []
            for rep in range(args.null_reps):
                zn = roll_z(panel, cand, mktz, rng)
                vn = zn >= 0
                yn, foldn = labels_for(panel, h, vn)
                miu_n, _ = mi_cell(X, yn, foldn, fidx, args.null_cap,
                                   args.null_cap, args.seed + rep, fast=True)
                wm, wn = 0.0, 0
                for s in sorted(set(zn[vn])):
                    sm = zn == s
                    sf = np.full(len(zn), -1, dtype=np.int64)
                    sf[sm] = relative_folds(sym, sm)
                    mi_s, n_s = mi_cell(X, yn, sf, fidx, args.null_cap,
                                        args.null_cap, args.seed + rep,
                                        fast=True)
                    if np.isfinite(mi_s):
                        wm += mi_s * n_s
                        wn += n_s
                null_d.append((wm / wn if wn else float("nan")) - miu_n)
            hres["null_delta"] = null_d
            hres["null_delta_p95"] = float(np.nanpercentile(null_d, 95))
            hres["B_lever"] = bool(
                (hres["delta"] >= 0.005)
                and (hres["delta"] > hres["null_delta_p95"]))
            r[f"h{h}"] = hres
        results["candidates"][cand] = r
    json.dump(results, open(args.out, "w"), indent=1, default=str)
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description="regime-conditioning diagnostics")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--metrics", default=(
        "autoresearch/feature_diag/tw_universe_gate/symbol_metrics.csv"))
    common.add_argument("--cache-dir", default=PRIOR_CACHE)
    common.add_argument("--cache-tag", default="zscore")
    common.add_argument("--liq-pct", type=float, default=25)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--z-candidates", default=",".join(Z_CANDIDATES))
    common.add_argument("--out", required=True)

    sub.add_parser("zbuild", parents=[common])

    s = sub.add_parser("sweep", parents=[common])
    s.add_argument("--max-pool", type=int, default=120_000)
    s.add_argument("--null-reps", type=int, default=8)

    m = sub.add_parser("mi", parents=[common])
    m.add_argument("--horizons", default="1,5,20")
    m.add_argument("--fit-cap", type=int, default=150_000)
    m.add_argument("--read-cap", type=int, default=300_000)
    m.add_argument("--null-cap", type=int, default=60_000)
    m.add_argument("--null-reps", type=int, default=8)

    args = ap.parse_args()
    dd.CACHE_DIR = args.cache_dir
    if args.cmd == "zbuild":
        stage_zbuild(args)
    elif args.cmd == "sweep":
        stage_sweep(args)
    else:
        stage_mi(args)


if __name__ == "__main__":
    main()
