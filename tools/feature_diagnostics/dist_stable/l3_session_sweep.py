"""1-min L3-normalization native re-scan + per-session effect measurement.

tw_1min_l3session campaign (follow-up to tw_1min_featfilter). Two stages, both
entirely Train-internal (Test / post-2022 is never touched here):

--stage l3   (T001/T002)
  Does zscore(w=100) remain the joint domain-AUC frontier winner natively at
  1MIN, and can rank-type transforms "rescue" the rejected MS_BodyRatio_1/5
  (tick-granularity drift that rolling zscore provably cannot normalize)?

  Cost structure exploited: v3 normalization is a pure per-column rolling
  transform applied AFTER feature computation (~267s/symbol is all feature
  work). So we build ONE raw-feature cache (normalize passthrough + clip none)
  and apply every L3 variant as a cheap post-hoc transform that replicates
  the processor's `_normalize_one` + `_apply_clip` + skip-prefix exemptions +
  post-normalize ffill/fillna(0) semantics exactly. The `cacheref` arm loads
  the existing processor-built zscore(w=100)+hard cache and serves both as
  fidelity anchor (vs post-hoc zscore100) and as the official MI floor
  (ff_002: full_v3 AUC 0.9172 / MI mean +0.0446).

--stage session   (T003)
  How much do overnight-glued bar-based horizons contribute to drift and MI?
  (TW trades 09:00-13:30 continuously — no lunch break; session = calendar
  day.) Cheap, processor-untouched measurement on the existing zscore cache:
  per-session labels (forward returns crossing a session boundary excluded,
  edges refit on within-session early rows) vs bar-based labels, plus a
  cross-boundary-rows-only MI readout, plus time-of-day-stratified (open30 /
  mid / close30) domain-AUC and KL.

Decision rule (l3 stage, PAPER §5.7 frontier): among variants whose mean
late-fold MI_LB >= the cacheref floor, pick the lowest domain-AUC.

Examples
--------
    uv run python tools/feature_diagnostics/dist_stable/l3_session_sweep.py \
        --stage l3 \
        --manifest autoresearch/feature_diag/tw_dist_stable/l4_manifest.csv \
        --out autoresearch/feature_diag/tw_1min_l3session/l3s_001_l3sweep.json

    uv run python tools/feature_diagnostics/dist_stable/l3_session_sweep.py \
        --stage session \
        --manifest autoresearch/feature_diag/tw_dist_stable/l4_manifest.csv \
        --sets-json autoresearch/feature_diag/tw_1min_featfilter/t004_sets.json \
        --out autoresearch/feature_diag/tw_1min_l3session/l3s_003_session.json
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

from tools.feature_diagnostics.dist_stable.domain_diag import (
    available_npy_symbols, domain_classifier_auc, per_feature_kl, select_variant,
)
from tools.feature_diagnostics.dist_stable.family_sweep import (
    DEFAULT_CACHE, build_hp_1min, cache_path as zs_cache_path, ensure_cache,
    family_of, label_drift, spearman_ic_matrix,
)
from tools.feature_diagnostics.tw_supervised_lstm_probe import (
    discretize, mi_lb_readout, null_band, tercile_edges,
)

# must mirror the v3 processor's _NORMALIZE_SKIP_PREFIXES (default)
SKIP_PREFIXES = ("RSI_", "BB_Position_", "BB_Width_", "Regime_")

RESCUE_FEATURES = ("MS_BodyRatio_1", "MS_BodyRatio_5")  # H2 rescue metric


# ───────────────────────── raw-feature cache ─────────────────────────
def raw_cache_path(cache_dir: str, symbol: str) -> str:
    # 'rawnf' = raw scale, no tail fill (NaN gaps preserved)
    return os.path.join(cache_dir,
                        symbol.upper().replace(".", "_") + "_v3_rawnf_hm.npz")


def build_hp_raw(datapath: str, kline_freq: str):
    """v3 hp whose normalization is a no-op (unknown method → `_normalize_one`
    passthrough; clip 'none') AND whose tail ffill/fillna is disabled
    (diag_skip_tail_fill). NaN gaps (e.g. MS_BodyRatio zero-range windows) are
    preserved so post-hoc transforms can replicate the processor's
    normalize→fill order — the fill order is load-bearing: filling at raw
    scale first collapses MS_BodyRatio_1 KL 0.22→0.01 (smoke, 3 syms) because
    the NaN/stale-fill run structure is itself a drift carrier."""
    hp = build_hp_1min(datapath, kline_freq)
    hp.data.normalize_method = "raw_passthrough"  # set programmatically only
    hp.data.clip_strategy = "none"
    hp.data.diag_skip_tail_fill = True
    return hp


def ensure_raw_cache(symbols, hp, cache_dir, train_end, feats_ref=None):
    """Same shape as family_sweep.ensure_cache but writing *_v3_rawfeat_hm.npz.
    feats_ref (from the existing zscore cache) pins column order so raw and
    zscore caches stay row/column aligned."""
    from modules.load_data import DataLoader
    from tools.feature_diagnostics._lib import build_processor, feature_columns_of

    os.makedirs(cache_dir, exist_ok=True)
    loader = DataLoader(hp)
    processor = build_processor(hp)
    feats = feats_ref
    hit = made = skipped = 0
    for sym in symbols:
        cp = raw_cache_path(cache_dir, sym)
        if os.path.exists(cp):
            hit += 1
            if feats is None:
                with np.load(cp, allow_pickle=True) as z:
                    feats = list(z["feat_cols"])
            continue
        t0 = time.time()
        raw = None
        for df, s in loader.load_stocks([sym], force_raw=True):
            if s == sym and df is not None and not df.empty:
                raw = df
                break
        if raw is None:
            skipped += 1
            print(f"  raw-cache: {sym} no raw data — skip", flush=True)
            continue
        proc = processor.process(raw.copy())
        if "Date" not in proc.columns:
            skipped += 1
            continue
        proc["Date"] = pd.to_datetime(proc["Date"])
        proc = proc[proc["Date"] < train_end].reset_index(drop=True)
        if len(proc) < 5000:
            skipped += 1
            print(f"  raw-cache: {sym} only {len(proc)} train bars — skip",
                  flush=True)
            continue
        fcols = feature_columns_of(proc)
        if feats is None:
            feats = fcols
        common = [c for c in feats if c in proc.columns]
        np.savez_compressed(
            cp,
            feat=proc[common].to_numpy(dtype=np.float32),
            feat_cols=np.array(common, dtype=object),
            close=proc["Close"].to_numpy(dtype=np.float64),
            date=proc["Date"].astype("int64").to_numpy(),
        )
        made += 1
        print(f"  raw-cache: {sym} → {len(proc)} rows × {len(common)} feats "
              f"({time.time()-t0:.0f}s)  [{hit} hit/{made} new/{skipped} skip]",
              flush=True)
    print(f"  raw-cache done: {hit} hit, {made} new, {skipped} skip", flush=True)
    return feats


# ───────────────────────── L3 variant transforms ─────────────────────────
def parse_variant(name: str) -> dict:
    if name == "cacheref":
        return {"name": name, "kind": "cacheref"}
    base, prefill = name, False
    if name.startswith("prefill_"):
        base, prefill = name[len("prefill_"):], True
    if base.startswith("zscore"):
        rest = base[len("zscore"):]
        clip = "hard"
        if rest.endswith("_soft"):
            clip, rest = "soft", rest[: -len("_soft")]
        spec = {"kind": "zscore", "w": int(rest), "clip": clip}
    elif base.startswith("rank"):
        spec = {"kind": "rank", "w": int(base[4:]), "clip": "hard"}
    elif base.startswith("tanh"):
        spec = {"kind": "tanh", "w": int(base[4:]), "clip": "hard"}
    else:
        raise ValueError(f"unknown L3 variant: {name}")
    spec.update({"name": name, "prefill": prefill})
    return spec


def apply_clip(z: pd.DataFrame, strategy: str) -> pd.DataFrame:
    if strategy == "hard":
        return z.clip(-3.0, 3.0)
    if strategy == "soft":
        return 3.0 * np.tanh(z / 3.0)
    if strategy == "winsorize":
        return z.clip(-2.5, 2.5)
    return z


def transform_raw(feat: np.ndarray, feats: list[str], spec: dict) -> np.ndarray:
    """Post-hoc replication of the v3 processor normalization on a
    NaN-preserving raw-feature matrix. Faithful order = transform (NaN gaps
    propagate through the rolling stats exactly as in-processor) → clip →
    ffill → fillna(0). prefill=True is a deliberately DIFFERENT pipeline
    variant: gaps are filled at raw scale BEFORE normalizing (kills the
    stale-fill run structure). Skip-prefix columns are never normalized but
    still get the processor's tail ffill+fillna."""
    df = pd.DataFrame(feat, columns=feats)
    cols = [c for c in feats if not c.startswith(SKIP_PREFIXES)]
    skip = [c for c in feats if c.startswith(SKIP_PREFIXES)]
    sub = df[cols].astype(np.float64)
    if spec["prefill"]:
        sub = sub.ffill().fillna(0.0)
    w = spec["w"]
    if spec["kind"] in ("zscore", "tanh"):
        m = sub.rolling(window=w).mean()
        s = sub.rolling(window=w).std()
        z = (sub - m) / (s + 1e-8)
        if spec["kind"] == "tanh":
            z = np.tanh(z)
    elif spec["kind"] == "rank":
        min_p = max(50, w // 50)
        z = sub.rolling(window=w, min_periods=min_p).rank(pct=True) * 2.0 - 1.0
    else:
        raise ValueError(spec["kind"])
    z = apply_clip(z, spec["clip"]).ffill().fillna(0.0)
    df[cols] = z.astype(np.float32)
    if skip:
        df[skip] = df[skip].ffill().fillna(0.0).astype(np.float32)
    return df.to_numpy(np.float32)


# ───────────────────────── shared pooling helpers ─────────────────────────
def symbol_labels(close: np.ndarray, n_folds: int, horizons, max_rows: int):
    """fold ids, forward-h log returns + bar-based tercile labels (edges fit on
    early folds, FULL series), and the deterministic subsample index."""
    n = len(close)
    fold = (np.arange(n) * n_folds // max(n, 1)).clip(0, n_folds - 1)
    early = fold < (n_folds - 1)
    futs, ys = {}, {}
    for h in horizons:
        fut = np.log(np.roll(close, -h) / close)
        fut[-h:] = np.nan
        edges = tercile_edges(fut[early & np.isfinite(fut)])
        futs[h] = fut
        ys[h] = discretize(fut, edges) if np.isfinite(edges[0]) \
            else np.full(n, -1, dtype=np.int64)
    if max_rows and n > max_rows:
        sel = np.unique(np.linspace(0, n - 1, max_rows).astype(int))
    else:
        sel = np.arange(n)
    return fold, futs, ys, sel


def capped_fit_read(Xc, y, fit_mask, read_mask, fit_cap, read_cap, rng):
    Xf, yf = Xc[fit_mask], y[fit_mask]
    Xr, yr = Xc[read_mask], y[read_mask]
    if len(yf) > fit_cap:
        s = rng.choice(len(yf), fit_cap, replace=False); s.sort()
        Xf, yf = Xf[s], yf[s]
    if len(yr) > read_cap:
        s = rng.choice(len(yr), read_cap, replace=False); s.sort()
        Xr, yr = Xr[s], yr[s]
    return Xf, yf, Xr, yr


# ───────────────────────── stage: l3 ─────────────────────────
def run_l3(args, syms, train_end):
    horizons = [int(x) for x in args.mi_horizons.split(",") if x]
    rng = np.random.default_rng(args.seed)

    # pin column order to the existing zscore cache
    feats = None
    for sym in syms:
        cp = zs_cache_path(args.cache_dir, sym)
        if os.path.exists(cp):
            with np.load(cp, allow_pickle=True) as z:
                feats = list(z["feat_cols"])
            break
    if feats is None:
        # no zscore cache yet — build it (also needed for cacheref arm)
        feats = ensure_cache(syms, build_hp_1min(args.datapath, args.kline_freq),
                             args.cache_dir, train_end)
    hp_raw = build_hp_raw(args.datapath, args.kline_freq)
    feats_raw = ensure_raw_cache(syms, hp_raw, args.cache_dir, train_end,
                                 feats_ref=feats)
    if feats_raw != feats:
        print(f"  WARNING: raw/zscore cache column mismatch "
              f"({len(feats_raw)} vs {len(feats)})", flush=True)

    # per-symbol labels + subsample index, computed ONCE (labels depend only on
    # close, which is identical across caches; full-series-first per L-FF01)
    per_sym = {}
    usable = []
    for sym in syms:
        rp, zp = raw_cache_path(args.cache_dir, sym), zs_cache_path(args.cache_dir, sym)
        if not (os.path.exists(rp) and os.path.exists(zp)):
            continue
        with np.load(rp, allow_pickle=True) as z:
            close = z["close"]
            n_raw = len(close)
        fold, futs, ys, sel = symbol_labels(close, args.n_folds, horizons,
                                            args.max_rows_per_sym)
        per_sym[sym] = {
            "fold": fold[sel], "sel": sel, "n_raw": n_raw,
            "fut": {h: futs[h][sel] for h in horizons},
            "y3": {h: ys[h][sel] for h in horizons},
        }
        usable.append(sym)
    print(f"labels ready: {len(usable)} symbols", flush=True)

    fold_id = np.concatenate([per_sym[s]["fold"] for s in usable])
    fut_by_h = {h: np.concatenate([per_sym[s]["fut"][h] for s in usable])
                for h in horizons}
    y3_by_h = {h: np.concatenate([per_sym[s]["y3"][h] for s in usable])
               for h in horizons}
    lab_drift = label_drift(fut_by_h, fold_id, args.n_folds)
    early_m = fold_id == 0
    late_m = fold_id == (args.n_folds - 1)
    fit_mask_all = fold_id < (args.n_folds - 1)

    # feature sets for the variant × set interaction grid (T002). full_v3 =
    # all cached features; drop_body15 derived by rule; anything else resolved
    # from --sets-json (e.g. msr_short_no_stat, the ff frozen winner)
    sets: dict[str, list[str]] = {}
    for sname in [s for s in args.l3_sets.split(",") if s]:
        if sname == "full_v3":
            sets[sname] = list(feats)
        elif sname == "drop_body15":
            sets[sname] = [f for f in feats
                           if f not in ("MS_BodyRatio_1", "MS_BodyRatio_5")]
        else:
            with open(args.sets_json) as fh:
                raw_sets = json.load(fh)
            missing = [c for c in raw_sets[sname] if c not in feats]
            if missing:
                print(f"  WARNING [{sname}]: {len(missing)} features absent, "
                      f"skipped: {missing[:5]}...", flush=True)
            sets[sname] = [c for c in raw_sets[sname] if c in feats]
    for sname, fs in sets.items():
        print(f"set [{sname}]: {len(fs)} features", flush=True)

    variants = [parse_variant(v) for v in args.variants.split(",") if v]
    results = []
    floor_row = None
    X_ref = None  # cacheref pooled matrix, for the fidelity check

    for spec in variants:
        t0 = time.time()
        pool = []
        for sym in usable:
            sel = per_sym[sym]["sel"]
            if spec["kind"] == "cacheref":
                with np.load(zs_cache_path(args.cache_dir, sym),
                             allow_pickle=True) as z:
                    cols = list(z["feat_cols"])
                    idx = [cols.index(c) for c in feats]
                    F = z["feat"][:, idx]
                if len(F) != per_sym[sym]["n_raw"]:
                    raise SystemExit(
                        f"row misalignment {sym}: zscore cache {len(F)} rows "
                        f"vs raw {per_sym[sym]['n_raw']} — caches not comparable")
                pool.append(F[sel])
            else:
                with np.load(raw_cache_path(args.cache_dir, sym),
                             allow_pickle=True) as z:
                    cols = list(z["feat_cols"])
                    idx = [cols.index(c) for c in feats]
                    F = z["feat"][:, idx]
                pool.append(transform_raw(F, feats, spec)[sel])
        Xv = np.vstack(pool)
        t_tf = time.time() - t0

        fidelity = None
        if spec["kind"] == "cacheref":
            X_ref = Xv
        elif spec["name"] == f"zscore{args.fidelity_w}" and X_ref is not None:
            d = np.abs(Xv.astype(np.float64) - X_ref.astype(np.float64))
            fidelity = {"frac_gt_1e-3": float((d > 1e-3).mean()),
                        "frac_gt_1e-1": float((d > 1e-1).mean()),
                        "max_abs": float(d.max())}

        # concept-drift check on the transformed features (full set, once per
        # variant; h = signflip_h)
        ich = args.signflip_h if args.signflip_h in horizons else horizons[0]
        ic_e = spearman_ic_matrix(Xv, fut_by_h[ich], early_m)
        ic_l = spearman_ic_matrix(Xv, fut_by_h[ich], late_m)
        m = np.isfinite(ic_e) & np.isfinite(ic_l) & (np.abs(ic_e) >= 0.01)
        tested = int(m.sum())
        flips = int((np.sign(ic_e[m]) != np.sign(ic_l[m]))
                    [np.abs(ic_l[m]) >= 0.01].sum())
        sf = flips / tested if tested else float("nan")

        for sname, fs in sets.items():
            ts = time.time()
            sidx = [feats.index(f) for f in fs]
            Xs = Xv[:, sidx]
            finite = np.isfinite(Xs).all(axis=1)
            auc, n_auc = domain_classifier_auc(
                Xs, fold_id, n_folds=args.n_folds, max_pool=args.max_pool,
                seed=args.seed)
            kl = per_feature_kl(Xs, fold_id, fs, n_folds=args.n_folds)
            kl_d = dict(kl)
            mean_kl = float(np.mean([k for _, k in kl])) if kl else float("nan")
            mis, null_pc = {}, {}
            for h in horizons:
                y = y3_by_h[h]
                valid = finite & (y >= 0)
                Xf, yf, Xr, yr = capped_fit_read(Xs, y, fit_mask_all & valid,
                                                 late_m & valid, args.fit_cap,
                                                 args.read_cap, rng)
                mis[str(h)] = float(mi_lb_readout(Xf, yf, Xr, yr,
                                                  seed=args.seed))
                if spec["kind"] == "cacheref" and sname == "full_v3" \
                        and args.null_offsets > 0:
                    band = null_band(Xf, yf, Xr, yr, args.null_offsets,
                                     min(len(yf), 60_000), rng)
                    j = int(rng.integers(Xf.shape[1]))
                    edges = tercile_edges(Xf[:, j])
                    pf = discretize(Xf[:, j], edges)
                    pr = discretize(Xr[:, j], edges)
                    mp, mq = pf >= 0, pr >= 0
                    pc = float(mi_lb_readout(Xf[mp], pf[mp], Xr[mq], pr[mq],
                                             seed=args.seed))
                    null_pc[str(h)] = {
                        "null_mean": float(np.mean(band)) if band
                        else float("nan"),
                        "null_p95": float(np.quantile(band, 0.95)) if band
                        else float("nan"),
                        "n_null": len(band), "posctrl_mi_lb": pc,
                        "posctrl_feature": fs[j],
                    }
            mi_mean = float(np.mean(list(mis.values())))
            row = {
                "variant": spec["name"], "set": sname,
                "spec": {k: v for k, v in spec.items()},
                "n_features": len(fs),
                "domain_auc": auc, "domain_auc_n": n_auc, "mean_kl": mean_kl,
                "rescue_kl": {f: float(kl_d.get(f, float("nan")))
                              for f in RESCUE_FEATURES},
                "top_drift_features": kl[:8],
                "mi_late_by_h": mis, "mi_late_mean": mi_mean,
                "signflip_rate": sf, "signflip_n_tested": tested,
                "transform_seconds": round(t_tf, 1),
            }
            if fidelity and sname == "full_v3":
                row["fidelity_vs_cacheref"] = fidelity
            if null_pc:
                row["mi_null_posctrl"] = null_pc
            if spec["kind"] == "cacheref" and sname == "full_v3":
                floor_row = row
            results.append(row)
            print(f"  {spec['name']:16s} × {sname:18s} n={len(fs):3d} "
                  f"AUC={auc:.4f}  kl={mean_kl:.4f}  "
                  f"body1_kl={row['rescue_kl'].get('MS_BodyRatio_1', float('nan')):.4f}  "
                  f"MI_late={mi_mean:+.5f} {mis}  "
                  f"({time.time()-ts:.0f}s; tf {t_tf:.0f}s)", flush=True)

    floor = floor_row["mi_late_mean"] if floor_row else float("nan")
    eligible = [r for r in results if r["mi_late_mean"] >= floor]
    pick = sorted(eligible, key=lambda r: (r["domain_auc"], r["n_features"]))[0] \
        if eligible else None

    out = {
        "stage": "l3", "config": vars(args), "symbols": usable,
        "n_rows_pooled": int(len(fold_id)), "n_features": len(feats),
        "label_drift": lab_drift,
        "variants": results,
        "mi_floor_cacheref": floor,
        "picked": pick,
    }
    return out, (f"PICK: {pick['variant']} × {pick['set']} "
                 f"AUC={pick['domain_auc']:.4f} "
                 f"MI={pick['mi_late_mean']:+.5f} (floor {floor:+.5f})"
                 if pick else "PICK: none ≥ cacheref MI floor")


# ───────────────────────── stage: session ─────────────────────────
def run_session(args, syms, train_end):
    horizons = [int(x) for x in args.mi_horizons.split(",") if x]
    rng = np.random.default_rng(args.seed)

    with open(args.sets_json) as fh:
        raw_sets = json.load(fh)
    set_names = [s for s in args.session_sets.split(",") if s]

    feats = None
    POOL = {"X": [], "fold": [], "tod_min": []}
    FUT = {h: [] for h in horizons}
    CROSS = {h: [] for h in horizons}          # bar label crosses a session?
    YSESS = {h: [] for h in horizons}          # session-pure labels (edges: early within)
    YBAR = {h: [] for h in horizons}
    XC = {h: [] for h in horizons}             # cross-rows supplement pool
    FUTC = {h: [] for h in horizons}
    FOLDC = {h: [] for h in horizons}
    usable = []
    for sym in syms:
        cp = zs_cache_path(args.cache_dir, sym)
        if not os.path.exists(cp):
            continue
        with np.load(cp, allow_pickle=True) as z:
            cols = list(z["feat_cols"])
            if feats is None:
                feats = cols
            idx = [cols.index(c) for c in feats if c in cols]
            if len(idx) != len(feats):
                continue
            F = z["feat"][:, idx]
            close = z["close"]
            date = z["date"]
        n = len(close)
        day = date // 86_400_000_000_000            # ns → calendar day (tz-naive)
        tod_min = (date % 86_400_000_000_000) // 60_000_000_000  # minute of day
        fold = (np.arange(n) * args.n_folds // max(n, 1)).clip(0, args.n_folds - 1)
        early = fold < (args.n_folds - 1)
        sel = (np.unique(np.linspace(0, n - 1, args.max_rows_per_sym).astype(int))
               if n > args.max_rows_per_sym else np.arange(n))
        POOL["X"].append(F[sel]); POOL["fold"].append(fold[sel])
        POOL["tod_min"].append(tod_min[sel])
        for h in horizons:
            fut = np.log(np.roll(close, -h) / close)
            fut[-h:] = np.nan
            cross = np.roll(day, -h) != day
            cross[-h:] = True
            within = np.isfinite(fut) & ~cross
            e_bar = tercile_edges(fut[early & np.isfinite(fut)])
            e_ses = tercile_edges(fut[early & within])
            y_bar = discretize(fut, e_bar) if np.isfinite(e_bar[0]) \
                else np.full(n, -1, np.int64)
            y_ses = np.full(n, -1, np.int64)
            if np.isfinite(e_ses[0]):
                y_ses[within] = discretize(fut[within], e_ses)
            FUT[h].append(fut[sel]); CROSS[h].append(cross[sel])
            YBAR[h].append(y_bar[sel]); YSESS[h].append(y_ses[sel])
            # cross-rows supplement (all cross rows, capped) for the readout arm
            ci = np.where(cross & np.isfinite(fut))[0]
            if len(ci) > args.max_cross_per_sym:
                ci = ci[np.unique(np.linspace(0, len(ci) - 1,
                                              args.max_cross_per_sym).astype(int))]
            XC[h].append(F[ci]); FUTC[h].append(fut[ci]); FOLDC[h].append(fold[ci])
        usable.append(sym)
    if not usable:
        raise SystemExit("no cached symbols")
    X = np.vstack(POOL["X"])
    fold_id = np.concatenate(POOL["fold"])
    tod = np.concatenate(POOL["tod_min"])
    print(f"pooled: {len(X)} rows × {len(feats)} feats "
          f"({len(usable)} symbols)", flush=True)
    late_m = fold_id == (args.n_folds - 1)
    fit_m = ~late_m

    out_sets = {}
    for set_name in set_names:
        fs = [f for f in raw_sets[set_name] if f in feats]
        cidx = [feats.index(f) for f in fs]
        Xs = X[:, cidx]
        finite = np.isfinite(Xs).all(axis=1)
        by_h = {}
        for h in horizons:
            fut = np.concatenate(FUT[h])
            cross = np.concatenate(CROSS[h])
            y_bar = np.concatenate(YBAR[h])
            y_ses = np.concatenate(YSESS[h])
            ok_bar = finite & (y_bar >= 0)
            ok_ses = finite & (y_ses >= 0)

            def mi(fitm, readm, y):
                Xf, yf, Xr, yr = capped_fit_read(Xs, y, fitm, readm,
                                                 args.fit_cap, args.read_cap, rng)
                if len(yr) < args.min_read_rows or len(np.unique(yr)) < 2:
                    return None, int(len(yr))
                return float(mi_lb_readout(Xf, yf, Xr, yr, seed=args.seed)), \
                    int(len(yr))

            mi_bar_all, n_all = mi(fit_m & ok_bar, late_m & ok_bar, y_bar)
            mi_bar_within, n_wi = mi(fit_m & ok_bar, late_m & ok_bar & ~cross,
                                     y_bar)
            mi_sess, n_se = mi(fit_m & ok_ses, late_m & ok_ses, y_ses)
            # cross-only readout on the supplement pool (bar edges, bar-fit model)
            Xc_h = np.vstack(XC[h])[:, cidx]
            futc = np.concatenate(FUTC[h])
            foldc = np.concatenate(FOLDC[h])
            # label the cross pool with pooled bar edges is wrong (edges are
            # per-symbol); instead reuse per-symbol y via recompute: cheap proxy
            # = tercile within the cross pool's own fit rows (descriptive)
            e_c = tercile_edges(futc[foldc < (args.n_folds - 1)])
            y_c = discretize(futc, e_c) if np.isfinite(e_c[0]) \
                else np.full(len(futc), -1, np.int64)
            finc = np.isfinite(Xc_h).all(axis=1) & (y_c >= 0)
            def mi_c():
                fitm = (foldc < (args.n_folds - 1)) & finc
                readm = (foldc == (args.n_folds - 1)) & finc
                Xf, yf, Xr, yr = capped_fit_read(Xc_h, y_c, fitm, readm,
                                                 args.fit_cap, args.read_cap, rng)
                if len(yr) < args.min_read_rows or len(yf) < args.min_read_rows \
                        or len(np.unique(yr)) < 2:
                    return None, int(len(yr))
                return float(mi_lb_readout(Xf, yf, Xr, yr, seed=args.seed)), \
                    int(len(yr))
            mi_cross, n_cr = mi_c()

            lv = fut[late_m & np.isfinite(fut)]
            cv = cross[late_m & np.isfinite(fut)]
            by_h[str(h)] = {
                "frac_cross_late": float(cv.mean()),
                "mi_bar_all": mi_bar_all, "n_read_all": n_all,
                "mi_bar_within": mi_bar_within, "n_read_within": n_wi,
                "mi_sess_pure": mi_sess, "n_read_sess": n_se,
                "mi_cross_only": mi_cross, "n_read_cross": n_cr,
                "late_ret_std_within": float(np.std(lv[~cv])) if (~cv).any()
                else float("nan"),
                "late_ret_std_cross": float(np.std(lv[cv])) if cv.any()
                else float("nan"),
            }
            print(f"  [{set_name}] h={h}: cross={by_h[str(h)]['frac_cross_late']:.3f} "
                  f"bar_all={mi_bar_all} bar_within={mi_bar_within} "
                  f"sess={mi_sess} cross_only={mi_cross}", flush=True)
        out_sets[set_name] = {"n_features": len(fs), "by_h": by_h}

    # time-of-day strata (h-independent feature drift): open30 / mid / close30.
    # Buckets are size-matched to the smallest (L-UG01: pool size itself moves
    # the pooled AUC — unmatched bucket AUCs are not comparable).
    strata = {}
    buckets = {"open30": tod < 9 * 60 + 30,
               "close30": tod >= 13 * 60,
               "mid": (tod >= 9 * 60 + 30) & (tod < 13 * 60)}
    n_match = min(int(m.sum()) for m in buckets.values())
    for bname, bmask in buckets.items():
        bi = np.where(bmask)[0]
        if len(bi) > n_match:
            bi = bi[np.unique(np.linspace(0, len(bi) - 1, n_match).astype(int))]
        Xb, fb = X[bi], fold_id[bi]
        auc, n_auc = domain_classifier_auc(Xb, fb, n_folds=args.n_folds,
                                           max_pool=args.max_pool, seed=args.seed)
        kl = per_feature_kl(Xb, fb, feats, n_folds=args.n_folds)
        kl_d = dict(kl)
        strata[bname] = {
            "n_rows_bucket": int(bmask.sum()), "n_rows_used": int(len(bi)),
            "domain_auc": auc,
            "mean_kl": float(np.mean([k for _, k in kl])) if kl else float("nan"),
            "rescue_kl": {f: float(kl_d.get(f, float("nan")))
                          for f in RESCUE_FEATURES},
            "top_drift_features": kl[:8],
        }
        print(f"  strata {bname:8s} n={strata[bname]['n_rows_used']} "
              f"AUC={auc:.4f} kl={strata[bname]['mean_kl']:.4f} "
              f"body1_kl={strata[bname]['rescue_kl']['MS_BodyRatio_1']:.4f}",
              flush=True)

    out = {"stage": "session", "config": vars(args), "symbols": usable,
           "n_rows_pooled": int(len(X)), "sets": out_sets,
           "tod_strata": strata}
    return out, "session stage done"


def main():
    ap = argparse.ArgumentParser(description="1min L3 re-scan + session effects")
    ap.add_argument("--stage", required=True, choices=["l3", "session"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--variant", default="full_incl",
                    choices=["full_incl", "full_excl", "balanced_incl",
                             "balanced_excl"])
    ap.add_argument("--n-per-archetype", type=int, default=3)
    ap.add_argument("--max-symbols", type=int, default=0)
    ap.add_argument("--kline-freq", default="1MIN")
    ap.add_argument("--datapath", default="Datas/")
    ap.add_argument("--train-end", default="2022-01-01")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--mi-horizons", default="1,5,60")
    ap.add_argument("--signflip-h", type=int, default=5)
    ap.add_argument("--variants",
                    default="cacheref,zscore100,zscore30,zscore270,zscore1350,"
                            "rank270,rank1350,rank5000,tanh100,zscore100_soft,"
                            "prefill_zscore100",
                    help="L3 stage: comma-list. cacheref = existing processor "
                         "zscore(w=100)+hard cache (fidelity anchor + MI "
                         "floor); prefill_* = fill NaN gaps at raw scale "
                         "BEFORE normalizing (pipeline variant)")
    ap.add_argument("--fidelity-w", type=int, default=100,
                    help="post-hoc zscore{w} arm compared entry-wise vs cacheref")
    ap.add_argument("--l3-sets", default="full_v3",
                    help="L3 stage: feature sets for the variant × set grid. "
                         "full_v3 = all; drop_body15 derived by rule; others "
                         "resolved from --sets-json. Default = T001 behavior")
    ap.add_argument("--sets-json", default=os.path.join(
        "autoresearch", "feature_diag", "tw_1min_featfilter", "t004_sets.json"))
    ap.add_argument("--session-sets", default="msr_short_no_stat,full_v3")
    ap.add_argument("--max-rows-per-sym", type=int, default=15000)
    ap.add_argument("--max-cross-per-sym", type=int, default=8000)
    ap.add_argument("--min-read-rows", type=int, default=5000)
    ap.add_argument("--max-pool", type=int, default=200_000)
    ap.add_argument("--fit-cap", type=int, default=150_000)
    ap.add_argument("--read-cap", type=int, default=300_000)
    ap.add_argument("--null-offsets", type=int, default=8)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    sub = select_variant(man, args.variant, args.n_per_archetype)
    syms = available_npy_symbols(sub["symbol"].tolist(), args.datapath,
                                 args.kline_freq, enable_volume=True)
    if args.max_symbols:
        syms = syms[: args.max_symbols]
    train_end = pd.to_datetime(args.train_end)
    print(f"=== l3_session_sweep stage={args.stage} | {len(syms)} symbols | "
          f"freq={args.kline_freq} | train<{args.train_end} ===", flush=True)

    if args.stage == "l3":
        out, verdict = run_l3(args, syms, train_end)
    else:
        out, verdict = run_session(args, syms, train_end)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n{verdict}\n-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
