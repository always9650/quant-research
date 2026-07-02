"""Stage 1 — distribution-drift diagnostics over the L1 universe-composition axis.

For a chosen universe subset (the L1 lever: full vs balanced; include vs exclude
late-entry IPOs) this measures, **entirely within Train-internal time sub-folds**
(Test is never touched here — it is reserved for the Final MI_LB Go/NoGo):

  * PRIMARY  — pooled domain-classifier AUC: a GBDT trained to tell an early
               Train-internal sub-fold from a late one. AUC → 0.5 ⇒ no P(x)
               drift ⇒ a more distribution-stable dataset.
  * per-feature 1-d binned KL(P_late ‖ P_early)  (which features drift most)
  * label marginal entropy H(y) per sub-fold + its drift  (proxy y = sign of
    future-h log return; h scanned)
  * conditional sign-flip rate: fraction of features whose Spearman IC sign
    flips early→late (the TW failure mode from project_tw_supervised_bias_variance)
  * behaviour-diversity coverage (anti-collapse check, verify-only): archetype
    entropy + occupied (CAGR,vol) grid fraction of the selected universe.

Everything is pooled across symbols. Per-symbol v3-processed features are cached
to npz (keyed by symbol + processor + normalize) so the 4 L1 variants reuse one
processing pass. Fixed for Stage 1: processor=v3, normalize=zscore (default),
daily. The L2/L3/L4 axes reuse this harness later.

Example
-------
    uv run python tools/feature_diagnostics/dist_stable/domain_diag.py \
        --manifest autoresearch/feature_diag/tw_dist_stable/universe_manifest.csv \
        --variant full_incl --variant balanced_incl \
        --variant full_excl --variant balanced_excl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")  # silence pandas PerformanceWarning / BLAS noise

sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from modules.params import Hyperparameters
from modules.load_data import DataLoader
from tools.feature_diagnostics._lib import (
    build_processor, feature_columns_of, spearman_ic,
)

CACHE_DIR = os.path.join(
    "/private/tmp/claude-501/-Users-user-Documents-RLHF-Quant",
    "5e221c8e-38cd-4fa7-b334-0b2a393e6d12", "scratchpad", "dist_stable_cache")


# ───────────────────────── per-symbol v3 cache ─────────────────────────
def build_hp(processor_version: str, normalize_method: str, enable_volume: bool,
             datapath: str = "Datas/", rank_window: int = 5000,
             clip_strategy: str = "hard", kline_freq: str = "1DAY",
             skip_prefixes: str = None) -> Hyperparameters:
    hp = Hyperparameters()
    hp.datapath = datapath
    hp.data.kline_freq = kline_freq  # L4: 1DAY | 1MIN | 5MIN | 15MIN | 60MIN
    hp.data.processor_version = processor_version
    hp.data.enable_data_process = False  # canonical store is raw; we process here
    hp.data.enable_data_volume = enable_volume
    hp.data.normalize_method = normalize_method
    hp.data.long_window_rank = rank_window
    hp.data.clip_strategy = clip_strategy
    if skip_prefixes is not None:
        # unified-normalization / ablation hook: "" = normalize ALL features
        hp.data.normalize_skip_prefixes = skip_prefixes
    return hp


def freq_prefix(kline_freq: str) -> str:
    """Cache-tag prefix for the L4 frequency axis. Daily keeps the bare tag so
    prior daily caches stay valid; intraday freqs get a distinct prefix so the
    same symbol's 1min/5min/… features never collide in the cache."""
    return "" if kline_freq.upper() == "1DAY" else f"{kline_freq.lower()}_"


def available_npy_symbols(syms, datapath, kline_freq, enable_volume):
    """Filter to symbols whose raw npy exists (non-daily). Prevents the loader
    from falling back to SQL — the intraday freqs (5/15/60MIN) have no SQL path
    and would raise. Daily passes through unchanged (SQL fallback allowed)."""
    if kline_freq.upper() == "1DAY":
        return list(syms)
    suffix = "_OHLCV" if enable_volume else "_raw"
    ft = kline_freq.lower()
    keep = []
    for s in syms:
        p = os.path.join(datapath, f"{s.upper()}_{ft}{suffix}.npy")
        if os.path.exists(p):
            keep.append(s)
    return keep


DEFAULT_SKIP_PREFIXES = "RSI_,BB_Position_,BB_Width_,Regime_"


def norm_tag(norm: str, rank_window: int, clip: str,
             skip_prefixes: str = None) -> str:
    """Cache-key suffix encoding the normalization variant (L3 axis). Keeps the
    default (zscore/hard/default-skip) tag == bare method so prior caches stay
    valid; non-default normalize_skip_prefixes gets a distinct suffix."""
    tag = norm
    if norm == "percentile_rank" and rank_window != 5000:
        tag += f"rw{rank_window}"
    if clip != "hard":
        tag += f"_{clip}"
    if skip_prefixes is not None and skip_prefixes != DEFAULT_SKIP_PREFIXES:
        if skip_prefixes == "":
            tag += "_uni"  # unified normalization: no exemptions
        else:
            import hashlib
            tag += "_nsp" + hashlib.md5(
                skip_prefixes.encode()).hexdigest()[:6]
    return tag


def filter_features(feats, window_cap: int = 0, drop_substrs=()):
    """L2 feature selection: keep features whose largest embedded window ≤
    window_cap (0 = no cap), dropping any whose name contains a drop substr.
    A feature with no embedded integer is always kept (e.g. weekday)."""
    import re
    out = []
    for f in feats:
        if any(s and s in f for s in drop_substrs):
            continue
        if window_cap:
            nums = [int(x) for x in re.findall(r"\d+", f)]
            if nums and max(nums) > window_cap:
                continue
        out.append(f)
    return out


def process_symbol(loader: DataLoader, processor, symbol: str,
                   train_end: pd.Timestamp):
    """Load raw npy (force_raw), v3-process the WHOLE series (continuous causal
    rolling normalization → leak-free), keep only Train-internal rows
    (Date < train_end). Returns (feat_df, close, dates) or None."""
    raw = None
    for df, sym in loader.load_stocks([symbol], force_raw=True):
        if sym == symbol and df is not None and not df.empty:
            raw = df
            break
    if raw is None:
        return None
    proc = processor.process(raw.copy())
    if "Date" not in proc.columns:
        return None
    proc["Date"] = pd.to_datetime(proc["Date"])
    proc = proc[proc["Date"] < train_end].reset_index(drop=True)
    if len(proc) < 300:
        return None
    return proc


def cache_path(symbol: str, pv: str, tag: str) -> str:
    safe = symbol.upper().replace(".", "_")
    return os.path.join(CACHE_DIR, f"{safe}_{pv}_{tag}.npz")


def ensure_cache(symbols, pv, norm, enable_volume, train_end, datapath,
                 tag, rank_window=5000, clip="hard", feats_ref=None,
                 kline_freq="1DAY", skip_prefixes=None):
    """Process+cache any missing symbols. Returns the canonical feature list."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    hp = build_hp(pv, norm, enable_volume, datapath, rank_window, clip,
                  kline_freq, skip_prefixes)
    loader = DataLoader(hp)
    processor = build_processor(hp)
    feats = feats_ref
    done, made, skipped = 0, 0, 0
    for sym in symbols:
        cp = cache_path(sym, pv, tag)
        if os.path.exists(cp):
            done += 1
            if feats is None:
                with np.load(cp, allow_pickle=True) as z:
                    feats = list(z["feat_cols"])
            continue
        proc = process_symbol(loader, processor, sym, train_end)
        if proc is None:
            skipped += 1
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
        if (made + done) % 100 == 0:
            print(f"  cache: {done} hit, {made} new, {skipped} skip", flush=True)
    print(f"  cache done: {done} hit, {made} new, {skipped} skip", flush=True)
    return feats


# ───────────────────────── pooled panel + sub-folds ─────────────────────────
def load_pooled(symbols, pv, tag, feats, n_folds, max_rows_per_sym):
    """Pool Train-internal rows across symbols, tag each row with its time
    sub-fold id (0..n_folds-1) computed PER SYMBOL (so every symbol contributes
    to every fold; drift = temporal not cross-sectional)."""
    F, Y_fold, CLOSE, SYM = [], [], [], []
    for sym in symbols:
        cp = cache_path(sym, pv, tag)
        if not os.path.exists(cp):
            continue
        with np.load(cp, allow_pickle=True) as z:
            cols = list(z["feat_cols"])
            idx = [cols.index(c) for c in feats if c in cols]
            if len(idx) != len(feats):
                continue
            feat = z["feat"][:, idx]
            close = z["close"]
        n = len(feat)
        # per-symbol contiguous time sub-folds
        fold = (np.arange(n) * n_folds // max(n, 1)).clip(0, n_folds - 1)
        if max_rows_per_sym and n > max_rows_per_sym:
            sel = np.linspace(0, n - 1, max_rows_per_sym).astype(int)
            feat, close, fold = feat[sel], close[sel], fold[sel]
        F.append(feat); Y_fold.append(fold); CLOSE.append(close)
        SYM.append(np.full(len(feat), len(SYM)))
    if not F:
        return None
    return (np.vstack(F), np.concatenate(Y_fold),
            np.concatenate(CLOSE), np.concatenate(SYM))


def domain_classifier_auc(X, fold_id, early=0, late=None, n_folds=3,
                          max_pool=200_000, seed=0):
    """GBDT AUC discriminating early vs late sub-fold. AUC→0.5 = no drift."""
    late = n_folds - 1 if late is None else late
    mask = (fold_id == early) | (fold_id == late)
    Xs = X[mask]
    ys = (fold_id[mask] == late).astype(int)
    finite = np.isfinite(Xs).all(axis=1)
    Xs, ys = Xs[finite], ys[finite]
    if len(np.unique(ys)) < 2 or len(ys) < 200:
        return float("nan"), int(len(ys))
    if len(ys) > max_pool:
        rng = np.random.RandomState(seed)
        sub = rng.choice(len(ys), max_pool, replace=False)
        Xs, ys = Xs[sub], ys[sub]
    Xtr, Xte, ytr, yte = train_test_split(
        Xs, ys, test_size=0.3, random_state=seed, stratify=ys)
    clf = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, max_depth=4,
        l2_regularization=1.0, min_samples_leaf=200, random_state=seed)
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(yte, p)), int(len(ys))


def per_feature_kl(X, fold_id, feats, early=0, late=None, n_folds=3, bins=20):
    """1-d binned KL(P_late ‖ P_early) per feature. Bin edges from the early
    fold's quantiles; Laplace smoothing. Returns sorted (feature, kl)."""
    late = n_folds - 1 if late is None else late
    out = []
    Xe, Xl = X[fold_id == early], X[fold_id == late]
    for j, name in enumerate(feats):
        e, l = Xe[:, j], Xl[:, j]
        e, l = e[np.isfinite(e)], l[np.isfinite(l)]
        if len(e) < 50 or len(l) < 50:
            continue
        qs = np.quantile(e, np.linspace(0, 1, bins + 1))
        qs = np.unique(qs)
        if len(qs) < 3:
            continue
        pe, _ = np.histogram(e, bins=qs)
        pl, _ = np.histogram(l, bins=qs)
        pe = (pe + 1) / (pe.sum() + len(pe))
        pl = (pl + 1) / (pl.sum() + len(pl))
        kl = float(np.sum(pl * np.log(pl / pe)))
        out.append((name, kl))
    return sorted(out, key=lambda t: -t[1])


def label_entropy_and_signflip(symbols, pv, tag, feats, h, train_end,
                               n_folds=3, eps=0.0):
    """Per sub-fold: proxy-label entropy H(y) (y = sign of future-h log return,
    3-class with deadband eps) and per-feature Spearman IC; sign-flip = fraction
    of features whose IC sign flips early→late."""
    # accumulate per-fold pooled feature & label for IC + entropy
    pooled_feat = {0: [], n_folds - 1: []}
    pooled_y = {0: [], n_folds - 1: []}
    counts = {f: np.zeros(3) for f in range(n_folds)}
    for sym in symbols:
        cp = cache_path(sym, pv, tag)
        if not os.path.exists(cp):
            continue
        with np.load(cp, allow_pickle=True) as z:
            cols = list(z["feat_cols"])
            idx = [cols.index(c) for c in feats if c in cols]
            if len(idx) != len(feats):
                continue
            feat = z["feat"][:, idx]
            close = z["close"]
        n = len(close)
        fold = (np.arange(n) * n_folds // max(n, 1)).clip(0, n_folds - 1)
        fut = np.log(np.roll(close, -h) / close)
        fut[-h:] = np.nan
        y = np.where(fut > eps, 2, np.where(fut < -eps, 0, 1))
        for f in range(n_folds):
            m = (fold == f) & np.isfinite(fut)
            for c in range(3):
                counts[f][c] += int(((y == c) & m).sum())
        for f in (0, n_folds - 1):
            m = (fold == f) & np.isfinite(fut)
            pooled_feat[f].append(feat[m])
            pooled_y[f].append(fut[m])  # continuous for Spearman

    def H(cnt):
        p = cnt / max(cnt.sum(), 1)
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())
    Hs = {f"fold{f}": H(counts[f]) for f in range(n_folds)}

    # sign-flip via Spearman IC committed on early fold
    flips, total = 0, 0
    if pooled_feat[0] and pooled_feat[n_folds - 1]:
        Fe = np.vstack(pooled_feat[0]); ye = np.concatenate(pooled_y[0])
        Fl = np.vstack(pooled_feat[n_folds - 1]); yl = np.concatenate(pooled_y[n_folds - 1])
        for j in range(len(feats)):
            ic_e = spearman_ic(pd.Series(Fe[:, j]), pd.Series(ye))
            ic_l = spearman_ic(pd.Series(Fl[:, j]), pd.Series(yl))
            if abs(ic_e) < 0.01:
                continue
            total += 1
            if np.sign(ic_e) != np.sign(ic_l) and abs(ic_l) >= 0.01:
                flips += 1
    return {
        "h": h,
        "H_y": Hs,
        "H_y_drift": float(abs(Hs[f"fold{n_folds-1}"] - Hs["fold0"])),
        "signflip_rate": float(flips / total) if total else float("nan"),
        "n_features_tested": total,
    }


def behavior_diversity(man_sub: pd.DataFrame, grid=5):
    """Anti-collapse (verify-only): archetype entropy + occupied (CAGR,vol)
    quantile-grid cell fraction."""
    arc = man_sub["archetype"].value_counts(normalize=True)
    arc = arc[arc > 0]
    h_arc = float(-(arc * np.log(arc)).sum())
    c = man_sub["cagr"].rank(pct=True)
    v = man_sub["vol_annual"].rank(pct=True)
    ci = (c * grid).clip(0, grid - 1).astype(int)
    vi = (v * grid).clip(0, grid - 1).astype(int)
    occupied = len(set(zip(ci, vi)))
    return {
        "n_symbols": int(len(man_sub)),
        "archetype_entropy": h_arc,
        "archetype_entropy_max": float(np.log(max(len(arc), 1))),
        "cagr_vol_grid_occupied": occupied,
        "cagr_vol_grid_total": grid * grid,
        "archetype_counts": man_sub["archetype"].value_counts().to_dict(),
    }


# ───────────────────────── variant selection (L1 axis) ─────────────────────────
def balanced_sample(man: pd.DataFrame, n_per_archetype: int, seed=0):
    """Deterministic equal-per-archetype balanced subsample (CAGR-stratified
    within each archetype) — the 'balanced ~300' operating point from saga."""
    rng = np.random.RandomState(seed)
    picks = []
    for arc, grp in man.groupby("archetype"):
        if arc == "unknown":
            continue
        g = grp.sort_values("cagr").reset_index(drop=True)
        k = min(n_per_archetype, len(g))
        idx = np.linspace(0, len(g) - 1, k).astype(int)
        picks.append(g.iloc[idx])
    return pd.concat(picks).drop_duplicates("symbol").reset_index(drop=True)


def select_variant(man: pd.DataFrame, variant: str, n_per_archetype: int):
    incl_late = variant.endswith("_incl")
    sub = man if incl_late else man[~man["late_entry"]]
    if variant.startswith("balanced"):
        sub = balanced_sample(sub, n_per_archetype)
    return sub.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description="Stage 1: L1 distribution-drift diagnostics")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--variant", action="append", required=True,
                    choices=["full_incl", "full_excl", "balanced_incl", "balanced_excl"])
    ap.add_argument("--processor-version", default="v3")
    ap.add_argument("--normalize", default="zscore",
                    help="zscore | percentile_rank | none (raw) | minmax | tanh")
    ap.add_argument("--rank-window", type=int, default=5000,
                    help="L3: percentile_rank window. 5000 acts as expanding on "
                         "daily; use e.g. 250 for a truly-rolling fixed reference")
    ap.add_argument("--clip-strategy", default="hard",
                    help="hard | soft | winsorize | none (pair none with "
                         "--normalize none for a raw baseline)")
    ap.add_argument("--normalize-skip-prefixes", default=None,
                    help="comma-list of feature-name prefixes EXEMPT from "
                         "normalization (v3 flag). Default None = processor "
                         "default (RSI_,BB_Position_,BB_Width_,Regime_). "
                         "'' = unified normalization (normalize everything); "
                         "e.g. 'RSI_,BB_Position_,Regime_' normalizes only "
                         "BB_Width_ (the #1 ablation)")
    ap.add_argument("--feature-window-cap", type=int, default=0,
                    help="L2: keep only features whose max embedded window ≤ cap "
                         "(0 = no cap)")
    ap.add_argument("--drop-feature-substr", default="",
                    help="L2: comma-list of substrings; drop features containing any")
    ap.add_argument("--no-volume", action="store_true")
    ap.add_argument("--kline-freq", default="1DAY",
                    help="L4 frequency axis: 1DAY | 1MIN | 5MIN | 15MIN | 60MIN "
                         "(intraday reads pre-built {SYMBOL}_{freq}_OHLCV.npy)")
    ap.add_argument("--datapath", default="Datas/")
    ap.add_argument("--train-end", default="2022-01-01")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--horizons", default="1,5,20")
    ap.add_argument("--n-per-archetype", type=int, default=100)
    ap.add_argument("--max-rows-per-sym", type=int, default=2000)
    ap.add_argument("--max-pool", type=int, default=200_000)
    ap.add_argument("--out", default=os.path.join(
        "autoresearch", "feature_diag", "tw_dist_stable", "stage1_L1_drift.json"))
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    pv, norm = args.processor_version, args.normalize
    enable_volume = not args.no_volume
    train_end = pd.to_datetime(args.train_end)
    horizons = [int(x) for x in args.horizons.split(",") if x]
    tag = freq_prefix(args.kline_freq) + norm_tag(norm, args.rank_window,
                                                  args.clip_strategy,
                                                  args.normalize_skip_prefixes)
    drop_substrs = [s for s in args.drop_feature_substr.split(",") if s]

    results = {}
    feats = None
    for variant in args.variant:
        sub = select_variant(man, variant, args.n_per_archetype)
        syms = sub["symbol"].tolist()
        syms = available_npy_symbols(syms, args.datapath, args.kline_freq,
                                     enable_volume)
        print(f"\n=== variant {variant}: {len(syms)} symbols "
              f"(freq={args.kline_freq}, norm={tag}) ===", flush=True)
        feats = ensure_cache(syms, pv, norm, enable_volume, train_end,
                             args.datapath, tag, args.rank_window,
                             args.clip_strategy, feats, args.kline_freq,
                             args.normalize_skip_prefixes)
        if not feats:
            print("  no features — skipped", flush=True)
            continue
        feats_used = filter_features(feats, args.feature_window_cap, drop_substrs)
        print(f"  features: {len(feats)} total → {len(feats_used)} after L2 filter",
              flush=True)
        pooled = load_pooled(syms, pv, tag, feats_used, args.n_folds,
                             args.max_rows_per_sym)
        if pooled is None:
            print("  empty pool — skipped", flush=True)
            continue
        X, fold_id, close, sym_id = pooled
        auc, n_used = domain_classifier_auc(
            X, fold_id, n_folds=args.n_folds, max_pool=args.max_pool)
        kl = per_feature_kl(X, fold_id, feats_used, n_folds=args.n_folds)
        mean_kl = float(np.mean([k for _, k in kl])) if kl else float("nan")
        lab = [label_entropy_and_signflip(syms, pv, tag, feats_used, h, train_end,
                                          args.n_folds) for h in horizons]
        beh = behavior_diversity(sub)
        results[variant] = {
            "n_symbols": len(syms),
            "n_rows_pooled": int(len(X)),
            "kline_freq": args.kline_freq,
            "norm_tag": tag,
            "n_features": len(feats_used),
            "domain_auc": auc,
            "domain_auc_n": n_used,
            "mean_feature_kl": mean_kl,
            "top_drift_features": kl[:10],
            "label_diag": lab,
            "behavior_diversity": beh,
        }
        print(f"  domain_auc={auc:.4f}  mean_kl={mean_kl:.4f}  "
              f"n_rows={len(X)}", flush=True)
        for L in lab:
            print(f"  h={L['h']}: H_y_drift={L['H_y_drift']:.4f} "
                  f"signflip={L['signflip_rate']}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
