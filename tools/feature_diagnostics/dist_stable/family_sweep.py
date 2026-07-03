"""1-min feature-family drift sweep — Train-internal candidate feature-set scan.

tw_1min_featfilter campaign. Answers, entirely within Train-internal time
sub-folds (Test / post-2022 is never touched here):

  which v3 feature FAMILIES drive P(x) drift at kline_freq=1MIN, and does a
  family-filtered subset reduce drift while keeping late-fold information?

For each named candidate feature set this emits:
  * feature drift  — pooled domain-classifier AUC (primary), mean 1-d binned
    KL(P_late‖P_early), mean |Δmean| (aux)
  * concept drift  — per-feature Spearman-IC sign-flip rate early→late
  * information    — Barber–Agakov MI_LB fit on early folds, read on the late
    fold (per-symbol tercile labels, edges fit on early folds only), the
    Train-internal analog of the Final Test MI_LB (mi_frontier.py rule)
Label drift (H(y) per fold + class fractions; candidate-independent) is
computed once. On the FULL set only, a label-roll null band + positive
control calibrate the MI probe's power at this n.

Differences vs domain_diag.py's pooling that matter at 1MIN:
  * labels are computed per symbol on the FULL contiguous close series BEFORE
    row subsampling (domain_diag subsamples first, which corrupts forward-h
    log returns at 1min where n≈200k ≫ max_rows_per_sym)
  * cache lives in a repo-local .diag_cache/ (gitignored) rather than the
    session scratchpad, because 1min v3 processing is ~267s/symbol
  * hour/minute time features are ON (1min configs enable them; they are
    explicit drift candidates per the campaign brief)

Decision rule (calibrated, PAPER §5.7): among candidates whose mean late-fold
MI_LB ≥ the full set's (information floor), pick the lowest domain-AUC;
ties → fewer features.

Example
-------
    uv run python tools/feature_diagnostics/dist_stable/family_sweep.py \
        --manifest autoresearch/feature_diag/tw_dist_stable/l4_manifest.csv \
        --variant balanced_incl --n-per-archetype 3 \
        --out autoresearch/feature_diag/tw_1min_featfilter/ff_001_sweep.json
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

from modules.params import Hyperparameters
from modules.load_data import DataLoader
from tools.feature_diagnostics._lib import build_processor, feature_columns_of
from tools.feature_diagnostics.dist_stable.domain_diag import (
    available_npy_symbols, domain_classifier_auc, filter_features,
    per_feature_kl, select_variant,
)
from tools.feature_diagnostics.tw_supervised_lstm_probe import (
    discretize, mi_lb_readout, null_band, tercile_edges,
)

DEFAULT_CACHE = os.path.join(".diag_cache", "tw1min_featfilter")


# ───────────────────────── feature-family map ─────────────────────────
def family_of(name: str) -> str:
    """Classify a v3 feature column into its family. Order matters (HLC3 and
    Regime before generic tech/stat prefixes). 'hidden_long' lookbacks that a
    window-cap cannot see (Momentum's 252-bar rank, Bull/Bear's MA200,
    Regime VolPct's 5000-bar rank) are flagged via HIDDEN_LONG below."""
    if name in ("weekday", "hour", "minute"):
        return "time"
    if name.startswith("Regime_"):
        return "regime"
    if name.startswith("MS_Return_"):
        return "ms_return"
    if name.startswith(("MS_Range_", "MS_BodyRatio_")):
        return "ms_range"
    if "HLC3" in name:
        return "hlc3_stat" if any(
            s in name for s in ("Skew", "Kurt", "Autocorr")) else "hlc3_tech"
    if name.startswith(("Skew_State", "Kurt_State", "Autocorr_", "Hurst_")):
        return "stat"
    if name.endswith("_x_Hurst"):
        return "interaction"
    if name.startswith(("Volume_Burst_Z_", "OFI_Proxy_", "Kyle_Lambda_",
                        "VolMomentum_")):
        return "micro"
    if name in ("Volatility", "Volume_Change") or name.startswith(
            ("VWAP_Distance_", "Volume_Position_")):
        return "volume"
    if name.startswith(("RSI_", "BB_Width_", "BB_Position_", "Momentum")) \
            or name == "Volatility_Ratio":
        return "tech"
    if name.startswith("Return_") or "_Position_vH" in name \
            or name.startswith(("Low_Position_", "MA_Distance_")) \
            or name in ("HL_Gap", "OC_Gap", "Upper_Shadow", "Lower_Shadow",
                        "Body", "Gap_Volatility"):
        return "price"
    return "other"


# features whose true lookback is much longer than any integer in their name
HIDDEN_LONG = {
    "Momentum": "252-bar rolling rank",
    "Momentum_Bull_Regime": "MA200 + 252-bar rank",
    "Momentum_Bear_Regime": "MA200 + 252-bar rank",
    "Volatility_Ratio": "252-bar rolling rank",
}

ABS_VOL = ("Volatility_Ratio", "Gap_Volatility")  # + BB_Width_ prefix


def build_candidates(feats: list[str]) -> dict[str, list[str]]:
    """Named candidate feature sets (campaign design C). All rules are
    name-based so they are reproducible from the feature list alone."""
    fam = {f: family_of(f) for f in feats}

    def drop_fams(*fams):
        return [f for f in feats if fam[f] not in fams]

    cands: dict[str, list[str]] = {}
    cands["full_v3"] = list(feats)
    cands["no_time"] = drop_fams("time")
    cands["no_regime"] = drop_fams("regime")
    cands["no_abs_vol"] = [f for f in feats if f not in ABS_VOL
                           and not f.startswith("BB_Width_")]
    cands["no_ms1440"] = [f for f in feats if not f.endswith("_1440")]
    cands["no_ms_range"] = drop_fams("ms_range")
    # T002 — ms_range 2×2 interior split (T001: the family is BOTH the only
    # strong drift lever AND an h5 information carrier; find which half is which)
    cands["no_msr_level"] = [f for f in feats if not f.startswith("MS_Range_")]
    cands["no_msr_body"] = [f for f in feats
                            if not f.startswith("MS_BodyRatio_")]
    _short = tuple(f"_{p}" for p in (1, 5))
    _long = tuple(f"_{p}" for p in (240, 1440))
    cands["no_msr_short"] = [f for f in feats if not (
        fam[f] == "ms_range" and f.endswith(_short))]
    cands["no_msr_long"] = [f for f in feats if not (
        fam[f] == "ms_range" and f.endswith(_long))]
    # T003 — minimal-drop sets (T002: MS_BodyRatio_1 alone carries KL 0.372;
    # test whether the AUC collapse is a single-point property) + the best-MI
    # combo (no_msr_short ∪ no_stat)
    cands["drop_body1"] = [f for f in feats if f != "MS_BodyRatio_1"]
    cands["drop_body15"] = [f for f in feats
                            if f not in ("MS_BodyRatio_1", "MS_BodyRatio_5")]
    cands["msr_short_no_stat"] = [f for f in cands["no_msr_short"]
                                  if fam[f] != "stat"]
    cands["no_ms_return"] = drop_fams("ms_return")
    cands["no_hlc3"] = drop_fams("hlc3_stat", "hlc3_tech")
    cands["no_stat"] = drop_fams("stat")
    cands["no_micro"] = drop_fams("micro", "volume")
    for cap in (240, 100, 60, 30, 20, 10):
        cands[f"cap{cap}"] = filter_features(feats, cap)
    # daily stable-49 rule mapped to 1min (hour/minute are new at 1min and
    # calendar-artifact candidates like weekday → dropped for a faithful map)
    cands["stable49_map"] = [
        f for f in filter_features(feats, 20,
                                   ["weekday", "hour", "minute",
                                    "Volatility_Ratio", "Gap_Volatility"])]
    return cands


# ───────────────────────── cache (1min, hour/minute ON) ─────────────────────────
def build_hp_1min(datapath: str, kline_freq: str) -> Hyperparameters:
    hp = Hyperparameters()
    hp.datapath = datapath
    hp.data.kline_freq = kline_freq
    hp.data.processor_version = "v3"
    hp.data.enable_data_process = False   # canonical store is raw npy
    hp.data.enable_data_volume = True     # 1min npy is OHLCV
    hp.data.normalize_method = "zscore"   # L3 fixed (PAPER: zscore wins joint AUC)
    hp.data.clip_strategy = "hard"
    hp.data.enable_hour_minute_features = True
    return hp


def cache_path(cache_dir: str, symbol: str) -> str:
    return os.path.join(cache_dir, symbol.upper().replace(".", "_") + "_v3_hm.npz")


def ensure_cache(symbols, hp, cache_dir, train_end, feats_ref=None):
    os.makedirs(cache_dir, exist_ok=True)
    loader = DataLoader(hp)
    processor = build_processor(hp)
    feats = feats_ref
    hit = made = skipped = 0
    for sym in symbols:
        cp = cache_path(cache_dir, sym)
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
            print(f"  cache: {sym} no raw data — skip", flush=True)
            continue
        proc = processor.process(raw.copy())
        if "Date" not in proc.columns:
            skipped += 1
            continue
        proc["Date"] = pd.to_datetime(proc["Date"])
        proc = proc[proc["Date"] < train_end].reset_index(drop=True)
        if len(proc) < 5000:  # need enough 1min bars for 3 sub-folds
            skipped += 1
            print(f"  cache: {sym} only {len(proc)} train bars — skip", flush=True)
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
        print(f"  cache: {sym} → {len(proc)} rows × {len(common)} feats "
              f"({time.time()-t0:.0f}s)  [{hit} hit/{made} new/{skipped} skip]",
              flush=True)
    print(f"  cache done: {hit} hit, {made} new, {skipped} skip", flush=True)
    return feats


# ───────────────────── pooling: labels BEFORE subsample ─────────────────────
def load_pooled_labeled(symbols, cache_dir, feats, n_folds, horizons,
                        max_rows_per_sym, seed=0):
    """Pool Train rows across symbols. Per symbol: sub-fold ids, forward-h log
    returns and tercile labels (edges fit on early folds only) are computed on
    the FULL contiguous series, THEN rows are subsampled (linspace = even time
    coverage). Returns X, fold_id, sym_id, {h: fut}, {h: y3}."""
    F, FOLD, SYM = [], [], []
    FUT = {h: [] for h in horizons}
    Y3 = {h: [] for h in horizons}
    for si, sym in enumerate(symbols):
        cp = cache_path(cache_dir, sym)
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
        futs, ys = {}, {}
        early = fold < (n_folds - 1)
        for h in horizons:
            fut = np.log(np.roll(close, -h) / close)
            fut[-h:] = np.nan
            edges = tercile_edges(fut[early & np.isfinite(fut)])
            futs[h] = fut
            ys[h] = discretize(fut, edges) if np.isfinite(edges[0]) \
                else np.full(n, -1, dtype=np.int64)
        if max_rows_per_sym and n > max_rows_per_sym:
            sel = np.unique(np.linspace(0, n - 1, max_rows_per_sym).astype(int))
        else:
            sel = np.arange(n)
        F.append(feat[sel]); FOLD.append(fold[sel])
        SYM.append(np.full(len(sel), si))
        for h in horizons:
            FUT[h].append(futs[h][sel]); Y3[h].append(ys[h][sel])
    if not F:
        return None
    return (np.vstack(F), np.concatenate(FOLD), np.concatenate(SYM),
            {h: np.concatenate(v) for h, v in FUT.items()},
            {h: np.concatenate(v) for h, v in Y3.items()})


# ───────────────────── per-fold diagnostics helpers ─────────────────────
def label_drift(fut_by_h, fold_id, n_folds):
    """Candidate-independent label drift: sign-class H(y) + class fractions
    per sub-fold, and tercile-balance shift of the late fold under early-fit
    edges (already encoded in y3: late-fold class fractions ≠ 1/3 ⇒ P(y)
    moved relative to the early folds)."""
    out = {}
    for h, fut in fut_by_h.items():
        per_fold = {}
        for f in range(n_folds):
            m = (fold_id == f) & np.isfinite(fut)
            v = fut[m]
            cnt = np.array([(v < 0).sum(), (v == 0).sum(), (v > 0).sum()],
                           dtype=float)
            p = cnt / max(cnt.sum(), 1)
            pz = p[p > 0]
            per_fold[f"fold{f}"] = {
                "frac_down": float(p[0]), "frac_zero": float(p[1]),
                "frac_up": float(p[2]),
                "H_y": float(-(pz * np.log(pz)).sum()),
                "mean_ret": float(np.mean(v)) if len(v) else float("nan"),
                "std_ret": float(np.std(v)) if len(v) else float("nan"),
            }
        out[str(h)] = {
            "per_fold": per_fold,
            "H_y_drift": float(abs(per_fold[f"fold{n_folds-1}"]["H_y"]
                                   - per_fold["fold0"]["H_y"])),
        }
    return out


def spearman_ic_matrix(X, fut, mask):
    """Vectorized per-feature Spearman IC vs continuous forward return:
    rank-transform columns + target, then Pearson on ranks."""
    Xm, ym = X[mask], fut[mask]
    ok = np.isfinite(ym)
    Xm, ym = Xm[ok], ym[ok]
    if len(ym) < 200:
        return np.full(X.shape[1], np.nan)
    rX = pd.DataFrame(Xm).rank().to_numpy(dtype=np.float64)
    ry = pd.Series(ym).rank().to_numpy(dtype=np.float64)
    rX -= rX.mean(axis=0); ry -= ry.mean()
    denom = np.sqrt((rX ** 2).sum(axis=0)) * np.sqrt((ry ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rX.T @ ry) / np.where(denom == 0, np.nan, denom)


def delta_mean(X, fold_id, n_folds):
    """|mean_late − mean_early| per feature (aux drift effect size)."""
    Xe, Xl = X[fold_id == 0], X[fold_id == n_folds - 1]
    with np.errstate(invalid="ignore"):
        return np.abs(np.nanmean(Xl, axis=0) - np.nanmean(Xe, axis=0))


def main():
    ap = argparse.ArgumentParser(description="1min feature-family drift sweep")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--variant", default="balanced_incl",
                    choices=["full_incl", "full_excl", "balanced_incl",
                             "balanced_excl"])
    ap.add_argument("--n-per-archetype", type=int, default=3)
    ap.add_argument("--max-symbols", type=int, default=0,
                    help="truncate the selection (smoke tests)")
    ap.add_argument("--kline-freq", default="1MIN")
    ap.add_argument("--datapath", default="Datas/")
    ap.add_argument("--train-end", default="2022-01-01")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--drift-horizons", default="1,5,20,60,240",
                    help="label-drift + IC/sign-flip horizons (bars)")
    ap.add_argument("--mi-horizons", default="1,5,60",
                    help="late-fold MI_LB horizons (bars; each h costs one "
                         "HGB fit per candidate)")
    ap.add_argument("--signflip-h", type=int, default=5,
                    help="horizon used for the headline sign-flip rate")
    ap.add_argument("--decompose",
                    default="full_v3,no_ms_range,no_msr_short,drop_body15,"
                            "msr_short_no_stat",
                    help="comma-list of candidate names to additionally probe "
                         "with the direction/activity MI decomposition "
                         "(activity: y=(ret!=0) on all rows; direction: "
                         "y=(ret>0) on nonzero rows; both 2-class, fit early "
                         "folds, read late fold). '' = off. Answers how much "
                         "of the tercile MI is vol-clustering activity vs "
                         "tradable direction (zero-inflation caveat, ff_001 §4.3)")
    ap.add_argument("--max-rows-per-sym", type=int, default=15000)
    ap.add_argument("--max-pool", type=int, default=200_000)
    ap.add_argument("--fit-cap", type=int, default=150_000)
    ap.add_argument("--read-cap", type=int, default=300_000)
    ap.add_argument("--null-offsets", type=int, default=8,
                    help="label-roll null refits on the FULL set (probe-power "
                         "calibration; decisive null stays in final_mi_probe)")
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
    drift_h = [int(x) for x in args.drift_horizons.split(",") if x]
    mi_h = [int(x) for x in args.mi_horizons.split(",") if x]
    all_h = sorted(set(drift_h) | set(mi_h))
    rng = np.random.default_rng(args.seed)

    print(f"=== family_sweep | {args.variant} n/arch={args.n_per_archetype} "
          f"→ {len(syms)} symbols | freq={args.kline_freq} | "
          f"train<{args.train_end} | folds={args.n_folds} ===", flush=True)

    hp = build_hp_1min(args.datapath, args.kline_freq)
    feats = ensure_cache(syms, hp, args.cache_dir, train_end)
    if not feats:
        raise SystemExit("no features cached")
    pooled = load_pooled_labeled(syms, args.cache_dir, feats, args.n_folds,
                                 all_h, args.max_rows_per_sym, args.seed)
    if pooled is None:
        raise SystemExit("empty pool")
    X, fold_id, sym_id, fut_by_h, y3_by_h = pooled
    print(f"pooled: {len(X)} rows × {len(feats)} features "
          f"({len(np.unique(sym_id))} symbols)", flush=True)

    fam = {f: family_of(f) for f in feats}
    fam_counts = pd.Series(list(fam.values())).value_counts().to_dict()
    print(f"families: {fam_counts}", flush=True)

    # ── once-per-panel diagnostics ──
    lab_drift = label_drift({h: fut_by_h[h] for h in drift_h}, fold_id,
                            args.n_folds)
    dmean = delta_mean(X, fold_id, args.n_folds)
    early_m, late_m = fold_id == 0, fold_id == (args.n_folds - 1)
    ic = {}
    for h in drift_h:
        ic[h] = {"early": spearman_ic_matrix(X, fut_by_h[h], early_m),
                 "late": spearman_ic_matrix(X, fut_by_h[h], late_m)}

    def signflip(cols_idx, h):
        e, l = ic[h]["early"][cols_idx], ic[h]["late"][cols_idx]
        m = np.isfinite(e) & np.isfinite(l) & (np.abs(e) >= 0.01)
        tested = int(m.sum())
        flips = int((np.sign(e[m]) != np.sign(l[m]))[np.abs(l[m]) >= 0.01].sum())
        return flips / tested if tested else float("nan"), tested

    fit_mask_all = fold_id < (args.n_folds - 1)

    def _capped_fit_read(Xc, y, valid):
        fm = fit_mask_all & valid
        rm = late_m & valid
        Xf, yf = Xc[fm], y[fm]
        Xr, yr = Xc[rm], y[rm]
        if len(yf) > args.fit_cap:
            s = rng.choice(len(yf), args.fit_cap, replace=False); s.sort()
            Xf, yf = Xf[s], yf[s]
        if len(yr) > args.read_cap:
            s = rng.choice(len(yr), args.read_cap, replace=False); s.sort()
            Xr, yr = Xr[s], yr[s]
        return Xf, yf, Xr, yr

    def late_mi(Xc, finite, h, seed):
        y = y3_by_h[h]
        Xf, yf, Xr, yr = _capped_fit_read(Xc, y, finite & (y >= 0))
        return float(mi_lb_readout(Xf, yf, Xr, yr, seed=seed)), Xf, yf, Xr, yr

    def decompose_mi(Xc, finite, h, seed):
        """Split the tercile MI's semantics: activity = does it move at all
        (2-class, all rows); direction = which way, given it moves (2-class,
        nonzero-return rows only)."""
        fut = fut_by_h[h]
        ok = finite & np.isfinite(fut)
        y_act = (fut != 0).astype(np.int64)
        Xf, yf, Xr, yr = _capped_fit_read(Xc, y_act, ok)
        mi_act = float(mi_lb_readout(Xf, yf, Xr, yr, seed=seed))
        y_dir = (fut > 0).astype(np.int64)
        Xf, yf, Xr, yr = _capped_fit_read(Xc, y_dir, ok & (fut != 0))
        mi_dir = float(mi_lb_readout(Xf, yf, Xr, yr, seed=seed))
        move_late = float((fut[late_m & ok] != 0).mean())
        return {"mi_activity": mi_act, "mi_direction_given_move": mi_dir,
                "move_frac_late": move_late}

    # ── candidate sweep ──
    candidates = build_candidates(feats)
    decompose_set = {s for s in args.decompose.split(",") if s}
    results, full_row = [], None
    for name, fs in candidates.items():
        t0 = time.time()
        fs = [f for f in fs if f in feats]
        cols = [feats.index(f) for f in fs]
        Xc = X[:, cols]
        finite = np.isfinite(Xc).all(axis=1)
        auc, n_auc = domain_classifier_auc(
            Xc, fold_id, n_folds=args.n_folds, max_pool=args.max_pool,
            seed=args.seed)
        kl = per_feature_kl(Xc, fold_id, fs, n_folds=args.n_folds)
        mean_kl = float(np.mean([k for _, k in kl])) if kl else float("nan")
        mis = {}
        null_pc = {}
        for h in mi_h:
            mi, Xf, yf, Xr, yr = late_mi(Xc, finite, h, args.seed)
            mis[str(h)] = mi
            if name == "full_v3" and args.null_offsets > 0:
                band = null_band(Xf, yf, Xr, yr, args.null_offsets,
                                 min(len(yf), 60_000), rng)
                j = int(rng.integers(Xf.shape[1]))
                edges = tercile_edges(Xf[:, j])
                pf, pr = discretize(Xf[:, j], edges), discretize(Xr[:, j], edges)
                mp, mq = pf >= 0, pr >= 0
                pc = float(mi_lb_readout(Xf[mp], pf[mp], Xr[mq], pr[mq],
                                         seed=args.seed))
                null_pc[str(h)] = {
                    "null_mean": float(np.mean(band)) if band else float("nan"),
                    "null_p95": float(np.quantile(band, 0.95)) if band
                    else float("nan"),
                    "n_null": len(band), "posctrl_mi_lb": pc,
                    "posctrl_feature": feats[cols[j]],
                }
        mi_mean = float(np.mean(list(mis.values())))
        decomp = {}
        if name in decompose_set:
            for h in mi_h:
                decomp[str(h)] = decompose_mi(Xc, finite, h, args.seed)
        sf, sf_n = signflip(cols, args.signflip_h)
        row = {
            "name": name, "n_features": len(fs),
            "domain_auc": auc, "domain_auc_n": n_auc,
            "mean_kl": mean_kl,
            "mean_abs_dmean": float(np.nanmean(dmean[cols])),
            "top_drift_features": kl[:8],
            "mi_late_by_h": mis, "mi_late_mean": mi_mean,
            "signflip_rate": sf, "signflip_n_tested": sf_n,
            "mi_decompose": decomp,
            "family_counts": pd.Series([fam[f] for f in fs])
                               .value_counts().to_dict(),
            "features": fs,
        }
        if name == "full_v3":
            row["mi_null_posctrl"] = null_pc
            full_row = row
        results.append(row)
        print(f"  {name:14s} n={len(fs):3d}  AUC={auc:.4f}  kl={mean_kl:.4f}  "
              f"MI_late={mi_mean:+.5f} {mis}  flip={sf if sf == sf else -1:.2f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        for hh, dd in decomp.items():
            print(f"    decomp h={hh}: act={dd['mi_activity']:+.5f}  "
                  f"dir|move={dd['mi_direction_given_move']:+.5f}  "
                  f"move_frac={dd['move_frac_late']:.3f}", flush=True)

    # family drift attribution on the full set (mean KL / |Δmean| per family)
    kl_all = dict(per_feature_kl(X, fold_id, feats, n_folds=args.n_folds))
    fam_attr = {}
    for f in feats:
        fam_attr.setdefault(fam[f], []).append(
            (kl_all.get(f, float("nan")), dmean[feats.index(f)]))
    fam_table = {
        k: {"n": len(v),
            "mean_kl": float(np.nanmean([a for a, _ in v])),
            "max_kl": float(np.nanmax([a for a, _ in v])),
            "mean_abs_dmean": float(np.nanmean([b for _, b in v]))}
        for k, v in fam_attr.items()}

    # decision rule: MI floor = full set; among ≥floor pick min AUC
    floor = full_row["mi_late_mean"]
    eligible = [r for r in results if r["mi_late_mean"] >= floor]
    pick = sorted(eligible, key=lambda r: (r["domain_auc"], r["n_features"]))[0] \
        if eligible else None

    out = {
        "config": vars(args), "symbols": syms,
        "n_rows_pooled": int(len(X)), "n_features_full": len(feats),
        "family_counts": fam_counts, "hidden_long": HIDDEN_LONG,
        "label_drift": lab_drift,
        "family_drift_attribution": fam_table,
        "top_drift_full": sorted(kl_all.items(), key=lambda t: -t[1])[:20],
        "candidates": [{k: v for k, v in r.items() if k != "features"}
                       for r in results],
        "candidate_features": {r["name"]: r["features"] for r in results},
        "mi_floor_full": floor,
        "picked": ({k: v for k, v in pick.items() if k != "features"}
                   if pick else None),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    if pick:
        print(f"\nPICK: {pick['name']} n={pick['n_features']} "
              f"AUC={pick['domain_auc']:.4f} MI={pick['mi_late_mean']:+.5f} "
              f"(floor {floor:+.5f})", flush=True)
    else:
        print("\nPICK: none ≥ full-set MI floor", flush=True)
    print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
