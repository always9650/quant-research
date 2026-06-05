"""Pre-filter × cross-TF oracle-MI + forward-IC sweep (exp/btc-prefilter_ic).

Question: does causally denoising the price series BEFORE feature computation
raise the IC / oracle-MI of the existing V4 feature set? Reuses oracle_mi_tf's
resample + V4 build + DP oracle, inserting a prefilter on the price the features
are computed from.

RED LINES (enforced here):
  * Features are built on the FILTERED price (via processor enable_prefilter hook).
  * The DP oracle target uses the RAW resampled close (no denoised target).
  * Forward-return IC uses the RAW resampled close (no denoised target).
  * Every filter is causal (gated by prefilter.self_test_leakage()).

Run:
  uv run python tools/mcts_oracle/prefilter_oracle_mi_tf.py --tfs 1min
  uv run python tools/mcts_oracle/prefilter_oracle_mi_tf.py --tfs 6h 1D
  uv run python tools/mcts_oracle/prefilter_oracle_mi_tf.py --tfs 1min 6h 1D --stage 1
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif

from modules.params import Hyperparameters
from modules.processors.realtime_dataprocessor_v4 import RealTimeDataProcessorV4
from modules.processors.core.prefilter import self_test_leakage
from tools.mcts_oracle.dp_solver import solve_dp, FLAT
from tools.mcts_oracle.oracle_mi_tf import (
    TF_PARAMS, D_MI, HORIZONS, NON_FEAT, TRAIN_END, TEST_START, split_mask,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
CAMPAIGN = REPO_ROOT / "autoresearch" / "btcusdt_1min_prefilter_ic"
OUT_DIR = CAMPAIGN / "reports"
RESULTS_TSV = CAMPAIGN / "prefilter_results.tsv"

# Baseline references (L-MO13/18): 1MIN oracle-MI ≈ 0.0135-0.0172, max|IC| ≈ 0.0577.
MI_BASELINE_1MIN = 0.0135
GO_THRESHOLD = 0.05      # oracle-MI Go gate (L-MO16 roadmap)

# ── Stage-1 filter matrix (full menu × representative params) ─────────────────
# (method, window, param). param is method-specific; see prefilter.apply_causal_filter.
STAGE1_FILTERS = [
    ("none", 0, 0.0),                                      # baseline
    ("sma", 5, 0.0), ("sma", 20, 0.0), ("sma", 60, 0.0),
    ("ema", 5, 0.0), ("ema", 20, 0.0), ("ema", 60, 0.0),
    ("zlema", 10, 0.0), ("zlema", 30, 0.0),
    ("kama", 10, 0.0),
    ("butter", 0, 0.10), ("butter", 0, 0.05),              # param=cutoff
    ("supersmoother", 10, 0.0), ("supersmoother", 20, 0.0),
    ("median", 5, 0.0), ("median", 11, 0.0),
    ("kalman", 0, 0.01), ("kalman", 0, 0.001),             # param=Q/R
    ("hp", 0, 1600.0), ("hp", 0, 129600.0),                # param=lambda
    ("wavelet", 3, 0.0), ("wavelet", 4, 0.0),              # window=level
    ("fft", 256, 0.10), ("fft", 256, 0.25),                # window=W, param=keep_frac
]


def load_resampled(tf: str) -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    df = pd.DataFrame({
        "ts": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low":  arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    }).set_index("ts")
    if tf in ("1min", "1MIN"):
        return df
    rs = df.resample(tf).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    return rs


def _tf_key(tf: str) -> str:
    """Map resample alias to TF_PARAMS key."""
    t = tf.lower()
    if t in ("1min", "1m"):
        return "1min"
    if t in ("1d", "1day"):
        return "1D"
    return t  # 1h/4h/6h/12h


# Per-TF V4 lookbacks (extend oracle_mi_tf.TF_PARAMS with a 1MIN entry).
PARAMS_1MIN = dict(window_sizes=[20, 50, 100], signed=[5, 30, 240, 1440],
                   spectral=[256], wlev=4)


def _build_processor(hp):
    v = hp.data.processor_version
    if v == "v4":
        from modules.processors.realtime_dataprocessor_v4 import RealTimeDataProcessorV4
        return RealTimeDataProcessorV4(hp=hp)
    if v == "v3":
        from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3
        return RealTimeDataProcessorV3(hp=hp)
    from modules.processors.realtime_dataprocessor_v2 import RealTimeDataProcessorV2
    return RealTimeDataProcessorV2(hp=hp)


def build_features_prefilter(df_tf: pd.DataFrame, tf: str,
                             method: str, window: int, param: float,
                             cols: str, proc_version: str = "v2",
                             window_sizes=None) -> pd.DataFrame:
    key = _tf_key(tf)
    # PARAMS_1MIN for 1min; TF_PARAMS for known high TFs; default for any other
    # (e.g. 15min) — only window_sizes matters for V2/V3; V4-only signed/spectral/
    # wavelet keys are harmless defaults.
    _DEFAULT_P = dict(window_sizes=[20, 50, 100], signed=[5, 20, 60], spectral=[64], wlev=4)
    p = PARAMS_1MIN if key == "1min" else TF_PARAMS.get(key, _DEFAULT_P)
    hp = Hyperparameters()
    hp.data.processor_version = proc_version
    hp.data.enable_mtf_broadcast = False
    hp.data.enable_data_volume = False
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    hp.data.window_sizes = list(window_sizes) if window_sizes else p["window_sizes"]
    # V4-only lookbacks (harmless for v2/v3)
    hp.data.signed_structure_periods = p["signed"]
    hp.data.spectral_windows = p["spectral"]
    hp.data.wavelet_levels = p["wlev"]
    # prefilter hook (red line: features only — oracle/IC use raw close below)
    hp.data.enable_prefilter = (method != "none")
    hp.data.prefilter_method = method
    hp.data.prefilter_window = int(window)
    hp.data.prefilter_param = float(param)
    hp.data.prefilter_cols = cols

    proc = _build_processor(hp)
    if os.environ.get("PREFILTER_FAST_STATS", "1") == "1":
        # Swap the slow rolling-apply StatisticalFeatures for the vectorized exact
        # equivalent (~50x; ~98% of build cost). type-exact so V3's HLC3 stat
        # subclass is untouched. Autocorr/Hurst exact; Skew/Kurt ~99% (fp boundary).
        from modules.processors.core.statistical_features import StatisticalFeatures
        from tools.mcts_oracle.fast_stat_features import FastStatisticalFeatures
        proc.feature_groups = [
            FastStatisticalFeatures() if type(g) is StatisticalFeatures else g
            for g in proc.feature_groups
        ]
    in_df = df_tf.reset_index().rename(columns={"ts": "Date"})
    out = proc.process(in_df)
    out["Date"] = pd.to_datetime(out["Date"])
    return out.set_index("Date")


def slab_split_dates(index: pd.DatetimeIndex, rate_split: bool):
    """Return (train_end, test_start) timestamps. rate_split=True → 70/15/15 by
    position on a contiguous slab; else the global date boundaries (matching the
    established cross-TF baselines). Date-based boundaries align automatically
    across df_tf (full) and features (warmup-dropped subset)."""
    if not rate_split:
        return TRAIN_END, TEST_START
    n = len(index)
    return index[int(n * 0.70)], index[int(n * 0.85)]


def date_masks(index: pd.DatetimeIndex, train_end, test_start) -> dict:
    return {
        "train": index <= train_end,
        "valid": (index > train_end) & (index < test_start),
        "test": index >= test_start,
    }


def oracle_best_target_raw(df_tf: pd.DataFrame, lookahead_D: int,
                           masks: dict) -> pd.DataFrame:
    """DP per split on RAW close. Returns ts + split + best_target_flat."""
    frames = []
    for name, mask in masks.items():
        sub = df_tf.loc[mask]
        if len(sub) < lookahead_D + 2:
            continue
        out = solve_dp(sub["Close"].to_numpy(), lookahead_D=lookahead_D)
        frames.append(pd.DataFrame({
            "ts": sub.index, "split": name,
            "best_target_flat": out["best_target"][:, FLAT],
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mi_per_feature(features: pd.DataFrame, oracle_valid: pd.DataFrame) -> pd.DataFrame:
    feat = features.reindex(oracle_valid["ts"])
    target = oracle_valid["best_target_flat"].to_numpy().astype(int)
    valid = target >= 0
    rng = np.random.default_rng(0)
    rows = []
    for col in feat.columns:
        if col in NON_FEAT:
            continue
        x = feat[col].to_numpy(dtype=np.float64)
        mask = valid & np.isfinite(x)
        if mask.sum() < 100:
            continue
        x_use = x[mask].reshape(-1, 1)
        y_use = target[mask]
        n_sub = min(20_000, len(x_use))
        sel = rng.choice(len(x_use), n_sub, replace=False)
        try:
            mi = float(mutual_info_classif(x_use[sel], y_use[sel], random_state=0)[0])
        except Exception:
            mi = np.nan
        rows.append({"feature": col, "n": int(mask.sum()), "mi": mi})
    return pd.DataFrame(rows).sort_values("mi", ascending=False) if rows else pd.DataFrame()


def ic_per_feature_raw_target(features: pd.DataFrame, raw_close: pd.Series,
                              test_start,
                              max_rows: int = 400_000) -> pd.DataFrame:
    """Forward-return Spearman IC on test split. Target = RAW close fwd return.

    Vectorized: `DataFrame.corrwith(method='spearman')` ranks once per horizon
    and computes all feature ICs in one pairwise-complete call (replaces N×H
    separate spearmanr calls — the 1MIN bottleneck). For very long test splits
    the rows are uniformly subsampled to `max_rows` (rank-correlation is
    distribution-stable under uniform subsampling; keeps 1MIN tractable).
    """
    test = features.loc[features.index >= test_start]
    feat_cols = [c for c in test.columns if c not in NON_FEAT]
    if len(test) > max_rows:
        sel = np.linspace(0, len(test) - 1, max_rows).astype(int)
        test = test.iloc[sel]
    rc = raw_close.reindex(test.index)
    X = test[feat_cols]
    rows = []
    for h in HORIZONS:
        fwd = np.log(rc.shift(-h) / rc).replace([np.inf, -np.inf], np.nan)
        ics = X.corrwith(fwd, method="spearman")  # one vectorized call, all features
        for col in feat_cols:
            ic = ics.get(col, np.nan)
            rows.append({"feature": col, "horizon": h,
                         "ic_test": float(ic) if ic == ic else 0.0})
    return pd.DataFrame(rows)


def run_cell(tf: str, method: str, window: int, param: float,
             df_tf: pd.DataFrame, raw_close: pd.Series, ov: pd.DataFrame,
             test_start, proc_version: str = "v2", cols: str = "close") -> dict:
    """One filter cell. df_tf / raw_close / ov are hoisted per-TF (identical
    across all filters on a TF since the oracle target uses raw close)."""
    feats = build_features_prefilter(df_tf, tf, method, window, param, cols, proc_version)

    mi = mi_per_feature(feats, ov) if len(ov) > 100 else pd.DataFrame()
    best_mi = float(mi["mi"].max(skipna=True)) if not mi.empty else float("nan")
    best_mi_feat = mi.iloc[0]["feature"] if not mi.empty else "-"

    ic = ic_per_feature_raw_target(feats, raw_close, test_start)
    h30 = ic[ic["horizon"] == 30].copy()
    h30["abs"] = h30["ic_test"].abs()
    h30 = h30.sort_values("abs", ascending=False)
    max_ic = float(h30["abs"].max()) if not h30.empty else float("nan")
    max_ic_feat = h30.iloc[0]["feature"] if not h30.empty else "-"

    label = f"{method}" + (f"_w{window}" if window else "") + (f"_p{param:g}" if param else "")
    print(f"  [{tf:>5}] {label:<22} max|IC|h30={max_ic:.4f} ({max_ic_feat:<20}) "
          f"best_MI={best_mi:.4f} ({best_mi_feat})  n_valid={len(ov)}", flush=True)

    return {
        "tf": tf, "method": method, "window": window, "param": param, "cols": cols,
        "proc_version": proc_version,
        "n_bars": len(df_tf), "n_valid": len(ov),
        "max_ic_h30": max_ic, "max_ic_feature": max_ic_feat,
        "best_mi": best_mi, "best_mi_feature": best_mi_feat,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", nargs="+", default=["1min"], help="e.g. 1min 6h 1D")
    ap.add_argument("--stage", type=int, default=1, help="1=full menu sweep")
    ap.add_argument("--cols", default="close", choices=["close", "ohlc"])
    ap.add_argument("--proc-version", default="v2", choices=["v2", "v3", "v4"],
                    help="feature processor. v2=standard TA features (default, clean "
                         "prefilter test); v4 includes freq families (double-filtering).")
    ap.add_argument("--slab-bars", type=int, default=0,
                    help="if a TF's series exceeds this, take a contiguous slab "
                         "straddling --slab-start (keeps 1MIN tractable). 0=full series.")
    ap.add_argument("--slab-start", default="2020-03-01",
                    help="start date of the 1MIN slab (chosen to straddle TRAIN_END "
                         "2020-09-09 and TEST_START 2022-01-01 with rate-based 70/15/15 split).")
    ap.add_argument("--filters", nargs="*", default=None,
                    help="optional subset of methods to run (else full Stage-1 menu)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== leakage self-test (must be ALL CAUSAL) ===")
    if not self_test_leakage(verbose=False):
        raise SystemExit("ABORT: a prefilter is non-causal — fix before any IC/MI claim")
    print("  ALL CAUSAL ✓\n")

    matrix = STAGE1_FILTERS
    if args.filters:
        matrix = [f for f in STAGE1_FILTERS if f[0] in set(args.filters)]

    print(f"proc_version={args.proc_version}  slab_bars={args.slab_bars}  "
          f"slab_start={args.slab_start}\n", flush=True)

    all_rows = []
    for tf in args.tfs:
        print(f"\n========== TF = {tf} ==========", flush=True)
        # hoist per-TF invariants: data load + DP oracle are identical across
        # all filters on a TF (oracle uses raw close) — compute once.
        df_tf = load_resampled(tf)
        # Slab the series if it exceeds the cap (1MIN tractability). Take a
        # contiguous window from slab_start so train/valid/test all non-empty.
        rate_split = False
        if args.slab_bars and len(df_tf) > args.slab_bars:
            start = pd.Timestamp(args.slab_start)
            pos = df_tf.index.searchsorted(start)
            df_tf = df_tf.iloc[pos: pos + args.slab_bars]
            rate_split = True
            print(f"  [{tf}] slab: {len(df_tf):,} bars "
                  f"{df_tf.index[0].date()}..{df_tf.index[-1].date()} (rate split 70/15/15)",
                  flush=True)
        train_end, test_start = slab_split_dates(df_tf.index, rate_split)
        masks = date_masks(df_tf.index, train_end, test_start)
        raw_close = df_tf["Close"].copy()
        t0 = pd.Timestamp.utcnow()
        oracle = oracle_best_target_raw(df_tf, D_MI, masks)
        ov = oracle[oracle["split"] == "valid"].reset_index(drop=True)
        print(f"  [{tf}] {len(df_tf):,} bars, oracle DP done "
              f"({(pd.Timestamp.utcnow()-t0).total_seconds():.0f}s), n_valid={len(ov)}, "
              f"split @ {pd.Timestamp(train_end).date()}/{pd.Timestamp(test_start).date()}",
              flush=True)
        for (method, window, param) in matrix:
            try:
                row = run_cell(tf, method, window, param, df_tf, raw_close, ov,
                               test_start, proc_version=args.proc_version, cols=args.cols)
                all_rows.append(row)
            except Exception as e:
                print(f"  [{tf}] {method} w{window} p{param} FAILED: {e}", flush=True)
            _flush(all_rows)  # per-cell flush → incremental visibility + crash-safe

    _flush(all_rows)
    _summary(all_rows)


def _flush(rows: list):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_TSV, sep="\t", index=False, float_format="%.5f")


def _summary(rows: list):
    if not rows:
        return
    df = pd.DataFrame(rows)
    print("\n\n================ PREFILTER SWEEP SUMMARY ================")
    print(f"Baseline ref: 1MIN oracle-MI={MI_BASELINE_1MIN} | Go gate ≥{GO_THRESHOLD}")
    for tf in df["tf"].unique():
        sub = df[df["tf"] == tf].copy()
        base = sub[sub["method"] == "none"]
        base_ic = float(base["max_ic_h30"].iloc[0]) if not base.empty else float("nan")
        base_mi = float(base["best_mi"].iloc[0]) if not base.empty else float("nan")
        print(f"\n--- {tf} (baseline none: max|IC|={base_ic:.4f}, MI={base_mi:.4f}) ---")
        sub["ic_lift"] = sub["max_ic_h30"] - base_ic
        sub["mi_lift"] = sub["best_mi"] - base_mi
        top = sub.sort_values("best_mi", ascending=False).head(6)
        for _, r in top.iterrows():
            verdict = "GO" if r["best_mi"] >= GO_THRESHOLD else (
                "lift" if r["mi_lift"] > 0.003 else "flat/neg")
            print(f"  {r['method']:<14} w{int(r['window'])} p{r['param']:g}  "
                  f"max|IC|={r['max_ic_h30']:.4f} (Δ{r['ic_lift']:+.4f})  "
                  f"MI={r['best_mi']:.4f} (Δ{r['mi_lift']:+.4f})  → {verdict}")
    print(f"\nFull results: {RESULTS_TSV}")


if __name__ == "__main__":
    main()
