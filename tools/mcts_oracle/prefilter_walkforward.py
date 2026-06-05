"""Prefilter walk-forward study v2 — physical-time params + K-fold OOS (exp/btc-prefilter_ic).

Addresses three methodology upgrades over the Stage-1 sweep:

  1. PHYSICAL-TIME filter params (decoupled from window_sizes, which is itself a
     research axis). Every filter family maps a target *effective smoothing
     window* (in physical time) to its native param, so a "1-day denoise" means
     the same wall-clock smoothing on every TF. Auto-fixes the Stage-1 FFT-W /
     HP-λ TF-scaling defects.

  2. CONTIGUOUS K-FOLD OOS with purge (replaces the single fixed split). Per TF
     the series is partitioned into K contiguous folds; IC/oracle-MI are computed
     within each fold and aggregated PER FEATURE across folds (a feature must be
     consistently informative to win), reported as mean ± std. This is the
     principled generalization of the Stage-2 test-split check: a small-sample
     artifact shows up as high cross-fold std. Fold tails are purged by the
     max forecast horizon to avoid label leakage across folds.

  3. TF axis = {1min, 15min, 1h, 6h, 1D}. 1min uses a slab for tractability;
     others run full series.

RED LINES (unchanged): oracle target (DP V*, D=20) and forward-return IC use the
RAW resampled close; features are built on the FILTERED close. Leakage self-test
gates every run.

Build-once / eval-many: features are built once per (TF, family, horizon); the K
folds are just date masks — they add no feature-build cost.

Run:
  uv run python tools/mcts_oracle/prefilter_walkforward.py --tfs 6h 1D          # fast smoke
  uv run python tools/mcts_oracle/prefilter_walkforward.py --tfs 1min 15min 1h 6h 1D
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

from tools.mcts_oracle.dp_solver import solve_dp, FLAT
from tools.mcts_oracle.prefilter_oracle_mi_tf import (
    load_resampled, build_features_prefilter, mi_per_feature, NON_FEAT, D_MI, CAMPAIGN,
)
from modules.processors.core.prefilter import self_test_leakage

RESULTS_TSV = CAMPAIGN / "prefilter_walkforward_results.tsv"
PERCOL_TSV = CAMPAIGN / "prefilter_walkforward_percol.tsv"
GO = 0.05
HORIZONS = [1, 5, 30]
MAX_H = max(HORIZONS)

# physical smoothing horizons (minutes): 2h, 8h, 1day, 3day, 1week, 1month
PHYS_HORIZONS_MIN = [120, 480, 1440, 4320, 10080, 43200]
TF_BAR_MIN = {"1min": 1, "15min": 15, "1h": 60, "6h": 360, "1D": 1440}
TF_K = {"1min": 6, "15min": 8, "1h": 6, "6h": 5, "1D": 3}
# Fast vectorized StatisticalFeatures (~50x) makes full-4M 1MIN affordable, so no
# slab is needed — K-folds now span 2017-2024 (cross-regime), removing the
# single-regime caveat of the earlier 200k slab.
TF_SLAB = {}                        # all TFs: full series
SLAB_START = "2020-03-01"
FAMILIES = ["sma", "ema", "zlema", "kama", "supersmoother", "median",
            "butter", "kalman", "hp", "wavelet", "fft"]


def family_param(method: str, w_bars: int, n: int):
    """Map a target effective smoothing window (bars) → (window, param) for the
    given filter family. Unifies all families onto one physical scale."""
    w = max(3, int(round(w_bars)))
    if method in ("sma", "ema", "zlema", "kama", "supersmoother", "median"):
        return w, 0.0
    if method == "butter":
        return 0, float(min(0.95, 2.0 / w))            # cutoff: period~w passes
    if method == "kalman":
        K = 2.0 / (w + 1.0)
        return 0, float(K * K / (1.0 - K))             # Q/R giving EMA-equiv span w
    if method == "hp":
        return 0, float(w) ** 4                          # one-sided HP λ ≈ w^4
    if method == "wavelet":
        return max(1, int(round(np.log2(w)))), 0.0       # level J: scale ~2^J = w
    if method == "fft":
        wwin = int(min(max(4 * w, 64), 2048, max(64, n // 8)))
        return wwin, float(min(1.0, 2.0 / w))            # keep periods > w
    raise ValueError(method)


def kfold_masks(index: pd.DatetimeIndex, k: int):
    """K contiguous folds with the last MAX_H bars of each purged (label leak)."""
    n = len(index)
    edges = np.linspace(0, n, k + 1).astype(int)
    folds = []
    for i in range(k):
        lo, hi = edges[i], edges[i + 1]
        hi_purged = max(lo, hi - MAX_H)
        if hi_purged - lo > D_MI + 60:
            folds.append((lo, hi_purged))
    return folds


def fold_mi(feats: pd.DataFrame, raw_close: pd.Series, lo: int, hi: int) -> pd.Series:
    """Per-feature oracle-MI within one fold (raw-close DP target)."""
    idx = feats.index[lo:hi]
    close = raw_close.reindex(idx)
    if len(close) < D_MI + 10:
        return pd.Series(dtype=float)
    out = solve_dp(close.to_numpy(), lookahead_D=D_MI)
    ov = pd.DataFrame({"ts": idx, "best_target_flat": out["best_target"][:, FLAT]})
    mi = mi_per_feature(feats.loc[idx], ov)
    return mi.set_index("feature")["mi"] if not mi.empty else pd.Series(dtype=float)


def fold_ic(feats: pd.DataFrame, raw_close: pd.Series, lo: int, hi: int,
            h: int = 30) -> pd.Series:
    """Per-feature forward-return Spearman IC within one fold (raw-close target)."""
    idx = feats.index[lo:hi]
    rc = raw_close.reindex(idx)
    fwd = np.log(rc.shift(-h) / rc).replace([np.inf, -np.inf], np.nan)
    feat_cols = [c for c in feats.columns if c not in NON_FEAT]
    sub = feats.loc[idx, feat_cols]
    if len(sub) > 200_000:
        sel = np.linspace(0, len(sub) - 1, 200_000).astype(int)
        sub = sub.iloc[sel]; fwd = fwd.iloc[sel]
    return sub.corrwith(fwd, method="spearman").abs()


def agg_per_feature(per_fold: list) -> pd.DataFrame:
    """per_fold: list of pd.Series (feature→value). Return DataFrame indexed by
    feature with [mean, std, n_folds] across folds (features present in >=2 folds)."""
    if not per_fold:
        return pd.DataFrame(columns=["mean", "std", "n_folds"])
    df = pd.concat(per_fold, axis=1)
    n_present = df.notna().sum(axis=1)
    df = df[n_present >= max(2, len(per_fold) // 2)]
    if df.empty:
        return pd.DataFrame(columns=["mean", "std", "n_folds"])
    return pd.DataFrame({
        "mean": df.mean(axis=1, skipna=True),
        "std": df.std(axis=1, skipna=True),
        "n_folds": df.notna().sum(axis=1),
    })


def aggregate(per_fold: list) -> tuple:
    """Return (best_feat, mean, std) — the feature with the highest cross-fold MEAN."""
    pf = agg_per_feature(per_fold)
    if pf.empty:
        return "-", float("nan"), float("nan")
    best = pf["mean"].idxmax()
    return best, float(pf.loc[best, "mean"]), float(pf.loc[best, "std"])


def run_tf(tf: str, all_rows: list, percol_rows: list, proc_version: str = "v2",
           window_sizes=None):
    print(f"\n========== TF = {tf} ==========", flush=True)
    df_tf = load_resampled(tf)
    slab = TF_SLAB.get(tf, 0)
    if slab and len(df_tf) > slab:
        pos = df_tf.index.searchsorted(pd.Timestamp(SLAB_START))
        df_tf = df_tf.iloc[pos: pos + slab]
        print(f"  slab {len(df_tf):,} bars {df_tf.index[0].date()}..{df_tf.index[-1].date()}",
              flush=True)
    n = len(df_tf)
    bar_min = TF_BAR_MIN[tf]
    k = TF_K[tf]

    # valid physical horizons → bars, with 3 <= W <= n/8
    horizons = []
    for hm in PHYS_HORIZONS_MIN:
        w = hm / bar_min
        if 3 <= w <= n / 8:
            horizons.append((hm, int(round(w))))
    hlabel = ", ".join(f"{hm}m→{w}b" for hm, w in horizons)
    print(f"  n={n:,} bar={bar_min}min K={k} horizons: {hlabel}", flush=True)

    raw_close = df_tf["Close"].copy()

    # baseline (none): build once, K-fold MI/IC
    def eval_cell(method, window, param, label):
        feats = build_features_prefilter(df_tf, tf, method, window, param, "close",
                                         proc_version, window_sizes=window_sizes)
        folds = kfold_masks(feats.index, k)
        mis = [fold_mi(feats, raw_close, lo, hi) for lo, hi in folds]
        ics = [fold_ic(feats, raw_close, lo, hi) for lo, hi in folds]
        # per-feature aggregation across folds (the per-COLUMN deliverable)
        mi_pf = agg_per_feature(mis)
        ic_pf = agg_per_feature(ics)
        for feat in set(mi_pf.index) | set(ic_pf.index):
            percol_rows.append({
                "tf": tf, "proc_version": proc_version, "method": method, "label": label,
                "feature": feat,
                "mi_mean": float(mi_pf.loc[feat, "mean"]) if feat in mi_pf.index else float("nan"),
                "mi_std": float(mi_pf.loc[feat, "std"]) if feat in mi_pf.index else float("nan"),
                "ic_mean": float(ic_pf.loc[feat, "mean"]) if feat in ic_pf.index else float("nan"),
                "ic_std": float(ic_pf.loc[feat, "std"]) if feat in ic_pf.index else float("nan"),
                "n_folds": int(mi_pf.loc[feat, "n_folds"]) if feat in mi_pf.index else 0,
            })
        # cell-level summary (max over features)
        mf, mi_mean, mi_std = aggregate(mis)
        cf, ic_mean, ic_std = aggregate(ics)
        verdict = ("GO" if (mi_mean >= GO and not np.isnan(mi_std)
                            and mi_mean - mi_std >= GO) else
                   "borderline" if mi_mean >= GO else "NoGo")
        print(f"  [{tf:>5}] {label:<22} MI={mi_mean:.4f}±{mi_std:.4f} ({mf:<20}) "
              f"maxIC={ic_mean:.4f}±{ic_std:.4f}  {verdict}", flush=True)
        all_rows.append({
            "tf": tf, "proc_version": proc_version, "method": method, "label": label,
            "n_bars": n, "k_folds": len(folds),
            "mi_mean": mi_mean, "mi_std": mi_std, "mi_feat": mf,
            "ic_mean": ic_mean, "ic_std": ic_std, "verdict": verdict,
        })
        _flush(all_rows)
        _flush_percol(percol_rows)

    eval_cell("none", 0, 0.0, "none")
    for method in FAMILIES:
        for hm, w in horizons:
            window, param = family_param(method, w, n)
            hlab = {120: "2h", 480: "8h", 1440: "1d", 4320: "3d",
                    10080: "1w", 43200: "1mo"}[hm]
            try:
                eval_cell(method, window, param, f"{method}_{hlab}")
            except Exception as e:
                print(f"  [{tf}] {method}_{hlab} FAILED: {e}", flush=True)


def _flush(rows):
    if rows:
        pd.DataFrame(rows).to_csv(RESULTS_TSV, sep="\t", index=False, float_format="%.5f")


def _flush_percol(rows):
    if rows:
        pd.DataFrame(rows).to_csv(PERCOL_TSV, sep="\t", index=False, float_format="%.5f")


def _summary(rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    print("\n\n================ WALK-FORWARD SUMMARY (mean±std across K folds) ================")
    for tf in df["tf"].unique():
        sub = df[df["tf"] == tf].copy()
        base = sub[sub["method"] == "none"]
        bmi = float(base["mi_mean"].iloc[0]) if not base.empty else float("nan")
        print(f"\n--- {tf} (baseline none MI={bmi:.4f}) ---")
        top = sub.sort_values("mi_mean", ascending=False).head(6)
        for _, r in top.iterrows():
            print(f"  {r['label']:<20} MI={r['mi_mean']:.4f}±{r['mi_std']:.4f} "
                  f"(Δ{r['mi_mean']-bmi:+.4f}) maxIC={r['ic_mean']:.4f}  {r['verdict']}")
    print(f"\nGO = mean-std >= {GO} (robust across folds). Full: {RESULTS_TSV}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", nargs="+", default=["1min", "15min", "1h", "6h", "1D"])
    ap.add_argument("--proc-version", default="v2", choices=["v2", "v3", "v4"],
                    help="feature processor producing the columns under study")
    ap.add_argument("--window-sizes", type=int, nargs="+", default=None,
                    help="override feature window_sizes (robustness check); default [20,50,100]")
    args = ap.parse_args()
    print(f"=== leakage self-test (proc={args.proc_version}) ===", flush=True)
    if not self_test_leakage(verbose=False):
        raise SystemExit("ABORT: non-causal filter")
    print("  ALL CAUSAL ✓", flush=True)
    if args.window_sizes:
        print(f"  window_sizes override: {args.window_sizes}", flush=True)
    rows, percol_rows = [], []
    for tf in args.tfs:
        run_tf(tf, rows, percol_rows, args.proc_version, window_sizes=args.window_sizes)
    _flush(rows)
    _flush_percol(percol_rows)
    _summary(rows)
    print(f"Per-column IC/MI (with vs without filter): {PERCOL_TSV}")


if __name__ == "__main__":
    main()
