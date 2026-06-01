"""Generalized cross-TF oracle-MI + forward-IC probe (Path B / OQ-29).

phase3_decision.md §6 picks Path B (higher-TF sampling, 4H start) as the primary
pivot. The cheap, offline first gate (OQ-29) is: does the 4H oracle MI sit between
1MIN (0.0135) and 1D (0.047)? This tool answers it for any TF and also reports
forward-return Spearman IC (comparable to phase2a cross-TF IC).

For each TF it:
  1. resamples 1MIN raw OHLC → TF
  2. builds V4 features (V2 strong-test core + V4 signed/frequency families;
     MTF off) with TF-appropriate lookback periods (so warmup does not eat the
     short higher-TF series)
  3. runs the bounded-depth DP oracle (dp_solver) per split
  4. MI(best_target_flat, feature) via sklearn mutual_info_classif (same
     estimator as oracle_analyzer_1d → comparable to L-MO07's 0.047)
  5. forward-return Spearman IC per feature × horizon

Vectorized: feature assembly is one processor pass per split (at 4H/1D the bar
count is small, so the whole probe runs in seconds — no 1MIN fragmentation cost).

Run:
  uv run --active python tools/mcts_oracle/oracle_mi_tf.py --tfs 4h
  uv run --active python tools/mcts_oracle/oracle_mi_tf.py --tfs 1h 4h 6h
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif

from modules.params import Hyperparameters
from modules.processors.realtime_dataprocessor_v4 import RealTimeDataProcessorV4
from tools.mcts_oracle.dp_solver import solve_dp, SHORT, FLAT, LONG

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"

TRAIN_END = pd.Timestamp("2020-09-09")
TEST_START = pd.Timestamp("2022-01-01")

D_MI = 20            # lookahead (TF-bars) used for the MI gate, matching 1d analyzer
HORIZONS = [1, 5, 30]
NON_FEAT = {"Open", "High", "Low", "Close", "Volume", "Date"}

# Per-TF V4 lookback params so warmup << series length on short higher-TF series.
TF_PARAMS = {
    # window_sizes kept at [20,50,100] for all TFs: TechnicalIndicators hard-codes
    # a BB_Position_100 reference, and warmup=100 bars is small vs every TF's length.
    "1h":  dict(window_sizes=[20, 50, 100], signed=[5, 30, 240], spectral=[256], wlev=4),
    "4h":  dict(window_sizes=[20, 50, 100], signed=[5, 20, 60],  spectral=[64],  wlev=4),
    "6h":  dict(window_sizes=[20, 50, 100], signed=[5, 20, 60],  spectral=[64],  wlev=4),
    "12h": dict(window_sizes=[20, 50, 100], signed=[5, 20, 60],  spectral=[32],  wlev=3),
    "1D":  dict(window_sizes=[20, 50, 100], signed=[5, 20, 60],  spectral=[32],  wlev=3),
}
NEW_FAMILY_PREFIXES = (
    "ATRNormReturn", "WickAsym", "Ehlers_", "Spectral_", "Dominant_Period",
    "Band_Power", "Wavelet_",
)


def load_resampled(tf: str) -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    df = pd.DataFrame({
        "ts": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low":  arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    }).set_index("ts")
    rs = df.resample(tf).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    return rs


def build_features(df_tf: pd.DataFrame, tf: str) -> pd.DataFrame:
    p = TF_PARAMS[tf]
    hp = Hyperparameters()
    hp.data.processor_version = "v4"
    hp.data.enable_mtf_broadcast = False
    hp.data.enable_data_volume = False
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    hp.data.window_sizes = p["window_sizes"]
    hp.data.signed_structure_periods = p["signed"]
    hp.data.spectral_windows = p["spectral"]
    hp.data.wavelet_levels = p["wlev"]

    proc = RealTimeDataProcessorV4(hp=hp)
    in_df = df_tf.reset_index().rename(columns={"ts": "Date"})
    out = proc.process(in_df)
    out["Date"] = pd.to_datetime(out["Date"])
    return out.set_index("Date")


def split_mask(idx: pd.DatetimeIndex) -> dict:
    return {
        "train": idx <= TRAIN_END,
        "valid": (idx > TRAIN_END) & (idx < TEST_START),
        "test":  idx >= TEST_START,
    }


def oracle_best_target(df_tf: pd.DataFrame, lookahead_D: int) -> pd.DataFrame:
    """Run DP per split; return concatenated frame with ts + best_target_flat."""
    masks = split_mask(df_tf.index)
    frames = []
    for name, mask in masks.items():
        sub = df_tf.loc[mask]
        if len(sub) < lookahead_D + 2:
            continue
        out = solve_dp(sub["Close"].to_numpy(), lookahead_D=lookahead_D)
        frames.append(pd.DataFrame({
            "ts": sub.index,
            "split": name,
            "best_target_flat": out["best_target"][:, FLAT],
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mi_per_feature(features: pd.DataFrame, oracle: pd.DataFrame) -> pd.DataFrame:
    feat = features.reindex(oracle["ts"])
    target = oracle["best_target_flat"].to_numpy().astype(int)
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
    return pd.DataFrame(rows).sort_values("mi", ascending=False)


def ic_per_feature(features: pd.DataFrame) -> pd.DataFrame:
    """Forward-return Spearman IC on the test split, per feature × horizon."""
    masks = split_mask(features.index)
    test = features.loc[masks["test"]]
    close = test["Close"]
    rows = []
    for h in HORIZONS:
        fwd = np.log(close.shift(-h) / close).replace([np.inf, -np.inf], np.nan)
        for col in test.columns:
            if col in NON_FEAT:
                continue
            s = pd.concat([test[col], fwd], axis=1).dropna()
            if len(s) < 50:
                continue
            ic = spearmanr(s.iloc[:, 0], s.iloc[:, 1]).correlation
            rows.append({"feature": col, "horizon": h, "ic_test": float(ic) if ic == ic else 0.0})
    return pd.DataFrame(rows)


def is_new_family(name: str) -> bool:
    return any(name.startswith(p) for p in NEW_FAMILY_PREFIXES)


def run_tf(tf: str) -> dict:
    print(f"\n========== TF={tf} ==========")
    df_tf = load_resampled(tf)
    print(f"resampled {tf}: {len(df_tf):,} bars  "
          f"{df_tf.index[0].date()} .. {df_tf.index[-1].date()}")
    feats = build_features(df_tf, tf)
    n_feat = len([c for c in feats.columns if c not in NON_FEAT])
    print(f"V4 features: {feats.shape} ({n_feat} feature cols)")

    oracle = oracle_best_target(df_tf, D_MI)
    ov = oracle[oracle["split"] == "valid"]
    print(f"oracle D={D_MI} valid bars: {len(ov)}")
    mi = mi_per_feature(feats, ov.reset_index(drop=True)) if len(ov) > 100 else pd.DataFrame()
    ic = ic_per_feature(feats)

    if not mi.empty:
        mi["new_family"] = mi["feature"].apply(is_new_family)
        mi.to_csv(OUT_DIR / f"oracle_mi_{tf}_D{D_MI}_valid.tsv", sep="\t", index=False, float_format="%.5f")
        print(f"\n--- Top 12 features by MI vs {tf} oracle best_target_flat (D={D_MI}, valid) ---")
        print(mi.head(12).to_string(index=False))
        best_mi = mi["mi"].max(skipna=True)
        best_new = mi[mi["new_family"]]["mi"].max(skipna=True) if mi["new_family"].any() else float("nan")
    else:
        best_mi = float("nan"); best_new = float("nan")

    h30 = ic[ic["horizon"] == 30].copy()
    h30["abs"] = h30["ic_test"].abs()
    h30 = h30.sort_values("abs", ascending=False)
    max_ic = h30["abs"].max() if not h30.empty else float("nan")
    print(f"\n--- max |IC_test| @ h=30 ({tf}): {max_ic:.4f} ---")
    print(h30.head(8)[["feature", "ic_test"]].to_string(index=False))

    return {"tf": tf, "n_bars": len(df_tf), "n_valid": len(ov),
            "best_mi": best_mi, "best_mi_new_family": best_new, "max_ic_h30": max_ic}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", nargs="+", default=["4h"], help="resample TFs, e.g. 1h 4h 6h 1D")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = [run_tf(tf) for tf in args.tfs]
    s = pd.DataFrame(summary)
    s.to_csv(OUT_DIR / "oracle_mi_cross_tf_summary.tsv", sep="\t", index=False, float_format="%.5f")

    print("\n\n================ CROSS-TF SUMMARY ================")
    print(s.to_string(index=False))
    print("\nReference: 1MIN oracle MI=0.0135 (L-MO01) | 1D oracle MI=0.047 (L-MO07)")
    for r in summary:
        if r["best_mi"] == r["best_mi"]:  # not NaN
            lift = r["best_mi"] / 0.0135
            verdict = ("Go ≥0.05" if r["best_mi"] >= 0.05
                       else "borderline ≥0.025" if r["best_mi"] >= 0.025
                       else "insufficient <0.025")
            print(f"  {r['tf']:>3}: best MI={r['best_mi']:.4f} ({lift:.2f}× 1MIN) "
                  f"| new-family best MI={r['best_mi_new_family']:.4f} | {verdict}")


if __name__ == "__main__":
    main()
