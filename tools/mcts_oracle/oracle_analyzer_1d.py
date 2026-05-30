"""1D Oracle DP + features-MI validation.

Resample raw 1MIN → 1D, run DP solver for multiple lookahead D, then compute
MI between best_target_flat and all V3 features on 1D timeframe.

Tests whether the 4× IC lift at 1D (per phase2a_multi_tf_full_features_ic.md)
translates to oracle MI lift — directly comparable to Phase 1 1MIN MI 0.0135.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from modules.params import Hyperparameters
from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3
from tools.mcts_oracle.dp_solver import solve_dp, SHORT, FLAT, LONG

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
SIGNALS_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"

TRAIN_END = pd.Timestamp("2020-09-09")
TEST_START = pd.Timestamp("2022-01-01")

D_VALUES = [10, 20, 30, 60]


def load_1d() -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    df = pd.DataFrame({
        "ts": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low":  arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    }).set_index("ts")
    rs = df.resample("1D").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    return rs


def run_dp_per_split(df_1d: pd.DataFrame, lookahead_D: int) -> dict:
    splits = {
        "train": df_1d.index <= TRAIN_END,
        "valid": (df_1d.index > TRAIN_END) & (df_1d.index < TEST_START),
        "test":  df_1d.index >= TEST_START,
    }
    results = {}
    for name, mask in splits.items():
        sub = df_1d.loc[mask]
        if len(sub) < lookahead_D + 2:
            continue
        close = sub["Close"].to_numpy()
        out = solve_dp(close, lookahead_D=lookahead_D)
        df_out = pd.DataFrame({
            "bar_idx": np.where(mask)[0],
            "ts": sub.index,
            "close": close,
            "V_short": out["V"][:, SHORT],
            "V_flat":  out["V"][:, FLAT],
            "V_long":  out["V"][:, LONG],
            "best_target_flat":  out["best_target"][:, FLAT],
            "best_target_long":  out["best_target"][:, LONG],
            "best_target_short": out["best_target"][:, SHORT],
            "certainty_flat": out["certainty"][:, FLAT],
        })
        results[name] = df_out
    return results


def compute_features_1d(df_1d: pd.DataFrame) -> pd.DataFrame:
    hp = Hyperparameters()
    hp.data.processor_version = "v3"
    hp.data.enable_data_volume = False
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    proc = RealTimeDataProcessorV3(hp=hp)
    in_df = df_1d.reset_index().rename(columns={"ts": "Date"})
    out = proc.process(in_df)
    out["Date"] = pd.to_datetime(out["Date"])
    return out.set_index("Date")


def compute_mi_per_feature(features: pd.DataFrame, oracle_df: pd.DataFrame) -> pd.DataFrame:
    feat_at_oracle_ts = features.reindex(oracle_df["ts"])
    target = oracle_df["best_target_flat"].to_numpy().astype(int)
    valid_target = target >= 0
    NON_FEAT = {"Open", "High", "Low", "Close", "Volume"}
    rows = []
    rng = np.random.default_rng(0)
    for col in feat_at_oracle_ts.columns:
        if col in NON_FEAT:
            continue
        x = feat_at_oracle_ts[col].to_numpy().astype(np.float64)
        mask = valid_target & np.isfinite(x)
        if mask.sum() < 100:
            rows.append({"feature": col, "n": int(mask.sum()), "mi": np.nan})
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)

    df_1d = load_1d()
    print(f"1D resampled: {len(df_1d):,} bars  range={df_1d.index[0].date()} .. {df_1d.index[-1].date()}")

    features = compute_features_1d(df_1d)
    print(f"V3 features computed on 1D: {features.shape}")

    # Oracle 策略指標 + MI per (D, split)
    metrics_rows = []
    mi_summaries = {}
    for D in D_VALUES:
        per_split = run_dp_per_split(df_1d, D)
        for split_name, df_out in per_split.items():
            valid = df_out["best_target_flat"] >= 0
            entry_dist = df_out.loc[valid, "best_target_flat"].value_counts(normalize=True).to_dict()
            n_valid = int(valid.sum())
            row = {
                "D": D, "split": split_name, "n_total": len(df_out), "n_valid": n_valid,
                "pct_short": entry_dist.get(SHORT, 0.0),
                "pct_flat":  entry_dist.get(FLAT, 0.0),
                "pct_long":  entry_dist.get(LONG, 0.0),
            }
            metrics_rows.append(row)
            print(f"D={D:2d} {split_name:5s}  n_valid={n_valid:>5d}  "
                  f"entry dist S/F/L = {row['pct_short']:.2f}/{row['pct_flat']:.2f}/{row['pct_long']:.2f}")

            if D == 20 and split_name == "valid":
                mi_df = compute_mi_per_feature(features, df_out[valid].reset_index(drop=True))
                mi_summaries["D20_valid"] = mi_df
                out_path = SIGNALS_DIR / f"BTCUSDT_1day_D{D}_{split_name}.parquet"
                df_out.to_parquet(out_path, index=False)
                print(f"  -> {out_path.name}")

    pd.DataFrame(metrics_rows).to_csv(OUT_DIR / "oracle_1d_strategy_metrics.tsv", sep="\t", index=False)

    if "D20_valid" in mi_summaries:
        mi_df = mi_summaries["D20_valid"]
        mi_df.to_csv(OUT_DIR / "features_mi_1d_D20_valid.tsv", sep="\t", index=False, float_format="%.5f")
        print("\n=== Top 15 features by MI vs 1D oracle best_target_flat (D=20, valid) ===")
        print(mi_df.head(15).to_string(index=False))
        best = mi_df["mi"].max(skipna=True)
        print(f"\nbest MI: {best:.4f}")
        print(f"Phase 1 1MIN MI baseline (RSI_100): 0.0135")
        print(f"lift vs 1MIN baseline: {best / 0.0135:.2f}×")
        if best >= 0.05:
            print("VERDICT: 1D oracle MI ≥ 0.05 — 1day campaign viable (path C)")
        elif best >= 0.025:
            print("VERDICT: borderline — small but real lift; Phase 2'(b) broadcast may suffice")
        else:
            print("VERDICT: lift insufficient — even 1D features can't reconstruct 1D oracle decisions")


if __name__ == "__main__":
    main()
