"""4H Oracle DP + features-MI validation.

Resample raw 1MIN → 4H, run DP solver for multiple lookahead D, then compute
MI between best_target_flat and all V3 features on the 4H timeframe.

Purpose (OQ-29 / phase3_decision.md path B gate): locate 4H oracle features-MI
relative to 1MIN (0.0135 @ D60, L-MO01) and 1D (0.047 @ D20, L-MO07). 4H is the
sweet spot candidate — more samples than 1D (n_train ~1100) while plausibly higher
MI than 1MIN. Decides whether path B starts at 4H or 1D.

Pure offline; no RL. Mirrors oracle_analyzer_1d.py exactly except TF + D grid.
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

# 對齊 databackground / 1D analyzer 的 split 邊界
TRAIN_END = pd.Timestamp("2020-09-09")
TEST_START = pd.Timestamp("2022-01-01")

# 4H bars：D 為 bar 數（D×4h 視野）。{30,60,120} ≈ 5/10/20 天前視。
D_VALUES = [30, 60, 120]
MI_D = [30, 60]  # 在這些 D 的 valid split 上算 MI


def load_4h() -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    df = pd.DataFrame({
        "ts": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low":  arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    }).set_index("ts")
    rs = df.resample("4h").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    return rs


def run_dp_per_split(df_4h: pd.DataFrame, lookahead_D: int) -> dict:
    splits = {
        "train": df_4h.index <= TRAIN_END,
        "valid": (df_4h.index > TRAIN_END) & (df_4h.index < TEST_START),
        "test":  df_4h.index >= TEST_START,
    }
    results = {}
    for name, mask in splits.items():
        sub = df_4h.loc[mask]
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


def compute_features_4h(df_4h: pd.DataFrame) -> pd.DataFrame:
    hp = Hyperparameters()
    hp.data.processor_version = "v3"
    hp.data.enable_data_volume = False
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    proc = RealTimeDataProcessorV3(hp=hp)
    in_df = df_4h.reset_index().rename(columns={"ts": "Date"})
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

    df_4h = load_4h()
    print(f"4H resampled: {len(df_4h):,} bars  range={df_4h.index[0].date()} .. {df_4h.index[-1].date()}")

    features = compute_features_4h(df_4h)
    print(f"V3 features computed on 4H: {features.shape}")

    metrics_rows = []
    mi_summaries = {}
    for D in D_VALUES:
        per_split = run_dp_per_split(df_4h, D)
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
            print(f"D={D:3d} {split_name:5s}  n_valid={n_valid:>6d}  "
                  f"entry S/F/L = {row['pct_short']:.2f}/{row['pct_flat']:.2f}/{row['pct_long']:.2f}")

            if D in MI_D and split_name == "valid":
                mi_df = compute_mi_per_feature(features, df_out[valid].reset_index(drop=True))
                mi_summaries[f"D{D}_valid"] = mi_df
                out_path = SIGNALS_DIR / f"BTCUSDT_4h_D{D}_{split_name}.parquet"
                df_out.to_parquet(out_path, index=False)
                print(f"  -> saved {out_path.name}")

    pd.DataFrame(metrics_rows).to_csv(OUT_DIR / "oracle_4h_strategy_metrics.tsv", sep="\t", index=False)

    print("\n================ 4H oracle features-MI ================")
    print("reference: 1MIN best MI = 0.0135 (D60, L-MO01) | 1D best MI = 0.0466 (D20, L-MO07)")
    for key, mi_df in mi_summaries.items():
        mi_df.to_csv(OUT_DIR / f"features_mi_4h_{key}.tsv", sep="\t", index=False, float_format="%.5f")
        best = mi_df["mi"].max(skipna=True)
        n = int(mi_df["n"].iloc[0]) if len(mi_df) else 0
        print(f"\n--- {key}  (n_valid≈{n}) best single MI = {best:.5f} ---")
        print(mi_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
