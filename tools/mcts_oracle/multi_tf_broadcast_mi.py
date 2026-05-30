"""Phase 2'(b) minimum-viable broadcast MI test.

Compute selected strong features at 1D / 12H / 6H source TFs, shift(1) to
avoid lookahead, forward-fill back to 1MIN, then compute MI against the
Phase 1 1MIN oracle best_target_flat (D=60 valid).

Go threshold: any single broadcast feature MI ≥ 0.05 vs 1MIN baseline 0.0135.
If pass, proceed to full processor integration in worktree.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from modules.params import Hyperparameters
from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
SIGNALS_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"

BROADCAST_SPECS = [
    ("1D", "Open_Position_vH100"),
    ("1D", "Autocorr_HLC3_State_50"),
    ("1D", "BB_Position_HLC3_20"),
    ("1D", "BB_Width_HLC3_20"),
    ("1D", "Regime_VolHigh_20"),
    ("1D", "Skew_State_20"),
    ("1D", "MS_Range_1440"),
    ("12h", "MS_Range_240"),
    ("12h", "BB_Width_50"),
    ("6h", "Hurst_100"),
    ("6h", "Skew_HLC3_State_100"),
]


def load_raw() -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    return pd.DataFrame({
        "ts": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low":  arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    }).set_index("ts")


def compute_features_at_tf(df_1min: pd.DataFrame, tf_pandas: str) -> pd.DataFrame:
    rs = df_1min.resample(tf_pandas).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    hp = Hyperparameters()
    hp.data.processor_version = "v3"
    hp.data.enable_data_volume = False
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False
    proc = RealTimeDataProcessorV3(hp=hp)
    in_df = rs.reset_index().rename(columns={"ts": "Date"})
    out = proc.process(in_df)
    out["Date"] = pd.to_datetime(out["Date"])
    return out.set_index("Date")


def broadcast_to_1min(feat_at_tf: pd.Series, ts_1min: pd.DatetimeIndex) -> pd.Series:
    # shift(1) to ensure bar t sees only the LAST COMPLETED higher-TF bar
    shifted = feat_at_tf.shift(1)
    return shifted.reindex(ts_1min, method="ffill")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_1min = load_raw()
    print(f"raw 1MIN: {len(df_1min):,} bars")

    parq = SIGNALS_DIR / "BTCUSDT_1min_D60_valid.parquet"
    oracle = pd.read_parquet(parq)
    valid_mask = oracle["best_target_flat"] >= 0
    oracle_v = oracle.loc[valid_mask].copy()
    oracle_ts = pd.to_datetime(oracle_v["ts"])
    target = oracle_v["best_target_flat"].to_numpy().astype(int)
    print(f"oracle valid bars: {len(oracle_v):,}")

    feature_cache = {}
    rows = []
    rng = np.random.default_rng(0)

    for source_tf, feat_name in BROADCAST_SPECS:
        if source_tf not in feature_cache:
            print(f"computing V3 at {source_tf} ...")
            feature_cache[source_tf] = compute_features_at_tf(df_1min, source_tf)

        feats_at_tf = feature_cache[source_tf]
        if feat_name not in feats_at_tf.columns:
            print(f"  WARN: {feat_name} missing in {source_tf} cache")
            rows.append({"broadcast": f"{feat_name}_{source_tf}", "n": 0, "mi": np.nan, "missing": True})
            continue

        broadcast_series = broadcast_to_1min(feats_at_tf[feat_name], df_1min.index)
        x = broadcast_series.reindex(oracle_ts).to_numpy().astype(np.float64)
        mask = np.isfinite(x)
        if mask.sum() < 1000:
            rows.append({"broadcast": f"{feat_name}_{source_tf}", "n": int(mask.sum()),
                         "mi": np.nan, "missing": False})
            continue

        x_use = x[mask].reshape(-1, 1)
        y_use = target[mask]
        n_sub = min(50_000, len(x_use))
        sel = rng.choice(len(x_use), n_sub, replace=False)
        mi = float(mutual_info_classif(x_use[sel], y_use[sel], random_state=0)[0])
        rows.append({"broadcast": f"{feat_name}_{source_tf}", "n": int(mask.sum()),
                     "mi": mi, "missing": False})
        print(f"  {feat_name}_{source_tf}  MI={mi:.4f}")

    df_out = pd.DataFrame(rows).sort_values("mi", ascending=False)
    out_path = OUT_DIR / "broadcast_mi_D60_valid.tsv"
    df_out.to_csv(out_path, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out_path}")

    print("\n=== Results ranked by MI ===")
    print(df_out.to_string(index=False))

    best = df_out["mi"].max(skipna=True)
    baseline = 0.0135
    print(f"\nbest broadcast MI: {best:.4f}")
    print(f"1MIN baseline (RSI_100 from Phase 1): {baseline:.4f}")
    print(f"lift: {best / baseline:.2f}×")
    print(f"Go threshold: 0.0500")
    if best >= 0.05:
        print("VERDICT: PASS — broadcast viable; proceed to worktree for full processor integration")
    elif best >= 0.025:
        print("VERDICT: borderline — small lift; multi-feature ensemble MI test next")
    else:
        print("VERDICT: FAIL — broadcast insufficient; pivot to Phase 2'(c) external data")


if __name__ == "__main__":
    main()
