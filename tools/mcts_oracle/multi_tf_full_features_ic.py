"""Cross-TF IC analysis using full V3 processor output (~100 features).

Extends multi_tf_ic_analyzer.py (5 features) to test ALL V3 columns.
Per-TF: resample raw → V3 processor.process() → IC per feature × horizon × split.
Output: full TSV + per-TF top-K summary + cross-TF max |IC_test|.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from modules.params import Hyperparameters
from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"

TRAIN_END = pd.Timestamp("2020-09-09")
TEST_START = pd.Timestamp("2022-01-01")

TFS = [
    ("1min", "1min"),
    ("5min", "5min"),
    ("15min", "15min"),
    ("30min", "30min"),
    ("1hour", "1h"),
    ("3hour", "3h"),
    ("6hour", "6h"),
    ("12hour", "12h"),
    ("1day", "1D"),
    ("7day", "7D"),
    ("15day", "15D"),
]

HORIZONS = [1, 5, 30]
NON_FEATURE = {"Date", "Open", "High", "Low", "Close", "Volume"}


def build_hp() -> Hyperparameters:
    hp = Hyperparameters()
    hp.data.processor_version = "v3"
    hp.data.enable_data_volume = False
    hp.data.enable_data_augmentation = False
    hp.data.enable_hour_minute_features = False  # 高 TF 下無意義
    return hp


def load_raw() -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    return pd.DataFrame({
        "ts": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low":  arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    }).set_index("ts")


def resample(df: pd.DataFrame, tf_pandas: str) -> pd.DataFrame:
    if tf_pandas == "1min":
        return df
    return df.resample(tf_pandas).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()


def safe_ic(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 30:
        return np.nan
    if np.unique(x[mask]).size < 3 or np.unique(y[mask]).size < 3:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r, _ = spearmanr(x[mask], y[mask])
    return float(r) if r is not None and np.isfinite(r) else np.nan


def split_masks(idx: pd.DatetimeIndex) -> dict:
    return {
        "train": idx <= TRAIN_END,
        "valid": (idx > TRAIN_END) & (idx < TEST_START),
        "test":  idx >= TEST_START,
    }


def analyze_tf(tf_label: str, tf_pandas: str, df_raw: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
    rs = resample(df_raw, tf_pandas)
    if len(rs) < 150:  # below warmup + min sample
        return pd.DataFrame()
    rs_input = rs.reset_index().rename(columns={"ts": "Date"})

    processor = RealTimeDataProcessorV3(hp=hp)
    try:
        out = processor.process(rs_input)
    except Exception as e:
        print(f"  {tf_label} processor failed: {e}")
        return pd.DataFrame()

    out["Date"] = pd.to_datetime(out["Date"])
    out.set_index("Date", inplace=True)

    close = out["Close"].to_numpy()
    fwd = {h: pd.Series(close).shift(-h).to_numpy() / close - 1.0 for h in HORIZONS}

    feature_cols = [c for c in out.columns if c not in NON_FEATURE]
    splits = split_masks(out.index)

    rows = []
    for fname in feature_cols:
        x = out[fname].to_numpy()
        for h in HORIZONS:
            y = fwd[h]
            row = {
                "kline_freq": tf_label,
                "n_total": len(out),
                "feature": fname,
                "horizon_bars": h,
            }
            for sname, mask in splits.items():
                m = mask & np.isfinite(x) & np.isfinite(y)
                row[f"n_{sname}"] = int(m.sum())
                row[f"IC_{sname}"] = safe_ic(x[mask], y[mask])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_raw = load_raw()
    hp = build_hp()
    print(f"raw 1MIN: {len(df_raw):,} bars")

    parts = []
    for tf_label, tf_pandas in TFS:
        print(f"processing {tf_label} ...")
        out = analyze_tf(tf_label, tf_pandas, df_raw, hp)
        if out.empty:
            print(f"  {tf_label} SKIPPED (insufficient bars)")
            continue
        n_feat = out["feature"].nunique()
        max_abs = out["IC_test"].abs().max(skipna=True)
        n_total = int(out["n_total"].iloc[0])
        print(f"  {tf_label:8s}  features={n_feat}  n_total={n_total:>10,d}  max |IC_test|={max_abs:.4f}")
        parts.append(out)

    result = pd.concat(parts, ignore_index=True)
    out_path = OUT_DIR / "multi_tf_ic_v3_full_features.tsv"
    result.to_csv(out_path, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out_path}  ({len(result)} rows)")

    print("\n=== Per-TF max |IC_test| ===")
    summary = (result.assign(absT=result["IC_test"].abs(), absV=result["IC_valid"].abs())
               .groupby("kline_freq", sort=False)
               .agg(n_total=("n_total", "first"),
                    n_features=("feature", "nunique"),
                    max_abs_IC_test=("absT", "max"),
                    max_abs_IC_valid=("absV", "max")))
    print(summary.to_string())

    print("\n=== Top 5 features per TF by |IC_test| ===")
    for tf_label, _ in TFS:
        sub = result[result["kline_freq"] == tf_label].copy()
        if sub.empty:
            continue
        sub["absT"] = sub["IC_test"].abs()
        top = sub.nlargest(5, "absT")[["feature", "horizon_bars", "IC_train", "IC_valid", "IC_test"]]
        print(f"\n--- {tf_label} ---")
        print(top.to_string(index=False))


if __name__ == "__main__":
    main()
