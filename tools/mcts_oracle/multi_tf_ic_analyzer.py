"""Cross-timeframe IC analysis — resample 1MIN raw to N target TFs,
compute features × horizon × split IC, output comparison table.

Goal: test whether the information ceiling at 1MIN (max |IC| ≈ 0.058) is a
1MIN-specific noise artifact that lifts at coarser sampling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
    ("1month", "30D"),
    ("6month", "180D"),
]

FEATURES = ["RSI_20", "RSI_50", "RSI_100", "BB_Position_100", "Regime_Trend_100"]
HORIZONS = [1, 5, 30]


def load_raw() -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    df = pd.DataFrame({
        "ts": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low":  arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    }).set_index("ts")
    return df


def resample(df: pd.DataFrame, tf_pandas: str) -> pd.DataFrame:
    if tf_pandas == "1min":
        return df
    rs = df.resample(tf_pandas).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    return rs


def compute_rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    ag = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    al = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = ag / (al + 1e-12)
    return (1 - 1 / (1 + rs))  # normalized [0, 1]


def compute_features(rs: pd.DataFrame) -> pd.DataFrame:
    c = rs["Close"]
    out = pd.DataFrame(index=rs.index)
    for w in (20, 50, 100):
        out[f"RSI_{w}"] = compute_rsi(c, w)
    ma100 = c.rolling(100, min_periods=100).mean()
    std100 = c.rolling(100, min_periods=100).std()
    out["BB_Position_100"] = ((c - ma100) / (2 * std100 + 1e-12)).clip(-1, 1)
    out["Regime_Trend_100"] = (c - ma100) / ma100
    return out


def compute_forward_returns(close: pd.Series, horizons: Iterable[int]) -> pd.DataFrame:
    out = pd.DataFrame(index=close.index)
    for h in horizons:
        out[f"fwd_{h}"] = close.shift(-h) / close - 1.0
    return out


def split_dates(idx: pd.DatetimeIndex) -> dict:
    return {
        "train": idx <= TRAIN_END,
        "valid": (idx > TRAIN_END) & (idx < TEST_START),
        "test":  idx >= TEST_START,
    }


def safe_ic(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 30:
        return np.nan
    if np.unique(x[mask]).size < 3 or np.unique(y[mask]).size < 3:
        return np.nan
    r, _ = spearmanr(x[mask], y[mask])
    return float(r) if r is not None else np.nan


def analyze_one_tf(tf_label: str, tf_pandas: str, df_raw: pd.DataFrame) -> pd.DataFrame:
    rs = resample(df_raw, tf_pandas)
    feats = compute_features(rs)
    fwd = compute_forward_returns(rs["Close"], HORIZONS)
    n_total = len(rs)
    splits = split_dates(rs.index)
    rows = []
    for fname in FEATURES:
        x = feats[fname].to_numpy()
        for h in HORIZONS:
            y = fwd[f"fwd_{h}"].to_numpy()
            row = {
                "kline_freq": tf_label,
                "n_total": n_total,
                "feature": fname,
                "horizon_bars": h,
                "horizon_time": _time_label(tf_label, h),
            }
            for sname, mask in splits.items():
                row[f"n_{sname}"] = int(mask.sum())
                row[f"IC_{sname}"] = safe_ic(x[mask], y[mask])
            rows.append(row)
    return pd.DataFrame(rows)


TF_MINUTES = {"1min": 1, "5min": 5, "15min": 15, "30min": 30, "1hour": 60,
              "3hour": 180, "6hour": 360, "12hour": 720, "1day": 1440,
              "7day": 10080, "15day": 21600, "1month": 43200, "6month": 259200}


def _time_label(tf_label: str, h_bars: int) -> str:
    mins = TF_MINUTES[tf_label] * h_bars
    if mins < 60: return f"{mins}min"
    if mins < 1440: return f"{mins // 60}h"
    if mins < 10080: return f"{mins // 1440}D"
    if mins < 43200: return f"{mins // 10080}W"
    return f"{mins // 43200}month"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    print(f"raw 1MIN: {len(df):,} bars  range={df.index[0]} .. {df.index[-1]}")

    all_rows = []
    for tf_label, tf_pandas in TFS:
        out = analyze_one_tf(tf_label, tf_pandas, df)
        all_rows.append(out)
        # peek summary
        max_abs_test = out["IC_test"].abs().max(skipna=True)
        print(f"{tf_label:8s}  n_total={out['n_total'].iloc[0]:>10,d}  max |IC_test|={max_abs_test:.4f}")

    result = pd.concat(all_rows, ignore_index=True)
    out_path = OUT_DIR / "multi_tf_ic_v2_features.tsv"
    result.to_csv(out_path, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {out_path}")

    # summary tables
    print("\n=== Per-TF max |IC_test| (across feature × horizon) ===")
    pivot_max = (result.assign(abs_test=result["IC_test"].abs())
                 .groupby("kline_freq", sort=False)["abs_test"].max()
                 .rename("max_|IC_test|").to_frame())
    pivot_max["max_|IC_valid|"] = (result.assign(abs_v=result["IC_valid"].abs())
                                   .groupby("kline_freq", sort=False)["abs_v"].max())
    pivot_max["n_total"] = result.groupby("kline_freq", sort=False)["n_total"].first()
    print(pivot_max.to_string())

    print("\n=== RSI_100 specifically (cross-TF) ===")
    rsi100 = result[result["feature"] == "RSI_100"].copy()
    print(rsi100[["kline_freq", "horizon_bars", "horizon_time",
                  "n_test", "IC_train", "IC_valid", "IC_test"]].to_string(index=False))


if __name__ == "__main__":
    main()
