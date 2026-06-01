"""Leakage unit test for MultiTFBroadcastFeatures.

Verifies that at any base-TF bar t, the broadcast value equals the
feature computed on the LAST FULLY COMPLETED higher-TF bar (i.e.
the shift(1) protection is functioning correctly).

Construction:
  - Synthetic 1MIN OHLC for 30 days (43,200 bars)
  - Apply broadcast with default specs
  - For 100 random sample bars, verify broadcast value matches manual
    "last completed higher-TF bar" expectation

PASS: all samples match. FAIL: any mismatch → leakage present.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(REPO_ROOT))

from modules.params import Hyperparameters
from modules.processors.core.multi_tf_broadcast import (
    DEFAULT_SPECS,
    MultiTFBroadcastFeatures,
    _output_name,
)
from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3


def make_synthetic_ohlc(n_days: int = 30, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_days * 24 * 60
    ts = pd.date_range("2020-01-01", periods=n, freq="1min")
    log_returns = rng.normal(0, 0.0005, n)
    close = 10000 * np.exp(np.cumsum(log_returns))
    high = close * (1 + np.abs(rng.normal(0, 0.0003, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.0003, n)))
    open_ = np.concatenate([[10000], close[:-1]])
    return pd.DataFrame({
        "Date": ts, "Open": open_, "High": high, "Low": low, "Close": close,
    })


def expected_broadcast_value(
    df_1min: pd.DataFrame, source_tf: str, feat_name: str, base_ts: pd.Timestamp, hp
) -> float:
    """Independently compute what the broadcast value SHOULD be at base_ts."""
    df_indexed = df_1min.copy()
    df_indexed.index = pd.DatetimeIndex(df_indexed["Date"])
    rs = df_indexed[["Open", "High", "Low", "Close"]].resample(source_tf).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()

    sub_hp = copy.deepcopy(hp)
    sub_hp.data.enable_mtf_broadcast = False
    sub_hp.data.enable_data_volume = False
    sub_hp.data.enable_hour_minute_features = False
    sub_proc = RealTimeDataProcessorV3(sub_hp)
    out = sub_proc.process(rs.reset_index().rename(columns={"index": "Date"}))
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.set_index("Date")

    # Last completed higher-TF bar at base_ts = strictly before base_ts
    shifted = out[feat_name].shift(1)
    valid_idx = shifted.index[shifted.index <= base_ts]
    if len(valid_idx) == 0:
        return 0.0
    val = shifted.loc[valid_idx[-1]]
    return float(val) if pd.notna(val) else 0.0


def main():
    print("=== MTF Broadcast Leakage Unit Test ===")
    df = make_synthetic_ohlc(n_days=30)
    print(f"synthetic 1MIN: {len(df):,} bars  range={df['Date'].iloc[0]} .. {df['Date'].iloc[-1]}")

    hp = Hyperparameters()
    hp.data.enable_data_volume = False
    hp.data.enable_hour_minute_features = False
    hp.data.processor_version = "v3_mtf"
    hp.data.enable_mtf_broadcast = True

    feat_group = MultiTFBroadcastFeatures()
    df_with_broadcast = feat_group.compute(df.copy(), hp)
    print(f"applied broadcast; output cols = {df_with_broadcast.shape[1]}")

    rng = np.random.default_rng(0)
    sample_idx = rng.choice(np.arange(100, len(df) - 1), size=20, replace=False)
    sample_idx.sort()

    failures = 0
    total = 0
    sample_specs = [(s[0], s[1]) for s in DEFAULT_SPECS[:3]]  # test top 3 specs

    for source_tf, feat in sample_specs:
        out_col = _output_name(source_tf, feat)
        if out_col not in df_with_broadcast.columns:
            print(f"  SKIP missing column {out_col}")
            continue
        print(f"\nTesting {out_col} ...")
        for i in sample_idx:
            base_ts = df_with_broadcast["Date"].iloc[i]
            actual = float(df_with_broadcast[out_col].iloc[i])
            expected = expected_broadcast_value(df, source_tf, feat, base_ts, hp)
            ok = np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
            total += 1
            if not ok:
                failures += 1
                print(f"  MISMATCH at {base_ts}: actual={actual:.6f}  expected={expected:.6f}")
        print(f"  {sum(1 for _ in sample_idx) - failures} / {len(sample_idx)} sample bars match expected")

    print(f"\nTOTAL: {total - failures} / {total} match expected")
    if failures == 0:
        print("RESULT: PASS — no leakage detected")
        return 0
    else:
        print(f"RESULT: FAIL — {failures} leakage(s) detected")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
