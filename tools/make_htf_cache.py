"""High-TF cache generator (mcts_oracle path B).

Resample raw 1MIN OHLC → target kline_freq → run the configured processor →
save a training cache in the exact format `modules/load_data._load_from_npy` expects:
  Datas/{SYMBOL}_{freq}_{suffix}.npy   (Date as int64 epoch-seconds, then OHLC + features)
  Datas/{SYMBOL}_{freq}_{suffix}.txt   (one column name per line)

Why a dedicated generator (not process2npy): process2npy's load_stocks(force_raw=True)
expects a raw cache already AT the target freq; raw on disk is 1MIN only. This script
does the 1MIN→target resample first, then reuses the identical process()+save format.

hp is built via the SAME parse_args(--config) path as main.py, so the processor config
(num_columns) is guaranteed identical to training — avoiding the v3_mtf-style dim mismatch.

Usage:
  PYTHONPATH=. uv run python tools/make_htf_cache.py --config configs/btcusdt_4h_v3.yaml
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"

# kline_freq label → pandas resample freq
_FREQ_MAP = {
    "5MIN": "5min", "15MIN": "15min", "1HOUR": "1h",
    "4HOUR": "4h", "1DAY": "1D", "1WEEK": "1W",
}


def _build_hp_from_config(config_path: str):
    from modules.arg_parser import parse_args
    from modules.params import Hyperparameters

    saved = sys.argv
    sys.argv = ["make_htf_cache", "--config", config_path]
    try:
        args = parse_args()
    finally:
        sys.argv = saved
    return Hyperparameters.from_args(args)


def _resample_1min_to(freq_label: str) -> pd.DataFrame:
    pdfreq = _FREQ_MAP.get(freq_label)
    if pdfreq is None:
        raise ValueError(f"unsupported kline_freq for resample: {freq_label}")
    arr = np.load(RAW_NPY, allow_pickle=True)
    df = pd.DataFrame({
        "Date": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low":  arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    }).set_index("Date")
    rs = df.resample(pdfreq).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna().reset_index()
    return rs


def _build_processor(hp):
    from modules.processors.realtime_dataprocessor import RealTimeDataProcessor
    from modules.processors.realtime_dataprocessor_v2 import RealTimeDataProcessorV2
    from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3

    pv = getattr(hp.data, "processor_version", "v1")
    if pv == "v3":
        return RealTimeDataProcessorV3(hp), "_v3"
    if pv == "v2":
        return RealTimeDataProcessorV2(hp), "_v2"
    return RealTimeDataProcessor(hp), ""


def main():
    if "--config" not in sys.argv:
        raise SystemExit("usage: make_htf_cache.py --config <yaml>")
    config_path = sys.argv[sys.argv.index("--config") + 1]

    hp = _build_hp_from_config(config_path)
    freq = hp.data.kline_freq
    symbols = hp.data.symbols
    processor, suffix = _build_processor(hp)

    print(f"config={config_path}  freq={freq}  processor={type(processor).__name__}{suffix}")
    rs = _resample_1min_to(freq)
    print(f"resampled 1MIN → {freq}: {len(rs):,} bars  {rs['Date'].iloc[0]} .. {rs['Date'].iloc[-1]}")

    out_dir = REPO_ROOT / "Datas"
    for symbol in symbols:
        out_df = processor.process(rs.copy())
        out_df["Date"] = out_df["Date"].astype(np.int64) // 10**9  # epoch seconds (load_data 以 unit='s' 還原)
        stem = f"{symbol.upper()}_{freq.lower()}{suffix}"

        txt_path = out_dir / f"{stem}.txt"
        with open(txt_path, "w") as f:
            for col in out_df.columns:
                f.write(f"{col}\n")
        npy_path = out_dir / f"{stem}.npy"
        np.save(npy_path, out_df.to_numpy())
        print(f"  {symbol}: {npy_path.name}  shape={out_df.shape}  (feature cols={out_df.shape[1]-5})")
        print(f"           {txt_path.name}  ({len(out_df.columns)} columns)")

    print("done.")


if __name__ == "__main__":
    main()
