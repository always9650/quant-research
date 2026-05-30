"""Full-scale Phase 1 DP: D × split = 12 parquet outputs."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from tools.mcts_oracle.dp_solver import solve_dp, SHORT, FLAT, LONG

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"

D_VALUES = [30, 60, 120, 240]


def load_splits() -> dict:
    arr = np.load(DATA_PATH, allow_pickle=True)
    dates = arr[:, 0]
    close = arr[:, 4].astype(np.float64)
    n = len(arr)
    train_full_end = int(np.searchsorted(dates, pd.Timestamp("2022-01-01")))
    train_end = int(train_full_end * 0.7)
    return {
        "train": (np.arange(0, train_end), dates[:train_end], close[:train_end]),
        "valid": (np.arange(train_end, train_full_end), dates[train_end:train_full_end], close[train_end:train_full_end]),
        "test":  (np.arange(train_full_end, n), dates[train_full_end:], close[train_full_end:]),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    for name, (idx, _, close) in splits.items():
        print(f"split={name}  n={len(close)}")

    t_total = time.perf_counter()
    for D in D_VALUES:
        for split_name, (bar_idx, ts, close) in splits.items():
            out_path = OUT_DIR / f"BTCUSDT_1min_D{D}_{split_name}.parquet"
            if out_path.exists():
                print(f"skip  D={D:3d}  split={split_name:6s}  exists")
                continue
            t0 = time.perf_counter()
            out = solve_dp(close, lookahead_D=D)
            dt = time.perf_counter() - t0
            df = pd.DataFrame({
                "bar_idx": bar_idx,
                "ts": ts,
                "close": close,
                "V_short": out["V"][:, SHORT],
                "V_flat":  out["V"][:, FLAT],
                "V_long":  out["V"][:, LONG],
                "best_target_short": out["best_target"][:, SHORT],
                "best_target_flat":  out["best_target"][:, FLAT],
                "best_target_long":  out["best_target"][:, LONG],
                "certainty_short": out["certainty"][:, SHORT],
                "certainty_flat":  out["certainty"][:, FLAT],
                "certainty_long":  out["certainty"][:, LONG],
            })
            df.to_parquet(out_path, index=False)
            print(f"done  D={D:3d}  split={split_name:6s}  n={len(close):>8d}  {dt:6.1f}s  -> {out_path.name}")
    print(f"\ntotal wall-clock: {time.perf_counter() - t_total:.1f}s")


if __name__ == "__main__":
    main()
