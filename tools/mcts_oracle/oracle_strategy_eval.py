"""Oracle 策略指標：CAGR / Sharpe / MaxDD per (D, split)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SIGNALS_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"

LEVERAGE = 50.0
POSITION_RATIO = 0.85
COST_PER_SIDE = 0.0007
EXPOSURE = LEVERAGE * POSITION_RATIO
COST_PER_LEG = COST_PER_SIDE * EXPOSURE

LEGS_TABLE = np.array([
    [0, 1, 2],
    [1, 0, 1],
    [2, 1, 0],
], dtype=np.int8)
POS_SIGN = np.array([-1.0, 0.0, +1.0])

BARS_PER_YEAR = 60 * 24 * 365
BARS_PER_DAY = 60 * 24


def simulate_oracle(df: pd.DataFrame) -> dict:
    n = len(df)
    close = df["close"].to_numpy(dtype=np.float64)
    bt_short = df["best_target_short"].to_numpy()
    bt_flat = df["best_target_flat"].to_numpy()
    bt_long = df["best_target_long"].to_numpy()
    best_target_by_curr = np.stack([bt_short, bt_flat, bt_long], axis=1)  # (N, 3)

    r = np.empty(n, dtype=np.float64)
    r[:-1] = (close[1:] - close[:-1]) / close[:-1]
    r[-1] = 0.0

    valid = bt_flat >= 0
    valid_idx = np.flatnonzero(valid)
    if len(valid_idx) == 0:
        return {"n_bars": 0, "n_trades": 0, "final_equity_mult": np.nan,
                "cagr": np.nan, "sharpe": np.nan, "max_dd": np.nan}

    # Track log-equity to avoid float64 overflow (oracle compounding is astronomic
    # without liquidation modeling). All metrics computed in log space.
    pos = 1  # FLAT
    log_equity_path = np.empty(len(valid_idx), dtype=np.float64)
    log_equity = 0.0
    trades = 0
    for i, t in enumerate(valid_idx):
        target = int(best_target_by_curr[t, pos])
        if target < 0:
            target = pos
        legs = int(LEGS_TABLE[pos, target])
        cost = legs * COST_PER_LEG
        if legs > 0:
            trades += 1
        held_sign = POS_SIGN[target]
        step_return = held_sign * EXPOSURE * r[t] - cost
        if step_return <= -1.0:
            log_equity = -np.inf
        else:
            log_equity += np.log1p(step_return)
        log_equity_path[i] = log_equity
        pos = target

    n_bars = len(valid_idx)
    final_log = log_equity_path[-1]
    final_log10 = final_log / np.log(10)

    if not np.isfinite(final_log):
        cagr = -1.0
    else:
        log_cagr = final_log * BARS_PER_YEAR / n_bars
        cagr = float(np.expm1(min(log_cagr, 50)))  # cap to avoid overflow in report

    daily_idx = np.arange(0, n_bars, BARS_PER_DAY)
    daily_log_equity = log_equity_path[daily_idx]
    if len(daily_log_equity) > 1 and np.isfinite(daily_log_equity).all():
        daily_log_ret = np.diff(daily_log_equity)
        if daily_log_ret.std() > 0:
            sharpe = float(daily_log_ret.mean() / daily_log_ret.std() * np.sqrt(365))
        else:
            sharpe = np.nan
    else:
        sharpe = np.nan

    running_max = np.maximum.accumulate(log_equity_path)
    log_dd = log_equity_path - running_max
    max_dd = float(np.expm1(log_dd.min())) if np.isfinite(log_dd.min()) else np.nan

    return {"n_bars": n_bars, "n_trades": trades,
            "final_log10_equity": float(final_log10),
            "cagr": cagr,
            "sharpe": sharpe,
            "max_dd": max_dd}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for D in [30, 60, 120, 240]:
        for split in ["train", "valid", "test"]:
            path = SIGNALS_DIR / f"BTCUSDT_1min_D{D}_{split}.parquet"
            if not path.exists():
                continue
            df = pd.read_parquet(path)
            m = simulate_oracle(df)
            m["D"] = D
            m["split"] = split
            rows.append(m)
            print(f"D={D:3d} {split:6s}  trades={m['n_trades']:>7d}  "
                  f"log10_eq={m['final_log10_equity']:+8.2f}  "
                  f"CAGR={m['cagr']:+.3e}  Sharpe={m['sharpe']:+.2f}  MaxDD={m['max_dd']:+.3f}")

    out = pd.DataFrame(rows, columns=["D", "split", "n_bars", "n_trades",
                                       "final_log10_equity", "cagr", "sharpe", "max_dd"])
    out_path = OUT_DIR / "oracle_strategy_metrics.tsv"
    out.to_csv(out_path, sep="\t", index=False)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
