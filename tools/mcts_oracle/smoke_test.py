"""Phase 1 smoke test: DP on last 10k bars of train split, D=30.

Sanity checks:
  - V*[t=last, FLAT] should be ~0 (no position, no forced-close cost)
  - V*[t=last, LONG/SHORT] should be ~-cost_per_leg (forced FLAT)
  - V*[bar with insufficient lookahead] = NaN
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from tools.mcts_oracle.dp_solver import solve_dp, SHORT, FLAT, LONG


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
OUT_PATH = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "smoke_test_output.parquet"


def load_train_tail(n_tail: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.load(DATA_PATH, allow_pickle=True)
    dates = arr[:, 0]
    close = arr[:, 4].astype(np.float64)
    # databackground: train_end_date = 2022-01-01; train = first 70% of train_full
    train_full_end = np.searchsorted(dates, pd.Timestamp("2022-01-01"))
    train_end = int(train_full_end * 0.7)
    start = train_end - n_tail
    return (
        np.arange(start, train_end, dtype=np.int64),
        dates[start:train_end],
        close[start:train_end],
    )


def main():
    n_tail = 10_000
    lookahead_D = 30

    bar_idx, dates, close = load_train_tail(n_tail)
    print(f"loaded {len(close)} bars  range={dates[0]} .. {dates[-1]}")
    print(f"close range: {close.min():.2f} .. {close.max():.2f}")

    t0 = time.perf_counter()
    out = solve_dp(close, lookahead_D=lookahead_D)
    elapsed = time.perf_counter() - t0
    print(f"DP runtime: {elapsed:.3f}s for N={len(close)}, D={lookahead_D}")

    V = out["V"]
    best = out["best_target"]
    cert = out["certainty"]

    valid = ~np.isnan(V[:, FLAT])
    print(f"\nvalid bars (with lookahead): {valid.sum()} / {len(close)}")
    print(f"V*[FLAT]   mean={np.nanmean(V[:, FLAT]):+.6f}  std={np.nanstd(V[:, FLAT]):.6f}")
    print(f"V*[LONG]   mean={np.nanmean(V[:, LONG]):+.6f}  std={np.nanstd(V[:, LONG]):.6f}")
    print(f"V*[SHORT]  mean={np.nanmean(V[:, SHORT]):+.6f}  std={np.nanstd(V[:, SHORT]):.6f}")

    print("\nentry decision dist (current=FLAT):")
    from_flat = best[valid, FLAT]
    for label, val in [("SHORT", SHORT), ("FLAT", FLAT), ("LONG", LONG)]:
        cnt = int((from_flat == val).sum())
        print(f"  {label}: {cnt} ({100 * cnt / len(from_flat):.2f}%)")

    # boundary sanity: last valid bar's V should be close to forced-close cost
    last_valid = np.flatnonzero(valid)[-1]
    cost_per_leg = 0.0007 * 50.0 * 0.85
    print(f"\nlast valid bar idx={last_valid}")
    print(f"  V*[FLAT]={V[last_valid, FLAT]:+.6f}  (expect roughly D-step optimal return from FLAT)")
    print(f"  cost_per_leg = {cost_per_leg:.6f}")

    df = pd.DataFrame({
        "bar_idx": bar_idx,
        "ts": dates,
        "close": close,
        "V_short": V[:, SHORT],
        "V_flat": V[:, FLAT],
        "V_long": V[:, LONG],
        "best_target_flat": best[:, FLAT],
        "certainty_flat": cert[:, FLAT],
    })
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH} ({len(df)} rows)")

    n_full = 1_604_629
    extrapolated = elapsed * (n_full / len(close)) * (240 / lookahead_D)
    print(f"\nextrapolated runtime for full train (N={n_full}, D=240): ~{extrapolated:.1f}s")


if __name__ == "__main__":
    main()
