"""Phase 2'(c) MVP — Funding rate IC + oracle MI analyzer.

Tests whether broadcast funding rate features lift IC/MI above the OHLC-only
ceiling (Phase 2'(b) MVP best MI 0.038).

Derived features:
  - funding_rate_curr            : most recent settled funding rate
  - funding_rate_pct_rank_30d    : 30-day rolling percentile
  - funding_rate_z_30d           : 30-day rolling z-score
  - funding_rate_cumsum_24h      : past 24h sum (3 settlements)
  - time_to_next_funding_min     : minutes to next 00/08/16 UTC settlement

All broadcast to 1MIN timeline via shift(1) + ffill (no leakage).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
FUNDING_PARQ = REPO_ROOT / "Datas" / "external" / "BTCUSDT_funding_rate.parquet"
SIGNALS_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"

TRAIN_END = pd.Timestamp("2020-09-09")
TEST_START = pd.Timestamp("2022-01-01")


def safe_ic(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 100:
        return np.nan
    if np.unique(x[mask]).size < 3:
        return np.nan
    r, _ = spearmanr(x[mask], y[mask])
    return float(r) if r is not None and np.isfinite(r) else np.nan


def build_funding_features(fr: pd.DataFrame) -> pd.DataFrame:
    """fr has columns funding_time (tz=UTC), funding_rate.
    Output indexed by funding_time, columns of derived features at 8h granularity.
    """
    fr = fr.copy().sort_values("funding_time")
    fr.index = pd.DatetimeIndex(fr["funding_time"])
    out = pd.DataFrame(index=fr.index)
    out["funding_rate"] = fr["funding_rate"]
    # 30-day rolling: 30d × 3 settlements/day = 90 bars
    out["funding_rate_pct_rank_30d"] = fr["funding_rate"].rolling(90, min_periods=30).rank(pct=True)
    mu = fr["funding_rate"].rolling(90, min_periods=30).mean()
    sd = fr["funding_rate"].rolling(90, min_periods=30).std()
    out["funding_rate_z_30d"] = (fr["funding_rate"] - mu) / (sd + 1e-12)
    out["funding_rate_cumsum_24h"] = fr["funding_rate"].rolling(3, min_periods=1).sum()
    return out


def broadcast_to_1min(fr_features: pd.DataFrame, ts_1min: pd.DatetimeIndex) -> pd.DataFrame:
    """shift(1) then ffill to 1MIN timeline. Adds time_to_next_funding_min."""
    # tz alignment: fr is UTC; ts_1min is naive (assumed UTC). Convert fr to naive.
    fr_naive = fr_features.copy()
    fr_naive.index = fr_naive.index.tz_localize(None)
    shifted = fr_naive.shift(1)  # bar t sees only the LAST COMPLETED 8h funding settlement
    out = shifted.reindex(ts_1min, method="ffill")
    # time to next funding (always relative to bar t, no leakage)
    hours = ts_1min.hour
    minutes = ts_1min.minute
    cur_min = hours * 60 + minutes
    # settlements at 00:00, 08:00, 16:00 UTC = minute 0, 480, 960
    settle_mins = np.array([0, 480, 960, 1440], dtype=np.int64)
    # next settlement minute >= cur_min
    cur_min_arr = cur_min.to_numpy()
    next_idx = np.searchsorted(settle_mins, cur_min_arr, side="right")
    next_min = settle_mins[next_idx]
    out["time_to_next_funding_min"] = next_min - cur_min_arr
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("loading raw OHLC ...")
    arr = np.load(RAW_NPY, allow_pickle=True)
    ts_1min = pd.DatetimeIndex(pd.to_datetime(arr[:, 0]))
    close = arr[:, 4].astype(np.float64)
    print(f"  1MIN bars: {len(ts_1min):,}")

    print("loading funding rate ...")
    fr = pd.read_parquet(FUNDING_PARQ)
    print(f"  funding records: {len(fr)}")

    fr_features = build_funding_features(fr)
    print(f"  derived features: {list(fr_features.columns)}")

    print("broadcasting to 1MIN timeline (shift(1) + ffill) ...")
    df_broadcast = broadcast_to_1min(fr_features, ts_1min)
    feature_cols = list(df_broadcast.columns)
    print(f"  output cols: {feature_cols}")

    # === §1 IC analysis vs forward returns ===
    print("\n=== §1 IC vs forward returns (h=30 bars, valid + test) ===")
    fwd_30 = pd.Series(close).shift(-30).to_numpy() / close - 1.0
    splits = {
        "train": ts_1min <= TRAIN_END,
        "valid": (ts_1min > TRAIN_END) & (ts_1min < TEST_START),
        "test":  ts_1min >= TEST_START,
    }
    ic_rows = []
    for fcol in feature_cols:
        x = df_broadcast[fcol].to_numpy()
        row = {"feature": fcol}
        for sname, mask in splits.items():
            row[f"IC_{sname}"] = safe_ic(x[mask], fwd_30[mask])
            row[f"n_{sname}"] = int((mask & np.isfinite(x) & np.isfinite(fwd_30)).sum())
        ic_rows.append(row)
    ic_df = pd.DataFrame(ic_rows)
    print(ic_df.to_string(index=False))

    # === §2 Oracle MI vs Phase 1 D60 valid best_target_flat ===
    print("\n=== §2 Oracle MI (vs Phase 1 D60 valid best_target_flat) ===")
    oracle = pd.read_parquet(SIGNALS_DIR / "BTCUSDT_1min_D60_valid.parquet")
    valid_mask_o = oracle["best_target_flat"] >= 0
    oracle_v = oracle.loc[valid_mask_o]
    oracle_ts = pd.to_datetime(oracle_v["ts"])
    target = oracle_v["best_target_flat"].to_numpy().astype(int)
    df_at_oracle = df_broadcast.reindex(oracle_ts)
    print(f"  oracle valid: {len(target):,}; aligned features: {df_at_oracle.shape}")

    rng = np.random.default_rng(0)
    mi_rows = []
    for fcol in feature_cols:
        x = df_at_oracle[fcol].to_numpy().astype(np.float64)
        mask = np.isfinite(x)
        if mask.sum() < 1000:
            mi_rows.append({"feature": fcol, "n": int(mask.sum()), "mi": np.nan})
            continue
        x_use = x[mask].reshape(-1, 1)
        y_use = target[mask]
        n_sub = min(50_000, len(x_use))
        sel = rng.choice(len(x_use), n_sub, replace=False)
        mi = float(mutual_info_classif(x_use[sel], y_use[sel], random_state=0)[0])
        mi_rows.append({"feature": fcol, "n": int(mask.sum()), "mi": mi})
    mi_df = pd.DataFrame(mi_rows).sort_values("mi", ascending=False)
    print(mi_df.to_string(index=False))

    # Save
    ic_df.to_csv(OUT_DIR / "funding_rate_ic.tsv", sep="\t", index=False, float_format="%.5f")
    mi_df.to_csv(OUT_DIR / "funding_rate_mi_D60_valid.tsv", sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote IC + MI tables to {OUT_DIR}")

    # Verdict
    best_mi = mi_df["mi"].max(skipna=True)
    best_abs_ic_test = ic_df["IC_test"].abs().max(skipna=True)
    print(f"\nbest funding feature MI: {best_mi:.4f}")
    print(f"best funding feature |IC_test|: {best_abs_ic_test:.4f}")
    print(f"Phase 2'(b) MVP best MTF MI (Hurst_100_6h): 0.0378")
    print(f"Phase 1 1MIN baseline MI (RSI_100): 0.0135")
    if best_mi >= 0.05:
        print("VERDICT: STRICT GO — funding rate single feature passes 0.05 threshold")
    elif best_mi >= 0.025:
        print("VERDICT: CONDITIONAL GO — joint with V3+MTF likely passes")
    else:
        print("VERDICT: NOGO on funding-rate-only; need OI/LS history (Binance Vision / third-party)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
