"""Phase 2'(a) — V3 HLC3 / MultiScaleRange features MI re-test vs oracle.

Reuses Phase 1 D60 valid oracle parquet (best_target_flat as ground truth).
Tests V3-exclusive features (HLC3 family, MS_BodyRatio, MS_Range) plus the
V2 strong_test baseline (for consistency check vs Phase 1 results).

Go threshold: any feature MI >= 0.05 → continue V3 direction (Phase 2'(a) Go).
NoGo: all features MI < 0.05 → jump to Phase 2'(b) multi-timeframe broadcast.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

REPO_ROOT = Path(__file__).resolve().parents[2]
SIGNALS_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "oracle_signals"
OUT_DIR = REPO_ROOT / "autoresearch" / "btcusdt_1min_mcts_oracle" / "reports"
V3_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_v3.npy"
V3_COLS_TXT = REPO_ROOT / "Datas" / "BTCUSDT_1min_v3.txt"

V2_BASELINE = [
    "RSI_100", "RSI_50", "RSI_20",
    "Regime_Trend_100", "Regime_Quadrant_100",
    "MS_Return_1440", "MS_Return_240", "MS_Return_30",
    "BB_Position_100", "BB_Position_50",
]

V3_NEW = [
    "RSI_HLC3_100", "RSI_HLC3_50", "RSI_HLC3_20",
    "BB_Width_HLC3_100", "BB_Width_HLC3_50", "BB_Width_HLC3_20",
    "BB_Position_HLC3_100", "BB_Position_HLC3_50", "BB_Position_HLC3_20",
    "Momentum_HLC3",
    "Skew_HLC3_State_100", "Skew_HLC3_State_50", "Skew_HLC3_State_20",
    "Kurt_HLC3_State_100", "Kurt_HLC3_State_50",
    "Autocorr_HLC3_State_100",
    "MS_BodyRatio_1", "MS_BodyRatio_5", "MS_BodyRatio_30",
    "MS_BodyRatio_240", "MS_BodyRatio_1440",
    "MS_Range_1", "MS_Range_5", "MS_Range_30",
    "MS_Range_240", "MS_Range_1440",
]


def load_v3():
    cols = V3_COLS_TXT.read_text().strip().splitlines()
    arr = np.load(V3_NPY, allow_pickle=True)
    return cols, arr


def compute_mi(cols, v3, bar_idx_sub, target, fnames, label, n_sub=50_000) -> pd.DataFrame:
    feat = v3[bar_idx_sub]
    rng = np.random.default_rng(0)
    rows = []
    for fname in fnames:
        if fname not in cols:
            rows.append({"feature": fname, "n": 0, "mi": np.nan, "group": label, "missing": True})
            continue
        ci = cols.index(fname)
        x = feat[:, ci].astype(np.float64)
        mask = np.isfinite(x)
        if mask.sum() < 1000:
            rows.append({"feature": fname, "n": int(mask.sum()), "mi": np.nan, "group": label, "missing": False})
            continue
        xv = x[mask].reshape(-1, 1)
        yv = target[mask]
        n = min(n_sub, len(xv))
        sel = rng.choice(len(xv), n, replace=False)
        mi = float(mutual_info_classif(xv[sel], yv[sel], random_state=0)[0])
        rows.append({"feature": fname, "n": int(mask.sum()), "mi": mi, "group": label, "missing": False})
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parq = SIGNALS_DIR / "BTCUSDT_1min_D60_valid.parquet"
    df = pd.read_parquet(parq)
    valid_mask = df["best_target_flat"] >= 0
    bar_idx_sub = df.loc[valid_mask, "bar_idx"].to_numpy()
    target = df.loc[valid_mask, "best_target_flat"].to_numpy().astype(int)
    print(f"valid bars: {len(bar_idx_sub):,}")

    cols, v3 = load_v3()
    print(f"V3 cache: {v3.shape}  cols={len(cols)}")

    df_baseline = compute_mi(cols, v3, bar_idx_sub, target, V2_BASELINE, "V2_baseline")
    df_v3 = compute_mi(cols, v3, bar_idx_sub, target, V3_NEW, "V3_new")
    out = pd.concat([df_baseline, df_v3], ignore_index=True).sort_values("mi", ascending=False)

    out_path = OUT_DIR / "features_mi_D60_valid_v3.tsv"
    out.to_csv(out_path, sep="\t", index=False)

    print("\ntop 15 by MI:")
    print(out.head(15).to_string(index=False))
    print("\nV3_new only:")
    print(out[out["group"] == "V3_new"].head(10).to_string(index=False))

    best_v3 = out[out["group"] == "V3_new"]["mi"].max()
    best_v2 = out[out["group"] == "V2_baseline"]["mi"].max()
    print(f"\nbest V3_new MI: {best_v3:.4f}")
    print(f"best V2_baseline MI: {best_v2:.4f}")
    if best_v3 >= 0.05:
        print("VERDICT: Phase 2'(a) GO — V3 features lift MI above 0.05 threshold")
    elif best_v3 >= 0.025:
        print("VERDICT: borderline — small lift; suggest combined V2+V3 ablation before jump")
    else:
        print("VERDICT: Phase 2'(a) NOGO — V3 features fail to lift; jump to Phase 2'(b)")


if __name__ == "__main__":
    main()
