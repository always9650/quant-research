"""Layer-1 probe: multi-scale spectral CYCLE features (§4 建議 (b)).

回答 audit §4 缺口：在**單一 1MIN TF**上同時放 intraday/daily/weekly 的頻域 cycle
描述子 + cycle drift/persistence，量 IC/MI——與 version×TF 矩陣 (a) 並列評估
「多尺度週期特徵」是否補得上方向 edge。

與矩陣對齊：同一 raw 1MIN（force_raw）、同一 hardcode split（2020-09-09 / 2022-01-01）。
只跑 SpectralFeatures（多視窗 + cycle drift），不重算其他家族以省時。

windows = [256(≈4.3h intraday), 1440(daily), 10080(weekly)]
HORIZONS = [1, 5, 30, 60, 240]（含長 horizon，低頻 cycle 若有訊號應現於此）

Run:
  uv run --active python tools/feature_diagnostics/multi_scale_cycle_probe.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.params import Hyperparameters  # noqa: E402
from modules.processors.core.spectral_features import SpectralFeatures  # noqa: E402
from modules.processors.realtime_dataprocessor_v4 import (  # noqa: E402
    RealTimeDataProcessorV4,
)
from tools.feature_diagnostics._lib import (  # noqa: E402
    compute_log_returns,
    mutual_information,
    spearman_ic,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_NPY = REPO_ROOT / "Datas" / "BTCUSDT_1min_raw.npy"
OUT = REPO_ROOT / "autoresearch" / "feature_diag" / "btcusdt_1min" / "multi_scale_cycle_ic_mi.tsv"

TRAIN_END = pd.Timestamp("2020-09-09")
TEST_START = pd.Timestamp("2022-01-01")
WINDOWS = [256, 1440, 10080]
HORIZONS = [1, 5, 30, 60, 240]


def load_raw() -> pd.DataFrame:
    arr = np.load(RAW_NPY, allow_pickle=True)
    return pd.DataFrame({
        "Date": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low": arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
    })


def main() -> int:
    hp = Hyperparameters()
    hp.data.spectral_windows = WINDOWS
    hp.data.enable_spectral_cycle_drift = True
    hp.data.spectral_drift_window = 1440  # daily-scale drift window

    df = load_raw()
    print(f"raw 1MIN: {len(df):,} bars | windows={WINDOWS} drift_win={hp.data.spectral_drift_window}")

    # Compute spectral multi-scale features on the FULL series (causal → full-then-split OK).
    feat = SpectralFeatures().compute(df.copy(), hp)
    cols = [c for c in SpectralFeatures().get_feature_definitions(hp) if c in feat.columns]
    print(f"features ({len(cols)}): {cols}")

    # Normalize exactly like V4 (rolling z-score over max(window_sizes) + clip).
    method = getattr(hp.data, "normalize_method", "zscore")
    clip = getattr(hp.data, "clip_strategy", "hard")
    rank_w = getattr(hp.data, "long_window_rank", 5000)
    zwin = max(hp.window_sizes) if hp.window_sizes else 20
    norm = {}
    for c in cols:
        s = RealTimeDataProcessorV4._normalize_one(feat[c], method, zwin, rank_w)
        norm[c] = RealTimeDataProcessorV4._apply_clip(s, clip)
    work = pd.DataFrame(norm, index=feat.index)
    work["Close"] = feat["Close"].values
    work["Date"] = feat["Date"].values

    idx_date = pd.to_datetime(work["Date"])
    m_tr = (idx_date <= TRAIN_END).to_numpy()
    m_va = ((idx_date > TRAIN_END) & (idx_date < TEST_START)).to_numpy()
    m_te = (idx_date >= TEST_START).to_numpy()

    targets = {h: compute_log_returns(work["Close"], h) for h in HORIZONS}

    rows = []
    for c in cols:
        x = work[c]
        for h in HORIZONS:
            y = targets[h]
            ic_te = spearman_ic(x[m_te], y[m_te])
            mi_te = mutual_information(x[m_te].to_numpy(), y[m_te].to_numpy())
            a = abs(ic_te)
            flag = "strong_test" if a >= 0.03 else ("no_power" if a < 0.005 else "ok")
            rows.append({
                "feature": c, "horizon": h,
                "ic_tr": round(spearman_ic(x[m_tr], y[m_tr]), 4),
                "ic_va": round(spearman_ic(x[m_va], y[m_va]), 4),
                "ic_te": round(ic_te, 4), "abs_te": round(a, 4),
                "mi_te": round(mi_te, 4), "flag": flag,
            })
    res = pd.DataFrame(rows).sort_values("abs_te", ascending=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, sep="\t", index=False)
    print(f"\nwrote {OUT}  ({len(res)} rows)")
    print("\n=== Top 15 by |IC_test| ===")
    print(res.head(15).to_string(index=False))
    print("\n=== flag summary ===")
    print(res["flag"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
