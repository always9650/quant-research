"""Regime tag features (V2): explicit per-window MA-trend × ATR-percentile encoding.

Shared between Layer 2 (V2 processor) and Layer 1 (regime_split diagnostic tool).
Each window in `hp.window_sizes` produces a 4-quadrant regime classification:

    Quadrant 0 = BullHigh  (Close > SMA_w  AND  ATR_w in upper quantile)
    Quadrant 1 = BullLow   (Close > SMA_w  AND  ATR_w in lower quantile)
    Quadrant 2 = BearHigh  (Close < SMA_w  AND  ATR_w in upper quantile)
    Quadrant 3 = BearLow   (Close < SMA_w  AND  ATR_w in lower quantile)
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters


QUADRANT_LABELS = {0: "BullHigh", 1: "BullLow", 2: "BearHigh", 3: "BearLow"}


def compute_atr(df: pd.DataFrame, window: int) -> pd.Series:
    """Average True Range over `window` bars (matches V1 pre-computation)."""
    high_low = df["High"] - df["Low"]
    high_close_prev = (df["High"] - df["Close"].shift()).abs()
    low_close_prev = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    return tr.rolling(window=window, min_periods=1).mean()


def compute_regime_metadata(
    df: pd.DataFrame,
    window_sizes: List[int],
    atr_pct_window: int = 5000,
    atr_high_quantile: float = 0.66,
) -> pd.DataFrame:
    """Compute per-window regime metadata (continuous + discrete tags).

    Returns a new DataFrame indexed like `df`. Does not mutate `df`.

    Columns per window `w`:
      - Regime_TrendStrength_{w}: (Close - SMA_w) / SMA_w  (signed, continuous)
      - Regime_VolPct_{w}:        rolling percentile rank of ATR_w (0..1, continuous)
      - Regime_Trend_{w}:         sign of TrendStrength ∈ {-1, +1}
      - Regime_VolHigh_{w}:       VolPct > atr_high_quantile ∈ {0, 1}
      - Regime_Quadrant_{w}:      integer 0..3 (see QUADRANT_LABELS)
    """
    out = pd.DataFrame(index=df.index)
    for w in window_sizes:
        sma = df["Close"].rolling(window=w, min_periods=1).mean()
        trend_strength = (df["Close"] - sma) / sma.replace(0, 1e-9)
        atr = compute_atr(df, w)
        # rolling percentile rank of ATR over a long window (regime-aware vol)
        vol_pct = atr.rolling(
            window=atr_pct_window, min_periods=max(50, w)
        ).rank(pct=True)
        # neutral fill before warmup is exhausted
        vol_pct_filled = vol_pct.fillna(0.5)

        trend_sign = np.sign(trend_strength).fillna(0).astype(int)
        # map 0 (price == MA) to +1 for binary trend
        trend_sign = trend_sign.where(trend_sign != 0, 1)

        vol_high = (vol_pct_filled > atr_high_quantile).astype(int)

        # Quadrant encoding (vectorized)
        quadrant = pd.Series(0, index=df.index, dtype=int)
        quadrant[(trend_sign == 1) & (vol_high == 1)] = 0
        quadrant[(trend_sign == 1) & (vol_high == 0)] = 1
        quadrant[(trend_sign == -1) & (vol_high == 1)] = 2
        quadrant[(trend_sign == -1) & (vol_high == 0)] = 3

        out[f"Regime_TrendStrength_{w}"] = trend_strength
        out[f"Regime_VolPct_{w}"] = vol_pct_filled
        out[f"Regime_Trend_{w}"] = trend_sign.astype(float)
        out[f"Regime_VolHigh_{w}"] = vol_high.astype(float)
        out[f"Regime_Quadrant_{w}"] = quadrant.astype(float)
    return out


class RegimeFeatures(BaseFeatureGroup):
    """V2 feature group emitting 3 categorical regime tags per window.

    Output features (per `w` in `hp.window_sizes`):
      - Regime_Trend_{w}    ∈ {-1.0, +1.0}
      - Regime_VolHigh_{w}  ∈ {0.0, 1.0}
      - Regime_Quadrant_{w} ∈ {0.0, 1.0, 2.0, 3.0}

    Continuous helpers (TrendStrength, VolPct) are NOT emitted to the model —
    they are only consumed by the Layer 1 diagnostic tool via
    `compute_regime_metadata()`.
    """

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        atr_pct_window = getattr(hp.data, "long_window_rank", 5000)
        atr_high_quantile = getattr(hp.data, "regime_atr_high_quantile", 0.66)
        meta = compute_regime_metadata(
            df,
            window_sizes=hp.window_sizes,
            atr_pct_window=atr_pct_window,
            atr_high_quantile=atr_high_quantile,
        )
        for w in hp.window_sizes:
            df[f"Regime_Trend_{w}"] = meta[f"Regime_Trend_{w}"]
            df[f"Regime_VolHigh_{w}"] = meta[f"Regime_VolHigh_{w}"]
            # B3 (audit): one-hot the nominal quadrant. Emitting it as float 0..3 implied a
            # false ordinality (BullHigh<BullLow<BearHigh<BearLow); Spearman IC on that coding
            # may be an ordinal artifact. 4 binaries let each regime carry its own sign.
            # bclass/B3_quadrant_onehot.md
            quad = meta[f"Regime_Quadrant_{w}"]
            for q, label in QUADRANT_LABELS.items():
                df[f"Regime_Quad_{w}_{label}"] = (quad == q).astype(float)
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        defs: list[str] = []
        for w in hp.window_sizes:
            defs.append(f"Regime_Trend_{w}")
            defs.append(f"Regime_VolHigh_{w}")
            # B3: one-hot quadrant (was single float Regime_Quadrant_{w})
            for label in QUADRANT_LABELS.values():
                defs.append(f"Regime_Quad_{w}_{label}")
        return defs
