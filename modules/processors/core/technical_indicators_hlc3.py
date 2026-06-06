"""HLC3 typical-price parallel of TechnicalIndicators (V3).

Mirrors `TechnicalIndicators` but operates on the HLC3 typical price
`(High + Low + Close) / 3`. Provides per-window BB_Width / BB_Position / RSI
indicators and HLC3-based momentum, complementing the Close-only V2 group.

Pre-computed dependencies (provided by the V3 orchestrator):
    SMA_HLC3_{w}, STD_HLC3_{w}, BB_Upper_HLC3_{w}, BB_Lower_HLC3_{w},
    NATR_14_long_term_mean (shared with V2), HLC3 (typical price column).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters


class TechnicalIndicatorsHLC3(BaseFeatureGroup):
    """Per-window BB / RSI indicators on HLC3 typical price.

    B5 (audit): RETIRED from output. Every feature here is near-perfectly collinear
    with its Close counterpart (|spearman| 0.95–0.999: BB_Width_HLC3↔BB_Width,
    BB_Position_HLC3↔BB_Position, RSI_HLC3↔RSI, Momentum_HLC3↔Momentum), so the Close
    versions carry identical signal (incl. RSI's strong_test IC) and the HLC3 duplicates
    only widen the obs space. compute() is now a no-op (nothing downstream reads these
    columns); the calc methods are kept for reference. bclass/B5_hlc3_collinear.md
    """

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        # B5: no-op — all outputs collinear with Close counterparts (see class docstring).
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        # B5: emit nothing — collinear duplicates of Close BB/RSI/Momentum.
        return []

    def _calc_bb_width(self, df: pd.DataFrame, window: int) -> pd.Series:
        bb_width_raw = (
            df[f"BB_Upper_HLC3_{window}"] - df[f"BB_Lower_HLC3_{window}"]
        ) / df[f"SMA_HLC3_{window}"].replace(0, 1e-9)
        return bb_width_raw / df["NATR_14_long_term_mean"]

    def _calc_bb_position(self, df: pd.DataFrame, window: int) -> pd.Series:
        denom = (
            df[f"BB_Upper_HLC3_{window}"] - df[f"BB_Lower_HLC3_{window}"]
        ).replace(0, 1e-9)
        bb_pos = (df["HLC3"] - df[f"BB_Lower_HLC3_{window}"]) / denom
        return bb_pos.rolling(window=window).rank(pct=True)

    def _calc_rsi(self, df: pd.DataFrame, window: int) -> pd.Series:
        delta = df["HLC3"].diff()
        gain = delta.where(delta > 0, 0).rolling(window=window).mean()
        loss = -delta.where(delta < 0, 0).rolling(window=window).mean()
        rs = gain / loss.replace(0, 1e-9)
        rsi = 100 - (100 / (1 + rs))
        return rsi / 100
