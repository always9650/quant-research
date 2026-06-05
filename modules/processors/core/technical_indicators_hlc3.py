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
    """Per-window BB / RSI indicators on HLC3 typical price."""

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        for window in hp.window_sizes:
            df[f"BB_Width_HLC3_{window}"] = self._calc_bb_width(df, window)
            df[f"BB_Position_HLC3_{window}"] = self._calc_bb_position(df, window)
            df[f"RSI_HLC3_{window}"] = self._calc_rsi(df, window)

        df["Momentum_HLC3"] = (
            df["HLC3"]
            .pct_change(periods=10)
            .rolling(window=hp.long_rank_window, min_periods=1)
            .rank(pct=True)
        )
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        definitions: list[str] = []
        for window in hp.window_sizes:
            definitions.append(f"BB_Width_HLC3_{window}")
            definitions.append(f"BB_Position_HLC3_{window}")
            definitions.append(f"RSI_HLC3_{window}")
        definitions.append("Momentum_HLC3")
        return definitions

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
