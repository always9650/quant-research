"""Multi-scale signed log returns (V2).

Captures momentum/return at micro (1 bar) → meso (30/240 bar) → macro (1440 bar).
Unlike V1's `Return_{1,5,10,20}` (which uses `abs(pct_change)` and loses direction),
this group emits SIGNED log returns to preserve directional information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters


def _log_return(close: pd.Series, period: int) -> pd.Series:
    """log(close_t / close_{t-period}) — signed, additive across periods."""
    shifted = close.shift(period)
    ratio = close / shifted.replace(0, np.nan)
    return np.log(ratio).replace([np.inf, -np.inf], np.nan)


class MultiScaleReturns(BaseFeatureGroup):
    """Emit `MS_Return_{p}` for each `p` in `hp.multi_scale_return_periods`."""

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        periods = getattr(hp.data, "multi_scale_return_periods", [1, 5, 30, 240, 1440])
        for p in periods:
            df[f"MS_Return_{p}"] = _log_return(df["Close"], p)
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        periods = getattr(hp.data, "multi_scale_return_periods", [1, 5, 30, 240, 1440])
        return [f"MS_Return_{p}" for p in periods]
