"""Multi-scale High-Low range / body-ratio channel (V3).

Complements `MultiScaleReturns` (Close-only signed log returns) with two
intrabar / range-aware channels computed over the same period grid:

  MS_Range_{p}     = log(rolling_max(High, p) / rolling_min(Low, p))
                     intrabar volatility — always >= 0.
  MS_BodyRatio_{p} = (Close_t - Close_{t-p}) / (rolling_max(H,p) - rolling_min(L,p))
                     signed body within the period's H-L range; bounded ~[-1, 1].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters


class MultiScaleRange(BaseFeatureGroup):
    """Emit `MS_Range_{p}` and `MS_BodyRatio_{p}` for each period."""

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        periods = getattr(hp.data, "multi_scale_return_periods", [1, 5, 30, 240, 1440])
        for p in periods:
            roll_high = df["High"].rolling(window=p, min_periods=1).max()
            roll_low = df["Low"].rolling(window=p, min_periods=1).min()
            range_log = np.log(
                (roll_high / roll_low.replace(0, np.nan)).replace(
                    [np.inf, -np.inf], np.nan
                )
            )
            df[f"MS_Range_{p}"] = range_log

            body = df["Close"] - df["Close"].shift(p)
            denom = (roll_high - roll_low).replace(0, np.nan)
            df[f"MS_BodyRatio_{p}"] = (body / denom).replace(
                [np.inf, -np.inf], np.nan
            )
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        periods = getattr(hp.data, "multi_scale_return_periods", [1, 5, 30, 240, 1440])
        cols: list[str] = []
        for p in periods:
            cols.append(f"MS_Range_{p}")
            cols.append(f"MS_BodyRatio_{p}")
        return cols
