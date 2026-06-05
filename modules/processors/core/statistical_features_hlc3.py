"""HLC3 return parallel of StatisticalFeatures (V3).

Mirrors `StatisticalFeatures.Skew_State/Kurt_State/Autocorr_State` but on the
HLC3 typical-price return series rather than Close pct_change.

Depends on the V3 orchestrator pre-computing the `Returns_HLC3` column
(`HLC3.pct_change()`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters


class StatisticalFeaturesHLC3(BaseFeatureGroup):
    """Skew / Kurt / Autocorr state features computed on HLC3 returns."""

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        for window in hp.window_sizes:
            df[f"Skew_HLC3_State_{window}"] = self._calc_skew_state(df, window, hp)
            df[f"Kurt_HLC3_State_{window}"] = self._calc_kurt_state(df, window, hp)
            df[f"Autocorr_HLC3_State_{window}"] = self._calc_autocorr_state(df, window, hp)
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        definitions: list[str] = []
        for window in hp.window_sizes:
            definitions.append(f"Skew_HLC3_State_{window}")
            definitions.append(f"Kurt_HLC3_State_{window}")
            definitions.append(f"Autocorr_HLC3_State_{window}")
        return definitions

    @staticmethod
    def _winsorize_and_apply(x, func, q_low: float = 0.05, q_high: float = 0.95):
        if pd.isna(x).all():
            return np.nan
        q = np.nanquantile(x, [q_low, q_high])
        x_clipped = np.clip(x, q[0], q[1])
        return func(pd.Series(x_clipped))

    def _calc_skew_state(self, df: pd.DataFrame, window: int, hp: Hyperparameters) -> pd.Series:
        q_low, q_high = hp.stat_winsorize_q
        ltw = hp.stat_long_term_window
        raw = df["Returns_HLC3"].rolling(window=window).apply(
            lambda x: self._winsorize_and_apply(x, pd.Series.skew, q_low, q_high), raw=True
        )
        q02 = raw.rolling(window=ltw, min_periods=1).quantile(hp.stat_state_low_q)
        q08 = raw.rolling(window=ltw, min_periods=1).quantile(hp.stat_state_high_q)
        state = pd.Series(0, index=df.index)
        state[raw > q08] = 1
        state[raw < q02] = -1
        return state

    def _calc_kurt_state(self, df: pd.DataFrame, window: int, hp: Hyperparameters) -> pd.Series:
        q_low, q_high = hp.stat_winsorize_q
        ltw = hp.stat_long_term_window
        raw = df["Returns_HLC3"].rolling(window=window).apply(
            lambda x: self._winsorize_and_apply(x, pd.Series.kurt, q_low, q_high), raw=True
        )
        q02 = raw.rolling(window=ltw, min_periods=1).quantile(hp.stat_state_low_q)
        q08 = raw.rolling(window=ltw, min_periods=1).quantile(hp.stat_state_high_q)
        state = pd.Series(0, index=df.index)
        state[raw > q08] = 1
        state[raw < q02] = -1
        return state

    def _calc_autocorr_state(self, df: pd.DataFrame, window: int, hp: Hyperparameters) -> pd.Series:
        t = hp.autocorr_state_threshold
        autocorr = df["HLC3"].rolling(window=window).apply(
            lambda x: x.autocorr(lag=1) if len(x.dropna()) > 1 else np.nan
        )
        state = pd.Series(0, index=df.index)
        state[autocorr > t] = 1
        state[autocorr < -t] = -1
        return state
