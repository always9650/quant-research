"""HLC3 return parallel of StatisticalFeatures (V3).

Mirrors `StatisticalFeatures.Skew_State/Kurt_State` on the HLC3 typical-price
return series rather than Close pct_change.

B1-HLC3 (audit): Autocorr_HLC3_State dropped — no-power on both inputs
(HLC3 price max |IC| 0.015 and the corrected Returns_HLC3 max |IC| 0.010, both
< 0.02), mirroring B1 on v2. `_calc_autocorr_state` kept (annotated) but uncalled.

Depends on the V3 orchestrator pre-computing the `Returns_HLC3` column
(`HLC3.pct_change()`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters


class StatisticalFeaturesHLC3(BaseFeatureGroup):
    """Skew / Kurt state features computed on HLC3 returns (Autocorr dropped, B1-HLC3)."""

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        # B1-HLC3: Autocorr_HLC3_State no longer emitted (no-power, see module docstring).
        for window in hp.window_sizes:
            df[f"Skew_HLC3_State_{window}"] = self._calc_skew_state(df, window, hp)
            df[f"Kurt_HLC3_State_{window}"] = self._calc_kurt_state(df, window, hp)
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        definitions: list[str] = []
        for window in hp.window_sizes:
            definitions.append(f"Skew_HLC3_State_{window}")
            definitions.append(f"Kurt_HLC3_State_{window}")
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
        # NO-POWER (audit B1-HLC3, 2026-06-06): NOT called by compute() anymore. Original code
        # used df["HLC3"] (typical PRICE — bug vs the docstring) → autocorr ≈ +1; the corrected
        # Returns_HLC3 form (below) is also no-power (max |IC| < 0.01 on v3), mirroring B1.
        # Kept for reference. See bclass/B1_hlc3_autocorr_nopower.md.
        t = hp.autocorr_state_threshold
        autocorr = df["Returns_HLC3"].rolling(window=window).apply(
            lambda x: x.autocorr(lag=1) if len(x.dropna()) > 1 else np.nan
        )
        state = pd.Series(0, index=df.index)
        state[autocorr > t] = 1
        state[autocorr < -t] = -1
        return state
