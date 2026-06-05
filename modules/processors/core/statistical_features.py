import pandas as pd
import numpy as np
from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters

def _calculate_hurst_exponent(ts: np.ndarray) -> float:
    """使用 R/S 分析計算赫斯特指數"""
    n = len(ts)
    if n < 20:
        return 0.5
    
    lags = range(2, 20)
    # variances of lagged differences
    tau = [np.var(ts[lag:] - ts[:-lag]) for lag in lags]
    
    # use log-log regression on variance vs lag
    m = np.polyfit(np.log(lags), np.log(tau), 1)
    
    return m[0] / 2.0

class StatisticalFeatures(BaseFeatureGroup):
    
    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        
        # --- 統計特徵 ---
        # B1 (audit): Autocorr_State family REMOVED — explored both inputs (raw Close
        # and Returns) on BTC 1MIN, both no-power (Test |IC| h=30 < 0.005). 1-min crypto
        # lag-1 return autocorr ≈ 0 (efficient market). `_calc_autocorr_state` kept below
        # for reference but intentionally NOT called. Conclusion: bclass/B1_autocorr_nopower.md
        for window in hp.window_sizes:
            df[f'Skew_State_{window}'] = self._calc_skew_state(df, window=window, hp=hp)
            df[f'Kurt_State_{window}'] = self._calc_kurt_state(df, window=window, hp=hp)

        # B2 (audit): Hurst_{hw} is COMPUTED but no longer EMITTED as an output feature.
        # The continuous Hurst is no-power (Test |IC| h=30 ≈ 0.003), but it is the input
        # for the high-IR interactions Momentum_x_Hurst (Test |IC| 0.021) / OC_Gap_x_Hurst
        # built in the orchestrator's _process_interaction_features (reads this column).
        # So keep computing it; just drop it from get_feature_definitions(). bclass/B2_hurst.md
        hw = hp.hurst_window
        df[f'Hurst_{hw}'] = df['Close'].rolling(hw).apply(_calculate_hurst_exponent, raw=True)
        
        # 互動特徵 (需要在其他特徵計算後)
        # 這些將在主 processor 中處理，以確保依賴項已計算
        # df['Momentum_x_Hurst'] = df['Momentum'] * self._calc_hurst_state(df)
        # df['HL_Gap_x_Hurst'] = df['HL_Gap'] * self._calc_hurst_state(df)
        # df['OC_Gap_x_Hurst'] = df['OC_Gap'] * self._calc_hurst_state(df)
        
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        """
        Dynamically defines the feature list based on hyperparameters,
        mimicking the logic from the legacy DataProcessor.
        """
        definitions = []

        # Statistical features based on window_sizes
        # B1 (audit): Autocorr_State_{w} + Autocorr_20_Stability dropped — no-power on
        # both raw-Close and Returns inputs (see compute() note + bclass/B1_autocorr_nopower.md).
        for window in hp.window_sizes:
            definitions.append(f'Skew_State_{window}')
            definitions.append(f'Kurt_State_{window}')

        # B2 (audit): Hurst_{w} NOT emitted as output (no-power, Test |IC| h=30 ≈ 0.003).
        # Still computed in compute() as the input to the high-IR Momentum_x_Hurst /
        # OC_Gap_x_Hurst interactions (those stay, defined in the orchestrator). bclass/B2_hurst.md
        # definitions.append(f'Hurst_{hp.hurst_window}')  # dropped from observation

        return definitions

    def _winsorize_and_apply(self, x, func, q_low: float = 0.05, q_high: float = 0.95):
        if pd.isna(x).all(): return np.nan
        q = np.nanquantile(x, [q_low, q_high])
        x_clipped = np.clip(x, q[0], q[1])
        return func(pd.Series(x_clipped))

    def _calc_skew_state(self, df: pd.DataFrame, window: int, hp: Hyperparameters) -> pd.Series:
        q_low, q_high = hp.stat_winsorize_q
        skew_raw = df['Returns'].rolling(window=window).apply(lambda x: self._winsorize_and_apply(x, pd.Series.skew, q_low, q_high), raw=True)
        long_term_window = hp.stat_long_term_window
        skew_q_02 = skew_raw.rolling(window=long_term_window, min_periods=1).quantile(hp.stat_state_low_q)
        skew_q_08 = skew_raw.rolling(window=long_term_window, min_periods=1).quantile(hp.stat_state_high_q)
        skew_state = pd.Series(0, index=df.index)
        skew_state[skew_raw > skew_q_08] = 1
        skew_state[skew_raw < skew_q_02] = -1
        return skew_state

    def _calc_kurt_state(self, df: pd.DataFrame, window: int, hp: Hyperparameters) -> pd.Series:
        q_low, q_high = hp.stat_winsorize_q
        kurt_raw = df['Returns'].rolling(window=window).apply(lambda x: self._winsorize_and_apply(x, pd.Series.kurt, q_low, q_high), raw=True)
        long_term_window = hp.stat_long_term_window
        kurt_q_02 = kurt_raw.rolling(window=long_term_window, min_periods=1).quantile(hp.stat_state_low_q)
        kurt_q_08 = kurt_raw.rolling(window=long_term_window, min_periods=1).quantile(hp.stat_state_high_q)
        kurt_state = pd.Series(0, index=df.index)
        kurt_state[kurt_raw > kurt_q_08] = 1
        kurt_state[kurt_raw < kurt_q_02] = -1
        return kurt_state

    def _calc_autocorr_state(self, df: pd.DataFrame, window: int, hp: Hyperparameters) -> pd.Series:
        # NO-POWER (audit B1, 2026-06-05): NOT called by compute() anymore. Both inputs
        # explored on BTC 1MIN — raw Close (autocorr ≈ +1, collapsed state) and Returns
        # (autocorr ≈ 0, efficient 1-min market) — Test |IC| h=30 < 0.005 either way.
        # Kept for reference / other-asset reuse. See bclass/B1_autocorr_nopower.md.
        t = hp.autocorr_state_threshold
        autocorr = df['Returns'].rolling(window=window).apply(lambda x: x.autocorr(lag=1) if len(x.dropna()) > 1 else np.nan)
        autocorr_state = pd.Series(0, index=df.index)
        autocorr_state[autocorr > t] = 1
        autocorr_state[autocorr < -t] = -1
        return autocorr_state

    def _calc_hurst_state(self, df: pd.DataFrame) -> pd.Series:
        hurst = df['Close'].rolling(window=100).apply(_calculate_hurst_exponent, raw=True)
        hurst_state = pd.Series(0, index=df.index)
        hurst_state[hurst > 0.1] = 1
        hurst_state[hurst < -0.1] = -1
        return hurst_state