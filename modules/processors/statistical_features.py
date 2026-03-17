import pandas as pd
import numpy as np
from modules.base_processor import BaseFeatureGroup, Hyperparameters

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
        for window in hp.window_sizes:
            df[f'Skew_State_{window}'] = self._calc_skew_state(df, window=window)
            df[f'Kurt_State_{window}'] = self._calc_kurt_state(df, window=window)
            df[f'Autocorr_State_{window}'] = self._calc_autocorr_state(df, window=window)
        
        if 20 in hp.window_sizes:
            # 確保 Autocorr_State_20 存在
            if 'Autocorr_State_20' not in df.columns:
                 df['Autocorr_State_20'] = self._calc_autocorr_state(df, window=20)
            df['Autocorr_20_Stability'] = df['Autocorr_State_20'].diff().diff()
            
        df['Hurst_100'] = df['Close'].rolling(100).apply(_calculate_hurst_exponent, raw=True)
        
        # 互動特徵 (需要在其他特徵計算後)
        # 這些將在主 processor 中處理，以確保依賴項已計算
        # df['Momentum_x_Hurst'] = df['Momentum'] * self._calc_hurst_state(df)
        # df['HL_Gap_x_Hurst'] = df['HL_Gap'] * self._calc_hurst_state(df)
        # df['OC_Gap_x_Hurst'] = df['OC_Gap'] * self._calc_hurst_state(df)
        
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> dict:
        definitions = {}
        long_term_window = 250

        for window in hp.window_sizes:
            # Skew_State and Kurt_State depend on a rolling apply (window) and a rolling quantile (long_term_window)
            required_window = window + long_term_window - 1
            definitions[f'Skew_State_{window}'] = {'source': 'Skew', 'window': required_window}
            definitions[f'Kurt_State_{window}'] = {'source': 'Kurt', 'window': required_window}
            definitions[f'Autocorr_State_{window}'] = {'source': 'Autocorr', 'window': window}
        
        if 20 in hp.window_sizes:
            # Autocorr_20_Stability is two diffs on Autocorr_State_20
            definitions['Autocorr_20_Stability'] = {'source': 'Autocorr', 'window': 20 + 2}
            
        # Hurst exponent is a rolling apply with a fixed window
        definitions['Hurst_100'] = {'source': 'Hurst', 'window': 100}
        
        return definitions

    def _winsorize_and_apply(self, x, func):
        if pd.isna(x).all(): return np.nan
        q = np.nanquantile(x, [0.05, 0.95])
        x_clipped = np.clip(x, q[0], q[1])
        return func(pd.Series(x_clipped))

    def _calc_skew_state(self, df: pd.DataFrame, window: int) -> pd.Series:
        skew_raw = df['Returns'].rolling(window=window).apply(lambda x: self._winsorize_and_apply(x, pd.Series.skew), raw=True)
        long_term_window = 250
        skew_q_02 = skew_raw.rolling(window=long_term_window, min_periods=1).quantile(0.2)
        skew_q_08 = skew_raw.rolling(window=long_term_window, min_periods=1).quantile(0.8)
        skew_state = pd.Series(0, index=df.index)
        skew_state[skew_raw > skew_q_08] = 1
        skew_state[skew_raw < skew_q_02] = -1
        return skew_state
        
    def _calc_kurt_state(self, df: pd.DataFrame, window: int) -> pd.Series:
        kurt_raw = df['Returns'].rolling(window=window).apply(lambda x: self._winsorize_and_apply(x, pd.Series.kurt), raw=True)
        long_term_window = 250
        kurt_q_02 = kurt_raw.rolling(window=long_term_window, min_periods=1).quantile(0.2)
        kurt_q_08 = kurt_raw.rolling(window=long_term_window, min_periods=1).quantile(0.8)
        kurt_state = pd.Series(0, index=df.index)
        kurt_state[kurt_raw > kurt_q_08] = 1
        kurt_state[kurt_raw < kurt_q_02] = -1
        return kurt_state

    def _calc_autocorr_state(self, df: pd.DataFrame, window: int) -> pd.Series:
        autocorr = df['Close'].rolling(window=window).apply(lambda x: x.autocorr(lag=1) if len(x.dropna()) > 1 else np.nan)
        autocorr_state = pd.Series(0, index=df.index)
        autocorr_state[autocorr > 0.1] = 1
        autocorr_state[autocorr < -0.1] = -1
        return autocorr_state

    def _calc_hurst_state(self, df: pd.DataFrame) -> pd.Series:
        hurst = df['Close'].rolling(window=100).apply(_calculate_hurst_exponent, raw=True)
        hurst_state = pd.Series(0, index=df.index)
        hurst_state[hurst > 0.1] = 1
        hurst_state[hurst < -0.1] = -1
        return hurst_state