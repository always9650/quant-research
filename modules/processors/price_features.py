import pandas as pd
import numpy as np
from modules.base_processor import BaseFeatureGroup, Hyperparameters

class PriceFeatures(BaseFeatureGroup):
    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        
        # --- 價格特徵 ---
        # 確保 Returns 存在 (通常在主 processor 預計算)
        if 'Returns' not in df.columns:
            df['Returns'] = df['Close'].pct_change()
            
        for window in [1, 5, 10, 20]:
            df[f'Return_{window}'] = df['Close'].pct_change(periods=window).abs()

        for window in hp.window_sizes:
            for col in ['Open', 'Low', 'Close']:
                df[f'{col}_Position_vH{window}'] = self._calc_pos_vh(df, window=window, col=col)
            df[f'Low_Position_{window}'] = self._calc_low_pos(df, window=window)
            df[f'MA_Distance_{window}'] = self._calc_ma_distance(df, window=window)

        df['HL_Gap'] = (df['High'] - df['Low']).rolling(50).rank(pct=True)
        df['OC_Gap'] = (df['Close'] - df['Open']).rolling(50).rank(pct=True)
        df['Upper_Shadow'] = (df['High'] - df[['Open', 'Close']].max(axis=1)).rolling(50).rank(pct=True)
        df['Lower_Shadow'] = (df[['Open', 'Close']].min(axis=1) - df['Low']).rolling(50).rank(pct=True)
        df['Body'] = abs(df['Close'] - df['Open']).rolling(50).rank(pct=True)
        df['Gap_Volatility'] = (df['High'] - df['Low']).rolling(50).std()
        
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> dict:
        definitions = {}
        
        # Returns features
        for window in [1, 5, 10, 20]:
            definitions[f'Return_{window}'] = {'source': 'pct_change', 'window': window}

        # Price position features
        for window in hp.window_sizes:
            for col in ['Open', 'Low', 'Close']:
                # _calc_pos_vh uses a rolling max and then a rolling rank, both with the same window
                # The total window is window + window - 1
                definitions[f'{col}_Position_vH{window}'] = {'source': 'Position', 'window': window + window - 1}
            # _calc_low_pos has the same logic
            definitions[f'Low_Position_{window}'] = {'source': 'Position', 'window': window + window - 1}
            # _calc_ma_distance depends on SMA_window and a diff() and then _bollinger_normalize(20)
            # Total window is window for SMA + 1 for diff + 20 for bollinger -1 = window + 20
            definitions[f'MA_Distance_{window}'] = {'source': 'MA', 'window': window + 20}

        # Gap and Shadow features with a fixed window of 50
        fixed_window_50 = 50
        definitions['HL_Gap'] = {'source': 'Gap', 'window': fixed_window_50}
        definitions['OC_Gap'] = {'source': 'Gap', 'window': fixed_window_50}
        definitions['Upper_Shadow'] = {'source': 'Shadow', 'window': fixed_window_50}
        definitions['Lower_Shadow'] = {'source': 'Shadow', 'window': fixed_window_50}
        definitions['Body'] = {'source': 'Body', 'window': fixed_window_50}
        # Gap_Volatility is a rolling std with window 50
        definitions['Gap_Volatility'] = {'source': 'Volatility', 'window': fixed_window_50}
        
        return definitions

    def _calc_pos_vh(self, df: pd.DataFrame, window: int, col: str) -> pd.Series:
        high_max = df['High'].rolling(window=window).max()
        pos_vh = df[col] / high_max.replace(0, 1e-9)
        return pos_vh.rolling(window=window).rank(pct=True)

    def _calc_low_pos(self, df: pd.DataFrame, window: int) -> pd.Series:
        close_max = df['Close'].rolling(window=window).max()
        low_pos = df['Low'] / close_max.replace(0, 1e-9)
        return low_pos.rolling(window=window).rank(pct=True)

    def _calc_ma_distance(self, df: pd.DataFrame, window: int) -> pd.Series:
        # 確保 SMA 存在
        if f'SMA_{window}' not in df.columns:
            df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
            
        ma_dist = ((df['Close'] - df[f'SMA_{window}']) / df[f'SMA_{window}'].replace(0, 1e-9)).abs()
        return self._bollinger_normalize(ma_dist.diff())

    def _bollinger_normalize(self, series: pd.Series, window: int = 20, k: float = 2.0) -> pd.Series:
        mid = series.rolling(window).mean()
        std = series.rolling(window).std()
        upper = mid + k * std
        lower = mid - k * std
        band_width = upper - lower
        band_width = band_width.replace(0, 1e-9)
        position = (series - lower) / band_width
        return position.clip(0, 1)
