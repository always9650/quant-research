import pandas as pd
import numpy as np
from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters

class PriceFeatures(BaseFeatureGroup):
    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        
        # --- 價格特徵 ---
        # 確保 Returns 存在 (通常在主 processor 預計算)
        if 'Returns' not in df.columns:
            df['Returns'] = df['Close'].pct_change()
            
        srw = hp.shadow_rank_window
        for window in hp.return_n_periods:
            # B6: keep the sign — direction is the alpha; `.abs()` washed it out (audit B6)
            df[f'Return_{window}'] = df['Close'].pct_change(periods=window)

        for window in hp.window_sizes:
            for col in ['Open', 'Low', 'Close']:
                df[f'{col}_Position_vH{window}'] = self._calc_pos_vh(df, window=window, col=col)
            df[f'Low_Position_{window}'] = self._calc_low_pos(df, window=window)
            df[f'MA_Distance_{window}'] = self._calc_ma_distance(df, window=window, hp=hp)

        df['HL_Gap'] = (df['High'] - df['Low']).rolling(srw).rank(pct=True)
        df['OC_Gap'] = (df['Close'] - df['Open']).rolling(srw).rank(pct=True)
        df['Upper_Shadow'] = (df['High'] - df[['Open', 'Close']].max(axis=1)).rolling(srw).rank(pct=True)
        df['Lower_Shadow'] = (df[['Open', 'Close']].min(axis=1) - df['Low']).rolling(srw).rank(pct=True)
        df['Body'] = abs(df['Close'] - df['Open']).rolling(srw).rank(pct=True)
        # B7: normalize H-L range by Close before std — raw (High-Low).std() is in absolute
        # price units → non-stationary (scales with BTC price level). Relative range makes it
        # scale-free / stationary (audit B7). bclass/B7_gap_volatility.md
        df['Gap_Volatility'] = ((df['High'] - df['Low']) / df['Close'].replace(0, 1e-9)).rolling(srw).std()

        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        """
        Dynamically defines the feature list based on hyperparameters,
        mimicking the logic from the legacy DataProcessor.
        """
        definitions = []

        # Returns features with configurable periods (default [1,5,10,20])
        for window in hp.return_n_periods:
            definitions.append(f'Return_{window}')

        # Price position features based on window_sizes
        for window in hp.window_sizes:
            for col in ['Open', 'Low', 'Close']:
                definitions.append(f'{col}_Position_vH{window}')
            definitions.append(f'Low_Position_{window}')
            definitions.append(f'MA_Distance_{window}')

        # Gap and Shadow features with a fixed window
        definitions.append('HL_Gap')
        definitions.append('OC_Gap')
        definitions.append('Upper_Shadow')
        definitions.append('Lower_Shadow')
        definitions.append('Body')
        definitions.append('Gap_Volatility')
        
        return definitions

    def _calc_pos_vh(self, df: pd.DataFrame, window: int, col: str) -> pd.Series:
        high_max = df['High'].rolling(window=window).max()
        pos_vh = df[col] / high_max.replace(0, 1e-9)
        return pos_vh.rolling(window=window).rank(pct=True)

    def _calc_low_pos(self, df: pd.DataFrame, window: int) -> pd.Series:
        close_max = df['Close'].rolling(window=window).max()
        low_pos = df['Low'] / close_max.replace(0, 1e-9)
        return low_pos.rolling(window=window).rank(pct=True)

    def _calc_ma_distance(self, df: pd.DataFrame, window: int, hp: Hyperparameters) -> pd.Series:
        # 確保 SMA 存在
        if f'SMA_{window}' not in df.columns:
            df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()

        ma_dist = ((df['Close'] - df[f'SMA_{window}']) / df[f'SMA_{window}'].replace(0, 1e-9)).abs()
        return self._bollinger_normalize(ma_dist.diff(), window=hp.bollinger_norm_window, k=hp.bollinger_norm_k)

    def _bollinger_normalize(self, series: pd.Series, window: int = 20, k: float = 2.0) -> pd.Series:
        mid = series.rolling(window).mean()
        std = series.rolling(window).std()
        upper = mid + k * std
        lower = mid - k * std
        band_width = upper - lower
        band_width = band_width.replace(0, 1e-9)
        position = (series - lower) / band_width
        return position.clip(0, 1)
