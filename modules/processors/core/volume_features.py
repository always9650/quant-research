import pandas as pd
import numpy as np
from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters

class VolumeFeatures(BaseFeatureGroup):
    
    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        if 'Volume' not in df.columns:
            return df

        df['Volatility'] = df['Close'].rolling(20).std() / df['Close'].rolling(20).mean()
        df['Volume_Change'] = df['Volume'].pct_change()
        
        for window in hp.window_sizes:
            df[f'VWAP_Distance_{window}'] = self._calc_vwap_distance(df, window=window)
            df[f'Volume_Position_{window}'] = self._calc_volume_position(df, window=window)
            
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        """
        Dynamically defines the feature list based on hyperparameters,
        mimicking the logic from the legacy DataProcessor.
        """
        definitions = ['Volatility', 'Volume_Change']

        for window in hp.window_sizes:
            definitions.append(f'VWAP_Distance_{window}')
            definitions.append(f'Volume_Position_{window}')

        return definitions

    def _bollinger_normalize(self, series: pd.Series, window: int = 20, k: float = 2.0) -> pd.Series:
        mid = series.rolling(window).mean()
        std = series.rolling(window).std()
        upper = mid + k * std
        lower = mid - k * std
        band_width = upper - lower
        band_width = band_width.replace(0, 1e-9)
        position = (series - lower) / band_width
        return position.clip(0, 1)

    def _calc_vwap_distance(self, df: pd.DataFrame, window: int) -> pd.Series:
        vwap = (df['Close'] * df['Volume']).rolling(window=window).sum() / df['Volume'].rolling(window=window).sum().replace(0, 1e-9)
        vwap_distance = (df['Close'] - vwap) / vwap.replace(0, 1e-9)
        return self._bollinger_normalize(vwap_distance)

    def _calc_volume_position(self, df: pd.DataFrame, window: int) -> pd.Series:
        vol_max = df['Volume'].rolling(window=window).max()
        vol_pos = df['Volume'] / vol_max.replace(0, 1e-9)
        return self._bollinger_normalize(vol_pos)