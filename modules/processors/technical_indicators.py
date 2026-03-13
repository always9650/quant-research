import pandas as pd
import numpy as np
from modules.base_processor import BaseFeatureGroup, Hyperparameters

class TechnicalIndicators(BaseFeatureGroup):
    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        
        # --- 預計算共用指標 ---
        # 這些是在 ex_dataprocess 中預先計算的，這裡也需要
        for window in hp.window_sizes:
            df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
            df[f'STD_{window}'] = df['Close'].rolling(window=window).std()
            df[f'BB_Upper_{window}'] = df[f'SMA_{window}'] + 2 * df[f'STD_{window}']
            df[f'BB_Lower_{window}'] = df[f'SMA_{window}'] - 2 * df[f'STD_{window}']

        # --- 技術指標 ---
        for window in hp.window_sizes:
            df[f'BB_Width_{window}'] = self._calc_bb_width(df, window=window)
            df[f'BB_Position_{window}'] = self._calc_bb_position(df, window=window)
            df[f'RSI_{window}'] = self._calc_rsi(df, window=window)

        if 20 in hp.window_sizes:
            # 確保 RSI_20 已計算
            if 'RSI_20' not in df.columns:
                df['RSI_20'] = self._calc_rsi(df, window=20)
            df['RSI_Momentum_20'] = df['RSI_20'].diff()
            df['Momentum_Acceleration'] = df['RSI_Momentum_20'].diff()
        
        for window in hp.window_sizes:
            if 20 in hp.window_sizes and 'RSI_Momentum_20' in df.columns:
                 df[f'BB_Position_Momentum_{window}'] = df[f'BB_Position_{window}'] * df['RSI_Momentum_20']

        if 20 in hp.window_sizes and 100 in hp.window_sizes:
            df['Volatility_Ratio'] = self._calc_volatility_ratio(df)

        df['Momentum'] = df['Close'].pct_change(periods=10).rolling(window=252, min_periods=1).rank(pct=True)
        
        # 依賴 Momentum 和 SMA 的特徵
        df['Momentum_Bull_Regime'] = df['Momentum'] * (df['Close'] > df['Close'].rolling(window=200, min_periods=1).mean())
        df['Momentum_Bear_Regime'] = df['Momentum'] * (df['Close'] < df['Close'].rolling(window=200, min_periods=1).mean())
        
        return df

    def _calc_bb_width(self, df: pd.DataFrame, window: int) -> pd.Series:
        # 確保依賴的 NATR 存在 (通常在主 processor 中預計算)
        if 'NATR_14_long_term_mean' not in df.columns:
            # 臨時計算，理想情況下由主 processor 提供
            high_low = df['High'] - df['Low']
            high_close = np.abs(df['High'] - df['Close'].shift())
            low_close = np.abs(df['Low'] - df['Close'].shift())
            ranges = pd.concat([high_low, high_close, low_close], axis=1)
            true_range = np.max(ranges, axis=1)
            df['ATR_14'] = true_range.rolling(window=14).mean()
            df['NATR_14'] = (df['ATR_14'] / df['Close']).replace([np.inf, -np.inf], np.nan).ffill()
            df['NATR_14_long_term_mean'] = df['NATR_14'].rolling(window=100, min_periods=1).mean().replace(0, 1e-9)

        bb_width_raw = (df[f'BB_Upper_{window}'] - df[f'BB_Lower_{window}']) / df[f'SMA_{window}'].replace(0, 1e-9)
        return bb_width_raw / df['NATR_14_long_term_mean']

    def _calc_bb_position(self, df: pd.DataFrame, window: int) -> pd.Series:
        bb_width = (df[f'BB_Upper_{window}'] - df[f'BB_Lower_{window}']).replace(0, 1e-9)
        bb_pos = (df['Close'] - df[f'BB_Lower_{window}']) / bb_width
        return bb_pos.rolling(window=window).rank(pct=True)

    def _calc_rsi(self, df: pd.DataFrame, window: int) -> pd.Series:
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=window).mean()
        loss = -delta.where(delta < 0, 0).rolling(window=window).mean()
        rs = gain / loss.replace(0, 1e-9)
        rsi = 100 - (100 / (1 + rs))
        return rsi / 100  # 與 ex_dataprocess.py 保持一致

    def _calc_volatility_ratio(self, df: pd.DataFrame) -> pd.Series:
        # 確保 STD_20 和 STD_100 已計算
        if 'STD_20' not in df.columns:
            df['STD_20'] = df['Close'].rolling(window=20).std()
        if 'STD_100' not in df.columns:
            df['STD_100'] = df['Close'].rolling(window=100).std()
            
        vol_ratio = df['STD_20'] / df['STD_100'].replace(0, 1e-9)
        return vol_ratio.rolling(window=252, min_periods=1).rank(pct=True)
