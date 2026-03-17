import pandas as pd
import numpy as np
from modules.base_processor import BaseFeatureGroup, Hyperparameters

class TechnicalIndicators(BaseFeatureGroup):
    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        
        # --- 技術指標 ---
        # Note: All shared indicators like SMA, STD, BBands are expected to be pre-computed
        # by the main orchestrator (RealTimeDataProcessor).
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
                # 指定 BB_Position_100 是前代模型限制。
                df[f'BB_Position_Momentum_{window}'] = df[f'BB_Position_100'] * df['RSI_Momentum_20']

        if 20 in hp.window_sizes and 100 in hp.window_sizes:
            df['Volatility_Ratio'] = self._calc_volatility_ratio(df)

        df['Momentum'] = df['Close'].pct_change(periods=10).rolling(window=252, min_periods=1).rank(pct=True)
        
        # 依賴 Momentum 和 SMA 的特徵
        df['Momentum_Bull_Regime'] = df['Momentum'] * (df['Close'] > df['Close'].rolling(window=200, min_periods=1).mean())
        df['Momentum_Bear_Regime'] = df['Momentum'] * (df['Close'] < df['Close'].rolling(window=200, min_periods=1).mean())
        
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> dict:
        definitions = {}
        # Basic indicators
        for window in hp.window_sizes:
            definitions[f'BB_Width_{window}'] = {'source': 'BB', 'window': window}
            definitions[f'BB_Position_{window}'] = {'source': 'BB_Pos', 'window': window}
            definitions[f'RSI_{window}'] = {'source': 'RSI', 'window': window}

        # Momentum features based on a fixed window
        if 20 in hp.window_sizes:
            # RSI_Momentum_20 = RSI_20.diff() -> needs RSI_20, which has window 20. diff() adds 1.
            definitions['RSI_Momentum_20'] = {'source': 'RSI', 'window': 20 + 1}
            # Momentum_Acceleration = RSI_Momentum_20.diff() -> needs one more step
            definitions['Momentum_Acceleration'] = {'source': 'RSI', 'window': 20 + 2}

        # Interaction features
        for window in hp.window_sizes:
            if 20 in hp.window_sizes:
                # Depends on BB_Position_window (window) and RSI_Momentum_20 (21)
                required_window = max(window, 20 + 1)
                definitions[f'BB_Position_Momentum_{window}'] = {'source': 'Interaction', 'window': required_window}

        # Volatility Ratio
        if 20 in hp.window_sizes and 100 in hp.window_sizes:
            # Depends on STD_20 and STD_100, and a rolling rank of 252
            required_window = max(100, 252) # 100 for STD_100, 252 for the rank
            definitions['Volatility_Ratio'] = {'source': 'Volatility', 'window': required_window}
        
        # General Momentum
        # pct_change(10).rolling(252) -> needs 10 + 252 -1 = 261
        definitions['Momentum'] = {'source': 'Momentum', 'window': 10 + 252 - 1}

        # Regime-based Momentum
        # Depends on Momentum (261) and a 200-period SMA
        required_window = max(10 + 252 - 1, 200)
        definitions['Momentum_Bull_Regime'] = {'source': 'Momentum', 'window': required_window}
        definitions['Momentum_Bear_Regime'] = {'source': 'Momentum', 'window': required_window}

        return definitions

    def _calc_bb_width(self, df: pd.DataFrame, window: int) -> pd.Series:
        # Assumes NATR_14_long_term_mean, BB_Upper, BB_Lower, and SMA are pre-computed.
        bb_width_raw = (df[f'BB_Upper_{window}'] - df[f'BB_Lower_{window}']) / df[f'SMA_{window}'].replace(0, 1e-9)
        return bb_width_raw / df['NATR_14_long_term_mean']

    def _calc_bb_position(self, df: pd.DataFrame, window: int) -> pd.Series:
        bb_pos = (df['Close'] - df[f'BB_Lower_{window}']) / (df[f'BB_Upper_{window}'] - df[f'BB_Lower_{window}'])
        return bb_pos.rolling(window=window).rank(pct=True)

    def _calc_rsi(self, df: pd.DataFrame, window: int) -> pd.Series:
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=window).mean()
        loss = -delta.where(delta < 0, 0).rolling(window=window).mean()
        rs = gain / loss.replace(0, 1e-9)
        rsi = 100 - (100 / (1 + rs))
        return rsi / 100  # 與 ex_dataprocess.py 保持一致

    def _calc_volatility_ratio(self, df: pd.DataFrame) -> pd.Series:
        # Assumes STD_20 and STD_100 are pre-computed.
        vol_ratio = df['STD_20'] / df['STD_100'].replace(0, 1e-9)
        return vol_ratio.rolling(window=252, min_periods=1).rank(pct=True)
