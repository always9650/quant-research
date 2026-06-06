import pandas as pd
import numpy as np
from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters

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
                # B8: use per-window BB_Position (was hard-coded BB_Position_100 → three
                # identical columns + KeyError when 100 not in window_sizes) (audit B8)
                df[f'BB_Position_Momentum_{window}'] = df[f'BB_Position_{window}'] * df['RSI_Momentum_20']

        if 20 in hp.window_sizes and 100 in hp.window_sizes:
            df['Volatility_Ratio'] = self._calc_volatility_ratio(df, hp)

        df['Momentum'] = df['Close'].pct_change(periods=10).rolling(window=hp.long_rank_window, min_periods=1).rank(pct=True)
        
        # 依賴 Momentum 和 SMA 的特徵
        # B10/D3: trend-MA window named config (was hard-coded 200), market-agnostic, default 200
        regime_ma = hp.momentum_regime_ma_window
        df['Momentum_Bull_Regime'] = df['Momentum'] * (df['Close'] > df['Close'].rolling(window=regime_ma, min_periods=1).mean())
        df['Momentum_Bear_Regime'] = df['Momentum'] * (df['Close'] < df['Close'].rolling(window=regime_ma, min_periods=1).mean())
        
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        """
        Dynamically defines the feature list based on hyperparameters,
        mimicking the logic from the legacy DataProcessor.
        """
        definitions = []

        # Basic indicators based on window_sizes
        for window in hp.window_sizes:
            definitions.append(f'BB_Width_{window}')
            definitions.append(f'BB_Position_{window}')
            definitions.append(f'RSI_{window}')

        # Momentum features that depend on window size 20 being present
        if 20 in hp.window_sizes:
            # The legacy processor might add RSI_20 even if it's already in the list
            # from the loop above. Using a set and converting back to a list handles this.
            # However, for 1-to-1 replication of feature order, we can check.
            if f'RSI_20' not in definitions:
                 definitions.append(f'RSI_20')
            definitions.append('RSI_Momentum_20')
            definitions.append('Momentum_Acceleration')

        # Interaction features
        if 20 in hp.window_sizes:
            for window in hp.window_sizes:
                definitions.append(f'BB_Position_Momentum_{window}')

        # Volatility Ratio
        if 20 in hp.window_sizes and 100 in hp.window_sizes:
            definitions.append('Volatility_Ratio')

        # General Momentum and its regime-based variations
        definitions.append('Momentum')
        definitions.append('Momentum_Bull_Regime')
        definitions.append('Momentum_Bear_Regime')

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

    def _calc_volatility_ratio(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.Series:
        # Assumes STD_20 and STD_100 are pre-computed.
        vol_ratio = df['STD_20'] / df['STD_100'].replace(0, 1e-9)
        return vol_ratio.rolling(window=hp.long_rank_window, min_periods=1).rank(pct=True)
