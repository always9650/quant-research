import pandas as pd
import numpy as np
from typing import List 
from modules.params import Hyperparameters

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

class DataProcessor:
    """
    數據處理類，用於將原始金融時間序列數據轉換為適合強化學習的特徵。
    作為一個端到端的特徵提取管道，專注生成強化學習所需的特定類型特徵。
    """
    
    def __init__(self, hyperparameters: Hyperparameters):
        """
        初始化 DataProcessor 類
        
        Args:
            hyperparameters: 超參數實例，包含 window_sizes 和 normalize_method
        """
        self.hyperparameters = hyperparameters
        self.window_sizes = hyperparameters.window_sizes
        self.normalize_method = hyperparameters.normalize_method
        self.feature_columns = []
        
        # 計算新增特徵列數
        # 計算新增特徵列數
        # 這裡假設 Volume 列總是存在於輸入數據中，如果不是，則需要更動態的判斷
        
        # 每個 window_size 的特徵數量
        # Technical: SMA, STD, BB_Upper, BB_Lower, BB_Width, BB_Position, RSI (7)
        # Price: Open_Position_vH, Low_Position_vH, Close_Position_vH, Low_Position_, MA_Distance_ (5)
        # Statistical: Skew, Kurt, Autocorr, Z_Score (4)
        num_features_per_window = 7 + 5 + 4 
        
        # 每個 window_size 的 Volume 相關特徵數量
        # Volume: VWAP, VWAP_Distance, Volume_Position (3)
        num_volume_features_per_window = 3 
        
        # 固定特徵數量 (不隨 window_size 變化)
        # Technical: MACD_Hist, ATR_14, CCI_14, Momentum (4)
        # Price: Return_{1,5,10,20} (4), HL_Gap, OC_Gap, Upper_Shadow, Lower_Shadow, Body (5)
        num_fixed_features = 4 + 4 + 5 
        
        # 固定 Volume 相關特徵數量
        # Volume: Volatility, Volume_Change (2)
        num_fixed_volume_features = 1 + 1 
        
        self.num_features = (
            len(self.window_sizes) * (num_features_per_window + num_volume_features_per_window) +
            num_fixed_features +
            num_fixed_volume_features
        )
    def bollinger_normalize(self, series: pd.Series, window: int = 20, k: float = 2.0) -> pd.Series:
        """
        對一個時間序列進行布林帶歸一化處理，回傳 0~1 之間的位置值。
        Args:
            series (pd.Series): 要處理的技術指標資料
            window (int): 計算布林帶中軌的移動平均視窗
            k (float): 上下軌道的標準差乘數

        Returns:
            pd.Series: 轉換後的布林帶相對位置（0~1）
        """
        mid = series.rolling(window).mean()
        std = series.rolling(window).std()

        upper = mid + k * std
        lower = mid - k * std

        band_width = upper - lower
        band_width = band_width.replace(0, 1e-9) # 避免除以零

        position = (series - lower) / band_width
        return position.clip(0, 1)  # 限制在 0~1 範圍內
        
    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        處理原始數據，計算特徵
        
        Args:
            df: 包含 Open, High, Low, Close 的 pandas DataFrame
            
        Returns:
            處理後的 pandas DataFrame
        """
        # 將所有欄位名稱的首字母大寫
        df.columns = [col.capitalize() for col in df.columns]
       
        required_columns = ['Open', 'High', 'Low', 'Close']
        if not all(col in df.columns for col in required_columns):
            raise ValueError(f"DataFrame 必須包含以下列: {required_columns}")
        
        df_processed = df.copy()

        date_col = None
        if 'Date' in df_processed.columns:
            date_col = df_processed['Date'].copy()
        
        df_processed = self._calculate_technical_indicators(df_processed)
        df_processed = self._calculate_price_features(df_processed)
        df_processed = self._calculate_statistical_features(df_processed)
        df_processed = self._normalize_features(df_processed)

        # 移除不穩定的中間特徵
        cols_to_drop = []
        for window in self.window_sizes:
            cols_to_drop.extend([
                f'SMA_{window}', f'STD_{window}', 
                f'BB_Upper_{window}', f'BB_Lower_{window}'
            ])
        df_processed = df_processed.drop(columns=cols_to_drop, errors='ignore')
        
        warmup_period = 2 * max(self.window_sizes) 
        df_processed = df_processed.iloc[warmup_period:]
        df_processed = df_processed.ffill().fillna(0)
        
        df_processed.reset_index(drop=True, inplace=True)
        
        if date_col is not None:
            df_processed['Date'] = date_col.iloc[max(self.window_sizes):].reset_index(drop=True)
            new_order = ['Date'] + [col for col in df_processed.columns if col != 'Date']
            df_processed = df_processed[new_order] 

        # 保存特徵列名，不包含原始 OHLCV 和 Date 列
        self.feature_columns = [col for col in df_processed.columns.tolist() if col not in required_columns + ['Date']]
        
        return df_processed
    
    def _calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        計算技術指標
        """
        # --- 提前計算 ATR 和 NATR 供後續使用 ---
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR_14'] = true_range.rolling(window=14).mean()
        df['NATR_14'] = (df['ATR_14'] / df['Close']).replace([np.inf, -np.inf], np.nan).ffill()

        # --- 第七次改進：引入自適應波動率特徵 ---
        atr_sma_100 = df['ATR_14'].rolling(window=100, min_periods=1).mean().replace(0, 1e-9)
        df['ATR_Ratio'] = df['ATR_14'] / atr_sma_100

        # --- 第十次改進：引入波動率衝擊特徵 ---
        atr_ratio_sma_200 = df['ATR_Ratio'].rolling(window=200, min_periods=1).mean()
        df['Volatility_Shock'] = (df['ATR_Ratio'] - atr_ratio_sma_200) / df['ATR_14'].replace(0, 1e-9)

        # --- 第五次改進：相對化波動率特徵的基準 ---
        long_term_natr_mean = df['NATR_14'].rolling(window=100, min_periods=1).mean().replace(0, 1e-9)

        for window in self.window_sizes:
            df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
            df[f'STD_{window}'] = df['Close'].rolling(window=window).std()
            df[f'BB_Upper_{window}'] = df[f'SMA_{window}'] + 2 * df[f'STD_{window}']
            df[f'BB_Lower_{window}'] = df[f'SMA_{window}'] - 2 * df[f'STD_{window}']
            
            # 使用 long_term_natr_mean 相對化 BB_Width
            bb_width_raw = (df[f'BB_Upper_{window}'] - df[f'BB_Lower_{window}']) / df[f'SMA_{window}']
            df[f'BB_Width_{window}'] = bb_width_raw / long_term_natr_mean

            # Rank Transform for BB_Position
            bb_pos = (df['Close'] - df[f'BB_Lower_{window}']) / (df[f'BB_Upper_{window}'] - df[f'BB_Lower_{window}'])
            df[f'BB_Position_{window}'] = bb_pos.rolling(window=window).rank(pct=True)
            
            delta = df['Close'].diff()
            gain = delta.where(delta > 0, 0).rolling(window=window).mean()
            loss = -delta.where(delta < 0, 0).rolling(window=window).mean()
            rs = gain / loss.replace(0, 1e-9) # 避免除以零
            df[f'RSI_{window}'] = 100 - (100 / (1 + rs))
            df[f'RSI_{window}'] = df[f'RSI_{window}'] / 100
            
            # 新增 RSI 動量
            if window == 20:
                df['RSI_Momentum_20'] = df['RSI_20'].diff()
                # --- 第十次改進：引入動量變動率特徵 ---
                df['Momentum_Acceleration'] = df['RSI_Momentum_20'].diff()

        # --- 第五次改進：交互化 BB_Position ---
        if 'RSI_Momentum_20' in df.columns:
            for window in self.window_sizes:
                df[f'BB_Position_Momentum_{window}'] = df[f'BB_Position_{window}'] * df['RSI_Momentum_20']

        # --- 第六次改進：波動率特徵轉換為相對排名 ---
        if 20 in self.window_sizes and 100 in self.window_sizes:
            vol_ratio = df['STD_20'] / df['STD_100'].replace(0, 1e-9)
            # 使用長週期（例如252天）的百分位排名
            df['Volatility_Ratio'] = vol_ratio.rolling(window=252, min_periods=1).rank(pct=True)

        ema12 = df['Close'].ewm(span=12, adjust=False).mean()
        ema26 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = ema12 - ema26
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

        df['MACD_Hist'] = self.bollinger_normalize(df['MACD_Hist'])
        df = df.drop(columns=['MACD', 'MACD_Signal'])

        # ATR 和 NATR 的計算已移至函數開頭
        
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        mean_dev = np.abs(typical_price - typical_price.rolling(window=14).mean()).rolling(window=14).mean()
        df['CCI_14'] = (typical_price - typical_price.rolling(window=14).mean()) / (0.015 * mean_dev)
        df['CCI_14'] = self.bollinger_normalize(df['CCI_14'])
        
        # --- 第六次改進：動量特徵應用自適應歸一化 ---
        momentum_raw = df['Close'].pct_change(periods=10)
        rolling_mean = momentum_raw.rolling(window=100, min_periods=1).mean()
        rolling_std = momentum_raw.rolling(window=100, min_periods=1).std().replace(0, 1e-9)
        df['Momentum'] = (momentum_raw - rolling_mean) / rolling_std

        # --- 第九次改進：引入市場狀態過濾動量 ---
        sma_200 = df['Close'].rolling(window=200, min_periods=1).mean()
        bull_regime = df['Close'] > sma_200
        bear_regime = df['Close'] < sma_200
        
        df['Momentum_Bull_Regime'] = df['Momentum'] * bull_regime
        df['Momentum_Bear_Regime'] = df['Momentum'] * bear_regime
        
        if 'Volume' in df.columns:
            df['Volatility'] = df['Close'].rolling(window=20).std() / df['Close'].rolling(window=20).mean()
        
        return df
    
    def _calculate_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        計算價格特徵
        """
        for window in [1, 5, 10, 20]:
            # 改為計算絕對回報率
            df[f'Return_{window}'] = df['Close'].pct_change(periods=window).abs()
        
        for window in self.window_sizes:
            # --- 倉位特徵: 應用百分位排名轉換 ---
            open_pos_vh = df['Open'] / df['High'].rolling(window=window).max()
            df[f'Open_Position_vH{window}'] = open_pos_vh.rolling(window=window).rank(pct=True)

            low_pos_vh = df['Low'] / df['High'].rolling(window=window).max()
            df[f'Low_Position_vH{window}'] = low_pos_vh.rolling(window=window).rank(pct=True)

            close_pos_vh = df['Close'] / df['High'].rolling(window=window).max()
            df[f'Close_Position_vH{window}'] = close_pos_vh.rolling(window=window).rank(pct=True)

            low_pos = df['Low'] / df['Close'].rolling(window=window).max()
            df[f'Low_Position_{window}'] = low_pos.rolling(window=window).rank(pct=True)
        
        for window in self.window_sizes:
            # Differencing for MA_Distance
            if f'SMA_{window}' not in df.columns:
                df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
            ma_dist = ((df['Close'] - df[f'SMA_{window}']) / df[f'SMA_{window}']).abs()
            df[f'MA_Distance_{window}'] = ma_dist.diff()

        # --- 第九次改進：K線形態特徵應用滾動窗口百分位排名 ---
        df['HL_Gap'] = (df['High'] - df['Low']).rolling(window=50).rank(pct=True)
        df['OC_Gap'] = (df['Close'] - df['Open']).rolling(window=50).rank(pct=True)
        df['Upper_Shadow'] = (df['High'] - df[['Open', 'Close']].max(axis=1)).rolling(window=50).rank(pct=True)
        df['Lower_Shadow'] = (df[['Open', 'Close']].min(axis=1) - df['Low']).rolling(window=50).rank(pct=True)
        df['Body'] = abs(df['Close'] - df['Open']).rolling(window=50).rank(pct=True)
        
        # 在所有價格特徵計算完畢後進行布林帶歸一化
        # 首先歸一化 ATR_14 和 NATR_14 本身
        df['ATR_14'] = self.bollinger_normalize(df['ATR_14'])
        df['NATR_14'] = self.bollinger_normalize(df['NATR_14'])
        
        for window in self.window_sizes:
            if f'MA_Distance_{window}' in df.columns:
                df[f'MA_Distance_{window}'] = self.bollinger_normalize(df[f'MA_Distance_{window}'])
        # 由於K線形態特徵已轉換為百分位排名，不再需要額外的布林帶歸一化
        # df['HL_Gap'] = self.bollinger_normalize(df['HL_Gap']) 
        # df['OC_Gap'] = self.bollinger_normalize(df['OC_Gap']) 
        # df['Upper_Shadow'] = self.bollinger_normalize(df['Upper_Shadow']) 
        # df['Lower_Shadow'] = self.bollinger_normalize(df['Lower_Shadow']) 
        # df['Body'] = self.bollinger_normalize(df['Body']) 
        
        if 'Volume' in df.columns:
            df['Volume_Change'] = df['Volume'].pct_change()
            for window in self.window_sizes:
                df[f'VWAP_{window}'] = (df['Close'] * df['Volume']).rolling(window=window).sum() / df['Volume'].rolling(window=window).sum()
                df[f'VWAP_Distance_{window}'] = (df['Close'] - df[f'VWAP_{window}']) / df[f'VWAP_{window}']
            
            for window in self.window_sizes:
                df[f'Volume_Position_{window}'] = df['Volume'] / df['Volume'].rolling(window=window).max()
                df[f'Volume_Position_{window}'] = self.bollinger_normalize(df[f'Volume_Position_{window}']) 
                df[f'VWAP_{window}'] = self.bollinger_normalize(df[f'VWAP_{window}']) 
                df[f'VWAP_Distance_{window}'] = self.bollinger_normalize(df[f'VWAP_Distance_{window}']) 

        return df
    
    def _calculate_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        計算統計特徵
        """
        returns = df['Close'].pct_change()

        for window in self.window_sizes:
            # --- Winsorization and high-order stats calculation ---
            def winsorize_and_skew(x):
                if pd.isna(x).all(): return np.nan
                q = np.nanquantile(x, [0.05, 0.95])
                x_clipped = np.clip(x, q[0], q[1])
                return pd.Series(x_clipped).skew()

            def winsorize_and_kurt(x):
                if pd.isna(x).all(): return np.nan
                q = np.nanquantile(x, [0.05, 0.95])
                x_clipped = np.clip(x, q[0], q[1])
                return pd.Series(x_clipped).kurt()

            skew_raw = returns.rolling(window=window).apply(winsorize_and_skew, raw=True)
            kurt_raw = returns.rolling(window=window).apply(winsorize_and_kurt, raw=True)

            # --- 第五次改進：狀態化高階統計特徵 ---
            long_term_window = 250
            skew_q_02 = skew_raw.rolling(window=long_term_window, min_periods=1).quantile(0.2)
            skew_q_08 = skew_raw.rolling(window=long_term_window, min_periods=1).quantile(0.8)
            df[f'Skew_State_{window}'] = 0
            df.loc[skew_raw > skew_q_08, f'Skew_State_{window}'] = 1
            df.loc[skew_raw < skew_q_02, f'Skew_State_{window}'] = -1
            
            kurt_q_02 = kurt_raw.rolling(window=long_term_window, min_periods=1).quantile(0.2)
            kurt_q_08 = kurt_raw.rolling(window=long_term_window, min_periods=1).quantile(0.8)
            df[f'Kurt_State_{window}'] = 0
            df.loc[kurt_raw > kurt_q_08, f'Kurt_State_{window}'] = 1
            df.loc[kurt_raw < kurt_q_02, f'Kurt_State_{window}'] = -1

            # --- 第七次改進：將自相關性狀態化 ---
            autocorr = df['Close'].rolling(window=window).apply(
                lambda x: x.autocorr(lag=1) if len(x.dropna()) > 1 else np.nan
            )
            df[f'Autocorr_State_{window}'] = 0
            df.loc[autocorr > 0.1, f'Autocorr_State_{window}'] = 1
            df.loc[autocorr < -0.1, f'Autocorr_State_{window}'] = -1

            # --- 第六次改進：特徵化自相關性的不穩定性 (保留) ---
            if window == 20:
                # 計算 autocorr_20 在長窗口（100週期）內的滾動標準差
                df['Autocorr_20_Stability'] = autocorr.rolling(window=100, min_periods=1).std()
        
        for window in self.window_sizes:
            # Rank Transform for Z_Score
            z_score = (df['Close'] - df['Close'].rolling(window=window).mean()) / df['Close'].rolling(window=window).std()
            df[f'Z_Score_{window}'] = z_score.rolling(window=window).rank(pct=True)

        # --- 第五次改進：交互化 Z_Score ---
        if 'RSI_Momentum_20' in df.columns:
            for window in self.window_sizes:
                df[f'Z_Score_Momentum_{window}'] = df[f'Z_Score_{window}'] * df['RSI_Momentum_20']
        
        # --- 第九次改進：新增赫斯特指數 ---
        df['Hurst_100'] = df['Close'].rolling(window=100).apply(_calculate_hurst_exponent, raw=True)

        # --- 第十次改進：創建市場結構交互特徵 ---
        # 1. 將 Hurst 指數離散化
        df['Hurst_State'] = 0
        df.loc[df['Hurst_100'] > 0.1, 'Hurst_State'] = 1
        df.loc[df['Hurst_100'] < -0.1, 'Hurst_State'] = -1
        
        # 2. 創建交互特徵
        # 確保交互的特徵已經存在
        required_interaction_cols = ['Momentum', 'HL_Gap', 'OC_Gap']
        if all(col in df.columns for col in required_interaction_cols):
            df['Momentum_x_Hurst'] = df['Momentum'] * df['Hurst_State']
            df['HL_Gap_x_Hurst'] = df['HL_Gap'] * df['Hurst_State']
            df['OC_Gap_x_Hurst'] = df['OC_Gap'] * df['Hurst_State']
        
        # 移除中間狀態特徵，只保留交互後的結果
        df = df.drop(columns=['Hurst_State'], errors='ignore')

        return df
    
    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        標準化特徵
        """
        price_cols = ['Open', 'High', 'Low', 'Close']
        date_col = None
        if 'Date' in df.columns:
            date_col = df['Date'].copy()
        
        df_normalized = pd.DataFrame(index=df.index)
        
        for col in price_cols:
            df_normalized[col] = df[col]
        
        for col in df.columns:
            if col in price_cols or col == 'Date':
                continue
                
            if 'RSI_' in col or 'BB_Position_' in col or 'BB_Width_' in col: # 這些特徵已經在 [0,1] 範圍內
                df_normalized[col] = df[col]
                continue
                
            if self.normalize_method == 'zscore':
                mean = df[col].rolling(window=max(self.window_sizes)).mean()
                std = df[col].rolling(window=max(self.window_sizes)).std()
                df_normalized[col] = (df[col] - mean) / (std + 1e-8)
            elif self.normalize_method == 'minmax':
                min_val = df[col].rolling(window=max(self.window_sizes)).min()
                max_val = df[col].rolling(window=max(self.window_sizes)).max()
                df_normalized[col] = (df[col] - min_val) / (max_val - min_val + 1e-8)
            elif self.normalize_method == 'tanh':
                mean = df[col].rolling(window=max(self.window_sizes)).mean()
                std = df[col].rolling(window=max(self.window_sizes)).std()
                df_normalized[col] = np.tanh((df[col] - mean) / (std + 1e-8))
        
        for col in df_normalized.columns:
            if col not in price_cols and col != 'Date':
                df_normalized[col] = np.clip(df_normalized[col], -3, 3)
        
        if date_col is not None:
            df_normalized['Date'] = date_col
        
        return df_normalized
    
    def get_feature_columns(self) -> List[str]:
        """
        獲取特徵列名
        """
        return self.feature_columns

# 範例使用
if __name__ == "__main__":
    # 創建一個模擬的 OHLCV DataFrame
    data = {
        'Date': pd.to_datetime(['2023-01-01', '2023-01-02', '2023-01-03', '2023-01-04', '2023-01-05', '2023-01-06', '2023-01-07', '2023-01-08', '2023-01-09', '2023-01-10', '2023-01-11', '2023-01-12', '2023-01-13', '2023-01-14', '2023-01-15', '2023-01-16', '2023-01-17', '2023-01-18', '2023-01-19', '2023-01-20', '2023-01-21', '2023-01-22', '2023-01-23', '2023-01-24', '2023-01-25', '2023-01-26', '2023-01-27', '2023-01-28', '2023-01-29', '2023-01-30', '2023-01-31', '2023-02-01', '2023-02-02', '2023-02-03', '2023-02-04', '2023-02-05', '2023-02-06', '2023-02-07', '2023-02-08', '2023-02-09', '2023-02-10', '2023-02-11', '2023-02-12', '2023-02-13', '2023-02-14', '2023-02-15', '2023-02-16', '2023-02-17', '2023-02-18', '2023-02-19', '2023-02-20', '2023-02-21', '2023-02-22', '2023-02-23', '2023-02-24', '2023-02-25', '2023-02-26', '2023-02-27', '2023-02-28', '2023-03-01']),
        'Open': np.random.rand(60) * 100 + 100,
        'High': np.random.rand(60) * 10 + 195,
        'Low': np.random.rand(60) * 10 + 180,
        'Close': np.random.rand(60) * 15 + 185,
        'Volume': np.random.randint(1000, 5000, 60)
    }
    df_raw = pd.DataFrame(data)
    # 模擬缺失值
    df_raw.loc[5, 'Close'] = np.nan 
    df_raw.loc[10, 'Volume'] = np.nan 

    # 測試 DataProcessor
    print("--- 測試 DataProcessor ---")
    from modules.params import Hyperparameters # 重新導入 Hyperparameters
    hp = Hyperparameters()
    processor = DataProcessor(hyperparameters=hp)
    df_processed = processor.process(df_raw.copy())
    print("\n--- 處理後的數據 (前5行) ---")
    print(df_processed.head())
    print(f"處理後的數據形狀: {df_processed.shape}")
    print(f"特徵列: {processor.get_feature_columns()[:5]}...") # 顯示前5個特徵列

    print("\n--- 測試 Z-score 標準化 ---")
    hp_zscore = Hyperparameters(normalize_method='zscore')
    processor_zscore = DataProcessor(hyperparameters=hp_zscore)
    df_processed_zscore = processor_zscore.process(df_raw.copy())
    print(df_processed_zscore.head())

    print("\n--- 測試 Tanh 標準化 ---")
    hp_tanh = Hyperparameters(normalize_method='tanh')
    processor_tanh = DataProcessor(hyperparameters=hp_tanh)
    df_processed_tanh = processor_tanh.process(df_raw.copy())
    print(df_processed_tanh.head())
