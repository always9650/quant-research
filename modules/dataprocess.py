import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple

class DataProcessor:
    """
    數據處理類，用於將原始金融時間序列數據轉換為適合強化學習的特徵。
    作為一個端到端的特徵提取管道，專注生成強化學習所需的特定類型特徵。
    """
    
    def __init__(self, window_sizes: List[int] = [20, 50, 100], 
                 use_talib: bool = True, # 雖然目前未使用 talib，但保留此參數以供未來擴展
                 normalize_method: str = 'zscore'):
        """
        初始化 DataProcessor 類
        
        Args:
            window_sizes: 用於計算技術指標的時間窗口列表
            use_talib: 是否使用 talib 庫計算技術指標 (目前未實現，保留以供未來擴展)
            normalize_method: 標準化方法，可選 'zscore', 'minmax', 'tanh'
        """
        self.window_sizes = window_sizes
        self.use_talib = use_talib
        self.normalize_method = normalize_method
        self.feature_columns = []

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

        # 避免除以零
        band_width = upper - lower
        band_width = band_width.replace(0, 1e-9)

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
        # 檢查必要的列
        required_columns = ['Open', 'High', 'Low', 'Close']
        if not all(col in df.columns for col in required_columns):
            raise ValueError(f"DataFrame 必須包含以下列: {required_columns}")
        
        # 複製數據以避免修改原始數據
        df_processed = df.copy()
        
        # 保存日期列（如果存在）
        date_col = None
        if 'Date' in df_processed.columns:
            date_col = df_processed['Date'].copy()
        
        # 計算技術指標
        df_processed = self._calculate_technical_indicators(df_processed)
        
        # 計算價格特徵
        df_processed = self._calculate_price_features(df_processed)
        
        # 計算統計特徵
        df_processed = self._calculate_statistical_features(df_processed)
        
        # 標準化特徵
        df_processed = self._normalize_features(df_processed)
        
        # 處理 NaN 值
        # 由於 rolling window 的特性，前 max(self.window_sizes) 行會是 NaN
        # 這裡移除這些行，然後用前一個有效值填充，再用 0 填充剩餘的 NaN
        df_processed = df_processed.iloc[max(self.window_sizes):]
        df_processed = df_processed.ffill().fillna(0)
        
        # 重置索引
        df_processed.reset_index(drop=True, inplace=True)
        
        # 如果有日期列，添加回去
        if date_col is not None:
            # 確保日期列的長度與處理後的 df_processed 匹配
            df_processed['Date'] = date_col.iloc[max(self.window_sizes):].reset_index(drop=True)
            new_order = ['Date'] + [col for col in df_processed.columns if col != 'Date']
            df_processed = df_processed[new_order] 
            
        # 保存特徵列名
        # 保留原始的 OHLCV 列
        self.feature_columns = [col for col in df_processed.columns.tolist()]
        
        return df_processed
    
    def _calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        計算技術指標
        
        Args:
            df: 原始 DataFrame
            
        Returns:
            添加了技術指標的 DataFrame
        """
        # 布林帶指標
        for window in self.window_sizes:
            # 計算移動平均
            df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
            
            # 計算標準差
            df[f'STD_{window}'] = df['Close'].rolling(window=window).std()
            
            # 計算布林帶上下軌
            df[f'BB_Upper_{window}'] = df[f'SMA_{window}'] + 2 * df[f'STD_{window}']
            df[f'BB_Lower_{window}'] = df[f'SMA_{window}'] - 2 * df[f'STD_{window}']
            
            # 計算布林帶寬度
            df[f'BB_Width_{window}'] = (df[f'BB_Upper_{window}'] - df[f'BB_Lower_{window}']) / df[f'SMA_{window}']
            
            # 計算價格在布林帶中的位置
            df[f'BB_Position_{window}'] = (df['Close'] - df[f'BB_Lower_{window}']) / (df[f'BB_Upper_{window}'] - df[f'BB_Lower_{window}'])
            
            # 計算 RSI
            delta = df['Close'].diff()
            gain = delta.where(delta > 0, 0).rolling(window=window).mean()
            loss = -delta.where(delta < 0, 0).rolling(window=window).mean()
            rs = gain / loss
            df[f'RSI_{window}'] = 100 - (100 / (1 + rs))
            
            # 標準化 RSI 到 [0, 1]
            df[f'RSI_{window}'] = df[f'RSI_{window}'] / 100
        
        # MACD
        ema12 = df['Close'].ewm(span=12, adjust=False).mean() 
        ema26 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = ema12 - ema26
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

        df['MACD_Hist'] = self.bollinger_normalize(df['MACD_Hist'])
        df.drop(columns=['MACD', 'MACD_Signal'])

        # ATR (平均真實範圍) - 簡化版本
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR_14'] = true_range.rolling(window=14).mean()

        df['ATR_14'] = self.bollinger_normalize(df['ATR_14'])
        
        # CCI (商品通道指數) - 簡化版本
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        mean_dev = np.abs(typical_price - typical_price.rolling(window=14).mean()).rolling(window=14).mean()
        df['CCI_14'] = (typical_price - typical_price.rolling(window=14).mean()) / (0.015 * mean_dev)
        
        df['CCI_14'] = self.bollinger_normalize(df['CCI_14'])
        
        # 動量指標
        df['Momentum'] = df['Close'].pct_change(periods=10)
        
        if 'Volatility' in df.columns:
            # 波動率指標
            df['Volatility'] = df['Close'].rolling(window=20).std() / df['Close'].rolling(window=20).mean()
        
        return df
    
    def _calculate_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        計算價格特徵
        
        Args:
            df: 原始 DataFrame
            
        Returns:
            添加了價格特徵的 DataFrame
        """
        # 價格變化率
        for window in [1, 5, 10, 20]:
            df[f'Return_{window}'] = df['Close'].pct_change(periods=window)
        
        # 價格相對位置
        for window in self.window_sizes:
            # 最高價與開盤、低點、收盤相對位置
            df[f'Open_Position_vH{window}'] = df['Open'] / df['High'].rolling(window=window).max()
            df[f'Low_Position_vH{window}'] = df['Low'] / df['High'].rolling(window=window).max()
            df[f'Close_Position_vH{window}'] = df['Close'] / df['High'].rolling(window=window).max()

            # 最高收盤與低點相對位置
            df[f'Low_Position_{window}'] = df['Low'] / df['Close'].rolling(window=window).max()
        
        # 價格與移動平均的差距
        for window in self.window_sizes:
            # 確保 SMA_{window} 欄位存在
            if f'SMA_{window}' in df.columns:
                df[f'MA_Distance_{window}'] = (df['Close'] - df[f'SMA_{window}']) / df[f'SMA_{window}']
            else:
                # 如果 SMA_{window} 不存在，則先計算
                df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
                df[f'MA_Distance_{window}'] = (df['Close'] - df[f'SMA_{window}']) / df[f'SMA_{window}']
                df[f'MA_Distance_{window}'] = self.bollinger_normalize(df['MA_Distance_{window}']) 
        
        # 高低價差距
        df['HL_Gap'] = (df['High'] - df['Low']) / df['Close']
        df[f'HL_Gap'] = self.bollinger_normalize(df['HL_Gap']) 
        
        # 開盤收盤價差距
        df['OC_Gap'] = (df['Close'] - df['Open']) / df['Open']
        df[f'OC_Gap'] = self.bollinger_normalize(df['OC_Gap']) 

        # K線形態特徵
        df['Upper_Shadow'] = (df['High'] - df[['Open', 'Close']].max(axis=1)) / df['Close']
        df[f'Upper_Shadow'] = self.bollinger_normalize(df['Upper_Shadow']) 
        df['Lower_Shadow'] = (df[['Open', 'Close']].min(axis=1) - df['Low']) / df['Close']
        df[f'Lower_Shadow'] = self.bollinger_normalize(df['Lower_Shadow']) 
        df['Body'] = abs(df['Close'] - df['Open']) / df['Close']
        df[f'Body'] = self.bollinger_normalize(df['Body']) 
        
        # 如果有成交量數據，添加成交量特徵
        if 'Volume' in df.columns:
            # 成交量變化率
            df['Volume_Change'] = df['Volume'].pct_change()
            
            # 成交量相對位置
            for window in self.window_sizes:
                df[f'Volume_Position_{window}'] = df['Volume'] / df['Volume'].rolling(window=window).max()
                df[f'Volume_Position_{window}'] = self.bollinger_normalize(df['Volume_Position_{window}']) 
            # 成交量加權平均價格 (VWAP)
            for window in self.window_sizes:
                df[f'VWAP_{window}'] = (df['Close'] * df['Volume']).rolling(window=window).sum() / df['Volume'].rolling(window=window).sum()
                df[f'VWAP_Distance_{window}'] = (df['Close'] - df[f'VWAP_{window}']) / df[f'VWAP_{window}']
                df[f'VWAP_{window}'] = self.bollinger_normalize(df['VWAP_{window}']) 
                df[f'VWAP_Distance_{window}'] = self.bollinger_normalize(df['VWAP_Distance_{window}']) 

        return df
    
    def _calculate_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        計算統計特徵
        
        Args:
            df: 原始 DataFrame
            
        Returns:
            添加了統計特徵的 DataFrame
        """
        # 滾動統計量
        for window in self.window_sizes:
            # 偏度
            df[f'Skew_{window}'] = df['Close'].rolling(window=window).skew().pct_change(periods=1, fill_method=None)
            
            # 峰度
            df[f'Kurt_{window}'] = df['Close'].rolling(window=window).kurt().pct_change(periods=1, fill_method=None)
            
            # 自相關
            df[f'Autocorr_{window}'] = df['Close'].rolling(window=window).apply(
                lambda x: x.autocorr(lag=1) if len(x.dropna()) > 1 else np.nan # 使用 np.nan 處理不足以計算的情況
            )
        
        # Z-score
        for window in self.window_sizes:
            df[f'Z_Score_{window}'] = (df['Close'] - df['Close'].rolling(window=window).mean()) / df['Close'].rolling(window=window).std()
        
        return df
    
    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        標準化特徵
        
        Args:
            df: 原始 DataFrame
            
        Returns:
            標準化後的 DataFrame
        """
        # 保留原始價格列和日期列
        price_cols = ['Open', 'High', 'Low', 'Close']
        date_col = None
        if 'Date' in df.columns:
            date_col = df['Date'].copy()
        
        # 創建新的 DataFrame 來存儲標準化後的特徵
        df_normalized = pd.DataFrame(index=df.index)
        
        # 添加原始價格列
        for col in price_cols:
            df_normalized[col] = df[col]
        
        # 標準化其他特徵
        for col in df.columns:
            if col in price_cols or col == 'Date':
                continue
                
            # 跳過已經標準化的特徵（如 RSI）
            if 'RSI_' in col:
                df_normalized[col] = df[col]
                continue
                
            # 根據選擇的方法標準化特徵
            if self.normalize_method == 'zscore':
                # Z-score 標準化
                mean = df[col].rolling(window=max(self.window_sizes)).mean()
                std = df[col].rolling(window=max(self.window_sizes)).std()
                df_normalized[col] = (df[col] - mean) / (std + 1e-8) # 避免除以零
            elif self.normalize_method == 'minmax':
                # Min-Max 標準化
                min_val = df[col].rolling(window=max(self.window_sizes)).min()
                max_val = df[col].rolling(window=max(self.window_sizes)).max()
                df_normalized[col] = (df[col] - min_val) / (max_val - min_val + 1e-8)
            elif self.normalize_method == 'tanh':
                # Tanh 標準化
                mean = df[col].rolling(window=max(self.window_sizes)).mean()
                std = df[col].rolling(window=max(self.window_sizes)).std()
                df_normalized[col] = np.tanh((df[col] - mean) / (std + 1e-8))
        
        # 限制極端值
        for col in df_normalized.columns:
            if col not in price_cols and col != 'Date':
                df_normalized[col] = np.clip(df_normalized[col], -3, 3)
        
        # 如果有日期列，添加回去
        if date_col is not None:
            df_normalized['Date'] = date_col
        
        return df_normalized
    
    def get_feature_columns(self) -> List[str]:
        """
        獲取特徵列名
        
        Returns:
            特徵列名列表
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
    processor = DataProcessor(window_sizes=[10, 20, 30], normalize_method='minmax')
    df_processed = processor.process(df_raw.copy())
    print("\n--- 處理後的數據 (前5行) ---")
    print(df_processed.head())
    print(f"處理後的數據形狀: {df_processed.shape}")
    print(f"特徵列: {processor.get_feature_columns()[:5]}...") # 顯示前5個特徵列

    print("\n--- 測試 Z-score 標準化 ---")
    processor_zscore = DataProcessor(window_sizes=[10, 20, 30], normalize_method='zscore')
    df_processed_zscore = processor_zscore.process(df_raw.copy())
    print(df_processed_zscore.head())

    print("\n--- 測試 Tanh 標準化 ---")
    processor_tanh = DataProcessor(window_sizes=[10, 20, 30], normalize_method='tanh')
    df_processed_tanh = processor_tanh.process(df_raw.copy())
    print(df_processed_tanh.head())

    print("\n--- 構建狀態向量 ---")
    # 模擬帳戶信息
    mock_account_info = {"cash": 9500.0, "position": 0.5, "portfolio_value": 19500.0}
    
    # 將 df_processed 設置為 DatetimeIndex 以便 build_state_vector 使用
    df_processed_with_index = df_processed.set_index('Date')

    # 選擇一個存在於 df_processed_with_index 索引中的時間戳
    if not df_processed_with_index.empty:
        # 選擇一個足夠靠後的時間戳，確保所有指標都已計算
        # 由於 process 方法會移除前 max(window_sizes) 行，所以索引會變短
        # 這裡選擇倒數第二個時間戳，確保有足夠的數據
        current_ts = df_processed_with_index.index[-2] 
        state_vector = processor.build_state_vector(df_processed_with_index, mock_account_info, current_ts)
        print(f"構建的狀態向量: {state_vector[:5]}... (前5個元素)")
    else:
        print("特徵工程後的 DataFrame 為空，無法構建狀態向量。")
