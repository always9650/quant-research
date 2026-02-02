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
        self.enable_hour_minute_features = hyperparameters.enable_hour_minute_features
        self.enable_second_feature = hyperparameters.enable_second_feature
        self.feature_columns = []
        self.feature_definitions = {}
        self._define_features()
        
        self.num_columns = len(self.feature_definitions)
        # 動態決定 warmup_period
        required_windows = [p.get('window', 0) for p in self.feature_definitions.values() if 'window' in p]
        self.warmup_period = max(required_windows) if required_windows else 20
        
    def _define_features(self):
        """
        定義所有可能的特徵及其計算方法。
        每個特徵定義為一個字典，包含：
        - func: 計算特徵的函數。
        - params: 傳遞給函數的參數。
        - inputs: 函數需要的輸入欄位。
        """
        self.feature_definitions = {}

        # --- 技術指標 ---
        for window in self.window_sizes:
            self.feature_definitions[f'BB_Width_{window}'] = {
                'func': self._calc_bb_width, 'params': {'window': window}, 'inputs': ['Close', 'NATR_14_long_term_mean']
            }
            self.feature_definitions[f'BB_Position_{window}'] = {
                'func': self._calc_bb_position, 'params': {'window': window}, 'inputs': ['Close']
            }
            self.feature_definitions[f'RSI_{window}'] = {
                'func': self._calc_rsi, 'params': {'window': window}, 'inputs': ['Close']
            }

        if 20 in self.window_sizes:
            self.feature_definitions['RSI_20'] = {
                'func': self._calc_rsi, 'params': {'window': 20}, 'inputs': ['Close']
            }
            self.feature_definitions['RSI_Momentum_20'] = {
                'func': lambda df, **p: df['RSI_20'].diff(), 'params': {}, 'inputs': ['RSI_20']
            }
            self.feature_definitions['Momentum_Acceleration'] = {
                'func': lambda df, **p: df['RSI_Momentum_20'].diff(), 'params': {}, 'inputs': ['RSI_Momentum_20']
            }
            
        for window in self.window_sizes:
            if 20 in self.window_sizes:
                 self.feature_definitions[f'BB_Position_Momentum_{window}'] = {
                    'func': lambda df, **p: df[f'BB_Position_{window}'] * df['RSI_Momentum_20'], 
                    'params': {'window': window}, 
                    'inputs': [f'BB_Position_{window}', 'RSI_Momentum_20']
                }

        if 20 in self.window_sizes and 100 in self.window_sizes:
            self.feature_definitions['Volatility_Ratio'] = {
                'func': self._calc_volatility_ratio, 'params': {}, 'inputs': ['Close']
            }

        self.feature_definitions['Momentum'] = {
            'func': lambda df, **p: df['Close'].pct_change(periods=10).rolling(window=252, min_periods=1).rank(pct=True),
            'params': {}, 'inputs': ['Close']
        }
        self.feature_definitions['Momentum_Bull_Regime'] = {
            'func': lambda df, **p: df['Momentum'] * (df['Close'] > df['Close'].rolling(window=200, min_periods=1).mean()),
            'params': {}, 'inputs': ['Momentum', 'Close']
        }
        self.feature_definitions['Momentum_Bear_Regime'] = {
            'func': lambda df, **p: df['Momentum'] * (df['Close'] < df['Close'].rolling(window=200, min_periods=1).mean()),
            'params': {}, 'inputs': ['Momentum', 'Close']
        }

        # --- 價格特徵 ---
        for window in [1, 5, 10, 20]:
            self.feature_definitions[f'Return_{window}'] = {
                'func': lambda df, window: df['Close'].pct_change(periods=window).abs(),
                'params': {'window': window}, 'inputs': ['Close']
            }

        for window in self.window_sizes:
            for col in ['Open', 'Low', 'Close']:
                self.feature_definitions[f'{col}_Position_vH{window}'] = {
                    'func': self._calc_pos_vh, 'params': {'window': window, 'col': col}, 'inputs': [col, 'High']
                }
            self.feature_definitions[f'Low_Position_{window}'] = {
                'func': self._calc_low_pos, 'params': {'window': window}, 'inputs': ['Low', 'Close']
            }
            self.feature_definitions[f'MA_Distance_{window}'] = {
                'func': self._calc_ma_distance, 'params': {'window': window}, 'inputs': ['Close']
            }

        self.feature_definitions['HL_Gap'] = {'func': lambda df, **p: (df['High'] - df['Low']).rolling(50).rank(pct=True), 'params': {}, 'inputs': ['High', 'Low']}
        self.feature_definitions['OC_Gap'] = {'func': lambda df, **p: (df['Close'] - df['Open']).rolling(50).rank(pct=True), 'params': {}, 'inputs': ['Close', 'Open']}
        self.feature_definitions['Upper_Shadow'] = {'func': lambda df, **p: (df['High'] - df[['Open', 'Close']].max(axis=1)).rolling(50).rank(pct=True), 'params': {}, 'inputs': ['High', 'Open', 'Close']}
        self.feature_definitions['Lower_Shadow'] = {'func': lambda df, **p: (df[['Open', 'Close']].min(axis=1) - df['Low']).rolling(50).rank(pct=True), 'params': {}, 'inputs': ['Open', 'Close', 'Low']}
        self.feature_definitions['Body'] = {'func': lambda df, **p: abs(df['Close'] - df['Open']).rolling(50).rank(pct=True), 'params': {}, 'inputs': ['Close', 'Open']}
        self.feature_definitions['Gap_Volatility'] = {'func': lambda df, **p: (df['High'] - df['Low']).rolling(50).std(), 'params': {}, 'inputs': ['High', 'Low']}
        
        # --- 統計特徵 ---
        for window in self.window_sizes:
            self.feature_definitions[f'Skew_State_{window}'] = {'func': self._calc_skew_state, 'params': {'window': window}, 'inputs': ['Close']}
            self.feature_definitions[f'Kurt_State_{window}'] = {'func': self._calc_kurt_state, 'params': {'window': window}, 'inputs': ['Close']}
            self.feature_definitions[f'Autocorr_State_{window}'] = {'func': self._calc_autocorr_state, 'params': {'window': window}, 'inputs': ['Close']}
        
        if 20 in self.window_sizes:
            self.feature_definitions['Autocorr_State_20'] = {'func': self._calc_autocorr_state, 'params': {'window': 20}, 'inputs': ['Close']}
            self.feature_definitions['Autocorr_20_Stability'] = {'func': lambda df, **p: df['Autocorr_State_20'].diff().diff(), 'params': {}, 'inputs': ['Autocorr_State_20']}
            
        self.feature_definitions['Hurst_100'] = {'func': lambda df, **p: df['Close'].rolling(100).apply(_calculate_hurst_exponent, raw=True), 'params': {}, 'inputs': ['Close']}
        
        # 互動特徵
        self.feature_definitions['Momentum_x_Hurst'] = {'func': lambda df, **p: df['Momentum'] * self._calc_hurst_state(df), 'params': {}, 'inputs': ['Momentum', 'Close']}
        self.feature_definitions['HL_Gap_x_Hurst'] = {'func': lambda df, **p: df['HL_Gap'] * self._calc_hurst_state(df), 'params': {}, 'inputs': ['HL_Gap', 'Close']}
        self.feature_definitions['OC_Gap_x_Hurst'] = {'func': lambda df, **p: df['OC_Gap'] * self._calc_hurst_state(df), 'params': {}, 'inputs': ['OC_Gap', 'Close']}
        
        # Volume features will be added dynamically in the process method.
        
        # --- 時間特徵 ---
        self.feature_definitions['weekday'] = {
            'func': lambda df, **p: df['Date'].dt.weekday / 6.0, 'params': {}, 'inputs': ['Date']
        }
        if self.enable_hour_minute_features:
            self.feature_definitions['hour'] = {
                'func': lambda df, **p: df['Date'].dt.hour / 23.0, 'params': {}, 'inputs': ['Date']
            }
            self.feature_definitions['minute'] = {
                'func': lambda df, **p: df['Date'].dt.minute / 59.0, 'params': {}, 'inputs': ['Date']
            }
        if self.enable_second_feature:
            self.feature_definitions['second'] = {
                'func': lambda df, **p: df['Date'].dt.second / 59.0, 'params': {}, 'inputs': ['Date']
            }

        self.num_columns = len(self.feature_definitions)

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
        
    def process(self, df: pd.DataFrame, feature_list: List[str] = None) -> pd.DataFrame:
        """
        處理原始數據，計算特徵
        
        Args:
            df: 包含 Open, High, Low, Close 的 pandas DataFrame
            feature_list (List[str], optional): 要計算的特徵列表。如果為 None，則計算所有已定義的特徵。
            
        Returns:
            處理後的 pandas DataFrame
        """
        df.columns = [col.capitalize() for col in df.columns]
        required_columns = ['Open', 'High', 'Low', 'Close']
        if not all(col in df.columns for col in required_columns):
            raise ValueError(f"DataFrame 必須包含以下列: {required_columns}")

        df_processed = df.copy()
        
        # 動態添加 Volume 特徵
        if 'Volume' in df_processed.columns:
            vol_defs = {}
            vol_defs['Volatility'] = {'func': lambda df, **p: df['Close'].rolling(20).std() / df['Close'].rolling(20).mean(), 'params': {}, 'inputs': ['Close']}
            vol_defs['Volume_Change'] = {'func': lambda df, **p: df['Volume'].pct_change(), 'params': {}, 'inputs': ['Volume']}
            for window in self.window_sizes:
                vol_defs[f'VWAP_Distance_{window}'] = {'func': self._calc_vwap_distance, 'params': {'window': window}, 'inputs': ['Close', 'Volume']}
                vol_defs[f'Volume_Position_{window}'] = {'func': self._calc_volume_position, 'params': {'window': window}, 'inputs': ['Volume']}
            self.feature_definitions.update(vol_defs)
        
        # 決定要計算的特徵
        features_to_calc = feature_list if feature_list is not None else list(self.feature_definitions.keys())

        # 預先計算共用指標
        self._precompute_shared_indicators(df_processed)

        # 建立一個有序的計算列表，處理簡單的依賴關係
        ordered_features = []
        calculated_features = set(df_processed.columns)

        # 簡單的拓撲排序
        for _ in range(len(features_to_calc)):
            for feature_name in features_to_calc:
                if feature_name in ordered_features or feature_name not in self.feature_definitions:
                    continue
                
                deps = self.feature_definitions[feature_name].get('inputs', [])
                if all(dep in calculated_features for dep in deps):
                    ordered_features.append(feature_name)
                    calculated_features.add(feature_name)

        # 迭代計算請求的特徵
        for feature_name in ordered_features:
            definition = self.feature_definitions[feature_name]
            func = definition['func']
            params = definition['params']
            
            try:
                df_processed[feature_name] = func(df_processed, **params)
            except Exception as e:
                print(f"Error calculating feature '{feature_name}': {e}")
                df_processed[feature_name] = np.nan

        # 正規化所有計算出的特徵
        df_processed = self._normalize_features(df_processed)

        # 移除預熱期數據
        df_processed = df_processed.iloc[self.warmup_period:].ffill().fillna(0)
        df_processed.reset_index(drop=True, inplace=True)

        if 'Date' in df.columns:
            df_processed['Date'] = df['Date'].iloc[self.warmup_period:].reset_index(drop=True)
            cols = df_processed.columns.tolist()
            if 'Date' in cols:
                cols.remove('Date')
            df_processed = df_processed[['Date'] + cols]
        
        # 保存最終的特徵欄位
        self.feature_columns = [col for col in features_to_calc if col in df_processed.columns]
        
        # 只保留最終需要的欄位
        final_cols_to_keep = required_columns + self.feature_columns
        if 'Date' in df_processed.columns:
            final_cols_to_keep.insert(0, 'Date')
        
        return df_processed[final_cols_to_keep]
    
    def _precompute_shared_indicators(self, df: pd.DataFrame):
        """預先計算多個特徵會用到的共用指標"""
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR_14'] = true_range.rolling(window=14).mean()
        df['NATR_14'] = (df['ATR_14'] / df['Close']).replace([np.inf, -np.inf], np.nan).ffill()
        df['NATR_14_long_term_mean'] = df['NATR_14'].rolling(window=100, min_periods=1).mean().replace(0, 1e-9)
        df['Returns'] = df['Close'].pct_change()
        
        for window in self.window_sizes:
            df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
            df[f'STD_{window}'] = df['Close'].rolling(window=window).std()
            df[f'BB_Upper_{window}'] = df[f'SMA_{window}'] + 2 * df[f'STD_{window}']
            df[f'BB_Lower_{window}'] = df[f'SMA_{window}'] - 2 * df[f'STD_{window}']

    def _calc_bb_width(self, df: pd.DataFrame, window: int) -> pd.Series:
        bb_width_raw = (df[f'BB_Upper_{window}'] - df[f'BB_Lower_{window}']) / df[f'SMA_{window}']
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
        return rsi / 100

    def _calc_volatility_ratio(self, df: pd.DataFrame) -> pd.Series:
        vol_ratio = df['STD_20'] / df['STD_100'].replace(0, 1e-9)
        return vol_ratio.rolling(window=252, min_periods=1).rank(pct=True)

    def _calc_pos_vh(self, df: pd.DataFrame, window: int, col: str) -> pd.Series:
        pos_vh = df[col] / df['High'].rolling(window=window).max()
        return pos_vh.rolling(window=window).rank(pct=True)

    def _calc_low_pos(self, df: pd.DataFrame, window: int) -> pd.Series:
        low_pos = df['Low'] / df['Close'].rolling(window=window).max()
        return low_pos.rolling(window=window).rank(pct=True)

    def _calc_ma_distance(self, df: pd.DataFrame, window: int) -> pd.Series:
        ma_dist = ((df['Close'] - df[f'SMA_{window}']) / df[f'SMA_{window}']).abs()
        return self.bollinger_normalize(ma_dist.diff())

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

    def _calc_vwap_distance(self, df: pd.DataFrame, window: int) -> pd.Series:
        vwap = (df['Close'] * df['Volume']).rolling(window=window).sum() / df['Volume'].rolling(window=window).sum()
        vwap_distance = (df['Close'] - vwap) / vwap
        return self.bollinger_normalize(vwap_distance)

    def _calc_volume_position(self, df: pd.DataFrame, window: int) -> pd.Series:
        vol_pos = df['Volume'] / df['Volume'].rolling(window=window).max()
        return self.bollinger_normalize(vol_pos)
    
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
