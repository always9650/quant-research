import pandas as pd
import numpy as np
from scipy.interpolate import CubicSpline
from modules.params import Hyperparameters 

class DataAugmentation:
    def __init__(self, hyperparameters: Hyperparameters):
        self.hyperparameters = hyperparameters

    def augment_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        隨機套用資料增生功能。
        """
        augmented_df = df.copy()

        if not self.hyperparameters.enable_data_augmentation:
            return augmented_df

        augmented_df.columns = [col.lower() for col in augmented_df.columns]

        hp = self.hyperparameters
        prob = hp.augmentation_prob

        # 隨機決定是否套用隨機噪音
        if np.random.rand() < prob:
            noise_level = np.random.uniform(hp.noise_level_range[0], hp.noise_level_range[1])
            augmented_df = self._add_random_noise(augmented_df, noise_level)

        # 隨機決定是否套用時間平移
        if np.random.rand() < prob:
            shift_range = np.random.randint(hp.time_shift_range[0], hp.time_shift_range[1])
            augmented_df = self._time_shift(augmented_df, shift_range)

        # 隨機決定是否套用價格反轉
        if np.random.rand() < prob:
            augmented_df = self._price_flip(augmented_df)

        # 隨機決定是否套用隨機縮放
        if np.random.rand() < prob:
            scale_lower = np.random.uniform(hp.scale_down_range[0], hp.scale_down_range[1])
            scale_upper = np.random.uniform(hp.scale_up_range[0], hp.scale_up_range[1])
            scale_range = (scale_lower, scale_upper)
            augmented_df = self._random_scale(augmented_df, scale_range)

        # # 隨機決定是否套用時間序列變形
        # if np.random.rand() < 0.5: # 50% 機率套用
        #     sigma = np.random.uniform(0.05, 0.15)
        #     augmented_df = self._time_series_warp(augmented_df, sigma)

        return augmented_df

    def _ensure_high_low_order(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        翻轉後需要重新調整 high 和 low，確保 high > low
        """
        if 'high' in df.columns and 'low' in df.columns:
            df['high'], df['low'] = df[['low', 'high']].max(axis=1), df[['low', 'high']].min(axis=1)
        return df

    def _add_random_noise(self, df: pd.DataFrame, noise_level: float) -> pd.DataFrame:
        """
        在 OHLCV 數據中添加隨機噪音。
        """
        df_copy = df.copy()
        price_cols = ['open', 'high', 'low', 'close']
        volume_col = 'volume'

        for col in price_cols:
            if col in df_copy.columns:
                noise = np.random.normal(0, df_copy[col].std() * noise_level, df_copy[col].shape)
                df_copy[col] += noise
                # 確保價格不會變成負數
                df_copy[col] = df_copy[col].apply(lambda x: max(0, x))

        if volume_col in df_copy.columns:
            noise = np.random.normal(0, df_copy[volume_col].std() * noise_level, df_copy[volume_col].shape)
            df_copy[volume_col] += noise
            # 確保成交量不會變成負數
            df_copy[volume_col] = df_copy[volume_col].apply(lambda x: max(0, x))
        return self._ensure_high_low_order(df_copy)

    def _time_shift(self, df: pd.DataFrame, shift_range: int) -> pd.DataFrame:
        """
        對時間序列數據進行隨機時間平移。
        """
        df_copy = df.copy()
        shift_by = np.random.randint(-shift_range, shift_range + 1)
        if shift_by == 0:
            return df_copy
        
        # 確保日期時間索引存在且是 datetime 類型
        if not isinstance(df_copy.index, pd.DatetimeIndex):
            if 'date' in df_copy.columns:
                df_copy['date'] = pd.to_datetime(df_copy['date'])
                df_copy = df_copy.set_index('date')
            else:
                raise ValueError("DataFrame 必須有 datetime 索引或 'date' 列才能進行時間平移。")

        # 推斷時間頻率
        if len(df_copy) >= 2:
            inferred_freq = df_copy.index[1] - df_copy.index[0]
        else:
            # 如果數據點不足，設定一個預設頻率，例如 1 分鐘
            # 或者根據實際情況拋出錯誤
            inferred_freq = pd.Timedelta(minutes=1) 
            # raise ValueError("DataFrame 數據點不足，無法推斷時間頻率。")

        # 創建一個新的日期時間索引
        new_index = df_copy.index + (inferred_freq * shift_by)
        
        # 使用 shift 方法進行時間平移，並填充因平移產生的 NaN 值
        # shift 方法會根據 inferred_freq 進行時間軸上的移動
        shifted_df = df_copy.shift(periods=shift_by, freq=inferred_freq)
        
        # 填充缺失值，先向前填充，再向後填充
        # 確保所有 NaN 值都被處理，以保持數據完整性
        shifted_df = shifted_df.ffill().bfill()
        shifted_df = shifted_df.reset_index()
        return shifted_df


    def _price_flip(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        對價格走勢數據進行反轉，模擬趨勢反轉。
        """
        df_copy = df.copy()
        price_cols = ['open', 'high', 'low', 'close']
        
        range = df.open.max() + df.open.min()
        for col in price_cols:
            df_copy[col] = 2 * range - df[col]
        
        return self._ensure_high_low_order(df_copy)

    def _random_scale(self, df: pd.DataFrame, scale_range: tuple) -> pd.DataFrame:
        """
        對 OHLCV 數據進行隨機縮放。
        """
        df_copy = df.copy()
        scale_factor = np.random.uniform(scale_range[0], scale_range[1])
        
        price_cols = ['open', 'high', 'low', 'close']
        volume_col = 'volume'

        for col in price_cols:
            if col in df_copy.columns:
                df_copy[col] *= scale_factor
        
        if volume_col in df_copy.columns:
            df_copy[volume_col] *= scale_factor
            df_copy[volume_col] = df_copy[volume_col].apply(lambda x: max(0, x)) # 確保成交量非負
        
        return self._ensure_high_low_order(df_copy)

    def _time_series_warp(self, df: pd.DataFrame, sigma: float) -> pd.DataFrame:
        """
        透過時間序列變形，模擬不同的市場節奏。
        使用 CubicSpline 進行平滑變形。
        """
        df_copy = df.copy()
        
        # 確保 DataFrame 有足夠的數據點進行插值
        if len(df_copy) < 4: # CubicSpline 需要至少4個點
            return df_copy

        time_steps = np.arange(len(df_copy))
        
        # 生成隨機的控制點，用於定義時間扭曲
        # 這裡簡化為在時間軸上添加隨機擾動
        # 實際應用中可能需要更複雜的控制點生成邏輯
        warp_factor = np.random.normal(loc=1.0, scale=sigma, size=len(df_copy))
        warped_time_steps = time_steps * warp_factor
        
        # 將扭曲的時間步長限制在原始範圍內
        warped_time_steps = np.clip(warped_time_steps, time_steps.min(), time_steps.max())
        
        # 使用 CubicSpline 對每個數值列進行插值
        for col in df_copy.columns:
            if pd.api.types.is_numeric_dtype(df_copy[col]):
                # 創建一個新的時間軸，並將原始數據插值到這個新的時間軸上
                # 這裡的實現是將原始數據點映射到扭曲的時間點上
                # 更常見的作法是定義一個新的時間軸，然後將原始數據插值到新軸上
                # 為了簡化，這裡直接使用扭曲的時間步長作為新的 x 軸
                
                # 確保 x 軸是單調遞增的
                sorted_indices = np.argsort(warped_time_steps)
                x_sorted = warped_time_steps[sorted_indices]
                y_sorted = df_copy[col].iloc[sorted_indices]

                # 移除重複的 x 值，否則 CubicSpline 會報錯
                unique_x, unique_indices = np.unique(x_sorted, return_index=True)
                unique_y = y_sorted.iloc[unique_indices]

                if len(unique_x) >= 2: # CubicSpline 需要至少2個不同的點
                    # 使用原始時間步長作為新的插值點
                    cs = CubicSpline(unique_x, unique_y)
                    df_copy[col] = cs(time_steps)
                else:
                    # 如果沒有足夠的唯一點，則無法進行插值，保持原樣
                    pass
        
        return df_copy
