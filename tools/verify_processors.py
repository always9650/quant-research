import pandas as pd
import numpy as np

from modules.params import Hyperparameters
from modules.dataprocess import DataProcessor as LegacyDataProcessor
from modules.processors.realtime_dataprocessor import RealTimeDataProcessor

def create_dummy_data(rows: int = 2000) -> pd.DataFrame:
    """Creates a dummy OHLCV DataFrame for testing."""
    data = {
        'Date': pd.date_range('2023-01-01', periods=rows, freq='1h'),
        'Open': np.random.rand(rows) * 100 + 100,
        'High': np.random.rand(rows) * 10 + 195,
        'Low': np.random.rand(rows) * 10 + 180,
        'Close': np.random.rand(rows) * 15 + 185,
        # 'Volume': np.random.randint(1000, 5000, rows)
    }
    df = pd.DataFrame(data)
    # Simulate some missing values to test robustness
    df.loc[5, 'Close'] = np.nan
    # df.loc[10, 'Volume'] = np.nan
    df['Close'] = df['Close'].ffill()
    # df['Volume'] = df['Volume'].ffill()
    
    # Explicitly set the Date type to ensure consistency before processing
    df['Date'] = pd.to_datetime(df['Date'], unit='s')
    return df

def run_verification():
    """
    Verifies that the new RealTimeDataProcessor produces output identical
    to the LegacyDataProcessor.
    """
    print("--- 驗證程序啟動 ---")
    
    # 1. 準備數據和處理器
    hp = Hyperparameters()
    df_raw = create_dummy_data()

    legacy_processor = LegacyDataProcessor(hyperparameters=hp)
    realtime_processor = RealTimeDataProcessor(hp=hp)
    
    # 2. 處理數據
    print("使用 LegacyDataProcessor 處理數據...")
    df_legacy = legacy_processor.process(df_raw.copy())
    
    print("使用 RealTimeDataProcessor 處理數據...")
    df_realtime = realtime_processor.process(df_raw.copy())
    
    # 3. 進行比較
    print("\n--- 驗證結果 ---")
    
    # 檢查1: 比較欄位列表是否完全相同
    legacy_cols = df_legacy.columns.tolist()
    realtime_cols = df_realtime.columns.tolist()
    
    print(f"Legacy Processor 欄位數: {len(legacy_cols)}")
    print(f"RealTime Processor 欄位數: {len(realtime_cols)}")
    
    if legacy_cols == realtime_cols:
        print("✅ 成功: 欄位列表和順序完全一致。")
    else:
        print("❌ 失敗: 欄位列表或順序不匹配。")
        # 找出差異
        missing_in_realtime = set(legacy_cols) - set(realtime_cols)
        extra_in_realtime = set(realtime_cols) - set(legacy_cols)
        if missing_in_realtime:
            print(f"   - RealTime版缺失的欄位: {missing_in_realtime}")
        if extra_in_realtime:
            print(f"   - RealTime版多出的欄位: {extra_in_realtime}")
        
        # 如果只是順序不同
        if not missing_in_realtime and not extra_in_realtime:
             for i, (col1, col2) in enumerate(zip(legacy_cols, realtime_cols)):
                if col1 != col2:
                    print(f"   - 在索引 {i} 處順序不匹配: Legacy is '{col1}', RealTime is '{col2}'")
                    break
        return

    # 檢查2: 比較 DataFrame 形狀 (註解掉，因為 warmup period 不同會導致行數不同)
    if df_legacy.shape == df_realtime.shape:
        print(f"✅ 成功: DataFrame 形狀一致 ({df_legacy.shape})。")
    else:
        print(f"⚠️ 注意: DataFrame 形狀不匹配。 Legacy: {df_legacy.shape}, RealTime: {df_realtime.shape}")
        print("   (這可能是由於 warmup period 不同造成的，將繼續比較數據交集部分)")

    # 檢查3: 比較數值 (以 Date 為基準對齊後比較交集)
    try:
        # 將 Date 設置為索引以進行對齊
        df_legacy_aligned = df_legacy.set_index('Date')
        df_realtime_aligned = df_realtime.set_index('Date')

        # 獲取共同的索引（日期）
        common_dates = df_legacy_aligned.index.intersection(df_realtime_aligned.index)
        print(f"找到 {len(common_dates)} 個共同的時間點進行比較。")

        if len(common_dates) == 0:
            print("❌ 失敗: 沒有共同的日期可以進行比較。")
            return

        # 篩選出共同的部分
        legacy_common = df_legacy_aligned.loc[common_dates]
        realtime_common = df_realtime_aligned.loc[common_dates]

        numeric_cols = legacy_common.select_dtypes(include=np.number).columns.tolist()
        
        # 重新檢查對齊後的 shape
        if legacy_common.shape == realtime_common.shape:
            print(f"✅ 成功: 對齊後的數據框形狀一致 ({legacy_common.shape})。")
        else:
            print(f"❌ 失敗: 對齊後的數據框形狀不匹配。 Legacy: {legacy_common.shape}, RealTime: {realtime_common.shape}")
            return

        are_values_close = np.allclose(legacy_common[numeric_cols], realtime_common[numeric_cols], rtol=1e-9, atol=1e-9, equal_nan=True)
        
        if are_values_close:
            print("✅ 成功: 所有共同時間點的數值在容許誤差範圍內完全一致。")
        else:
            print("❌ 失敗: 共同時間點的數值不一致。")
            # 找出第一個不匹配的點
            for col in numeric_cols:
                if not np.allclose(legacy_common[col].values, realtime_common[col].values, rtol=1e-9, atol=1e-9, equal_nan=True):
                    print(f"   - 在欄位 '{col}' 中發現數值差異。")
                    diff_abs = np.abs(legacy_common[col] - realtime_common[col])
                    max_diff_idx = diff_abs.idxmax()
                    print(f"     - 最大差異發生在時間點 {max_diff_idx}: Legacy={legacy_common.loc[max_diff_idx, col]}, RealTime={realtime_common.loc[max_diff_idx, col]}")
                    continue

    except Exception as e:
        print(f"比較數值時發生錯誤: {e}")

    print("\n--- 驗證程序結束 ---")

if __name__ == "__main__":
    run_verification()