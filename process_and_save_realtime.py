import os
import numpy as np
import pandas as pd
from modules.arg_parser import parse_args
from modules.params import Hyperparameters as AppHyperparameters
from modules.base_processor import Hyperparameters as BaseHyperparameters
from modules.load_data import DataLoader
from modules.processors.realtime_dataprocessor import RealTimeDataProcessor

def main():
    """
    主函數，用於載入、處理和保存金融數據 (使用 RealTimeDataProcessor)。
    """
    # 1. 解析命令行參數
    args = parse_args()

    # 2. 初始化應用程式超參數
    app_hp = AppHyperparameters.from_args(args)

    # 3. 初始化基礎處理器超參數
    base_hp = BaseHyperparameters(
        window_sizes=app_hp.window_sizes,
        normalize_method=app_hp.normalize_method,
        enable_hour_minute_features=app_hp.enable_hour_minute_features,
        enable_second_feature=app_hp.enable_second_feature
    )

    # 4. 初始化數據載入器和處理器
    data_loader = DataLoader(hyperparameters=app_hp)
    data_processor = RealTimeDataProcessor(hp=base_hp)

    # 5. 創建保存目錄
    output_dir = "Datas"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"目錄 '{output_dir}' 已創建。")

    # 6. 載入、處理並保存每個股票的數據
    columns_saved = False
    print(f"開始處理指定的股票 (使用 RealTimeDataProcessor): {app_hp.symbols}")
    for df, symbol in data_loader.load_stocks(app_hp.symbols):
        if df is None or df.empty:
            print(f"警告: 股票 {symbol} 的數據為空，已跳過。")
            continue

        print(f"正在處理 {symbol}...")
        
        # 使用 RealTimeDataProcessor 處理數據
        processed_df = data_processor.process(df)

        # 將 'Date' 轉換為 Unix 時間戳 (整數)
        if 'Date' in processed_df.columns:
            processed_df['Date'] = (processed_df['Date'].astype(np.int64) // 10**9)

        # 在迴圈外只保存一次欄位名稱
        if not columns_saved:
            columns_file_path = os.path.join(output_dir, "processed_columns_rt.txt")
            with open(columns_file_path, 'w') as f:
                for col in processed_df.columns:
                    f.write(f"{col}\n")
            print(f"已將處理後的欄位名稱保存至: {columns_file_path}")
            columns_saved = True
        
        # 轉換為 numpy 陣列
        processed_data_np = processed_df.to_numpy()

        # 根據參數命名檔案，並添加後綴 '_rt' 以示區別
        file_name = f"{symbol.upper()}_{app_hp.crypto_freq.lower()}_rt.npy"
        file_path = os.path.join(output_dir, file_name)

        # 保存為 npy 檔案
        np.save(file_path, processed_data_np)
        print(f"已成功將 {symbol} 的處理後數據保存至: {file_path}")

    print("所有數據處理和保存操作已完成。")

if __name__ == "__main__":
    main()