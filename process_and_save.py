import os
import numpy as np
import pandas as pd
from modules.arg_parser import parse_args
from modules.params import Hyperparameters
from modules.load_data import DataLoader
from modules.dataprocess import DataProcessor

def main():
    """
    主函數，用於載入、處理和保存金融數據。
    """
    # 1. 解析命令行參數
    args = parse_args()

    # 2. 初始化超參數
    hp = Hyperparameters.from_args(args)

    # 3. 初始化數據載入器和處理器
    data_loader = DataLoader(hyperparameters=hp)
    data_processor = DataProcessor(hyperparameters=hp)

    # 4. 創建保存目錄
    output_dir = "Datas"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"目錄 '{output_dir}' 已創建。")

    # 5. 載入、處理並保存每個股票的數據
    columns_saved = False
    print(f"開始處理指定的股票: {hp.symbols}")
    for df, symbol in data_loader.load_stocks(hp.symbols):
        if df is None or df.empty:
            print(f"警告: 股票 {symbol} 的數據為空，已跳過。")
            continue

        print(f"正在處理 {symbol}...")
        
        # 使用 DataProcessor 處理數據
        processed_df = data_processor.process(df)

        # 確保 'Date' 欄位是 datetime 類型
        processed_df['Date'] = pd.to_datetime(processed_df['Date'])

        # 根據超參數添加時間特徵
        if hp.enable_hour_minute_features:
            processed_df['hour'] = processed_df['Date'].dt.hour / 23.0
            processed_df['minute'] = processed_df['Date'].dt.minute / 59.0
        
        if hp.enable_second_feature:
            processed_df['second'] = processed_df['Date'].dt.second / 59.0

        # 將 'Date' 轉換為 Unix 時間戳 (整數)
        processed_df['Date'] = (processed_df['Date'].astype(np.int64) // 10**9)

        # 在迴圈外只保存一次欄位名稱
        if not columns_saved:
            columns_file_path = os.path.join(output_dir, "processed_columns.txt")
            with open(columns_file_path, 'w') as f:
                for col in processed_df.columns:
                    f.write(f"{col}\n")
            print(f"已將處理後的欄位名稱保存至: {columns_file_path}")
            columns_saved = True
        
        # 轉換為 numpy 陣列
        processed_data_np = processed_df.to_numpy()

        # 根據參數命名檔案
        file_name = f"{symbol.upper()}_{hp.crypto_freq.lower()}.npy"
        file_path = os.path.join(output_dir, file_name)

        # 保存為 npy 檔案
        np.save(file_path, processed_data_np)
        print(f"已成功將 {symbol} 的處理後數據保存至: {file_path}")

    print("所有數據處理和保存操作已完成。")

if __name__ == "__main__":
    main()