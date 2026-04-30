import os
import sys

# Allow running from the tools/ subdirectory by adding the project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from modules.arg_parser import parse_args
from modules.params import Hyperparameters
from modules.load_data import DataLoader
from modules.processors.realtime_dataprocessor import RealTimeDataProcessor

def main():
    """
    主函數，用於載入、處理和保存金融數據。
    透過 --data.enable_data_process 控制是否套用技術指標處理器：
      True  → 套用 RealTimeDataProcessor，Date 轉為 Unix timestamp，輸出 {SYMBOL}_{FREQ}.npy
      False → 保留原始 OHLCV，Date 保持 datetime，輸出 {SYMBOL}_{FREQ}_raw.npy
    每個 symbol 各自產生對應的 .txt 欄位清單。
    """
    args = parse_args()
    hp = Hyperparameters.from_args(args)

    use_processor = hp.data.enable_data_process
    data_loader = DataLoader(hyperparameters=hp)
    data_processor = RealTimeDataProcessor(hp=hp) if use_processor else None

    output_dir = "Datas"
    os.makedirs(output_dir, exist_ok=True)

    print(f"開始處理: {hp.data.symbols}  enable_data_process={use_processor}")
    for df, symbol in data_loader.load_stocks(hp.data.symbols):
        if df is None or df.empty:
            print(f"警告: {symbol} 資料為空，已跳過。")
            continue

        print(f"正在處理 {symbol}...")
        stem = f"{symbol.upper()}_{hp.data.kline_freq.lower()}"

        if use_processor:
            out_df = data_processor.process(df)
            out_df['Date'] = out_df['Date'].astype(np.int64) // 10**9
        else:
            stem = f"{stem}_raw"
            out_df = df

        columns_path = os.path.join(output_dir, f"{stem}.txt")
        with open(columns_path, 'w') as f:
            for col in out_df.columns:
                f.write(f"{col}\n")
        print(f"  欄位清單 → {columns_path}")

        npy_path = os.path.join(output_dir, f"{stem}.npy")
        np.save(npy_path, out_df.to_numpy())
        print(f"  資料陣列 → {npy_path}  shape={out_df.shape}")

    print("所有資料已完成。")

if __name__ == "__main__":
    main()