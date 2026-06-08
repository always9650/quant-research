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
from modules.processors.realtime_dataprocessor_v2 import RealTimeDataProcessorV2
from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3
from modules.processors.realtime_dataprocessor_v3_mtf import RealTimeDataProcessorV3MTF
from modules.processors.realtime_dataprocessor_v4 import RealTimeDataProcessorV4
from modules.processors.realtime_dataprocessor_v5 import RealTimeDataProcessorV5


def _build_processor_and_suffix(hp):
    """依 hp.data.enable_data_process 與 hp.data.processor_version 分派。

    Return (processor_or_None, suffix):
      enable_data_process=False, enable_data_volume=True → (None, '_OHLCV')
      enable_data_process=False                          → (None, '_raw')
      enable_data_process=True, processor_version='v1'      → (V1, '')        # 既有檔名
      enable_data_process=True, processor_version='v2'      → (V2, '_v2')     # V2 cache
      enable_data_process=True, processor_version='v3'      → (V3, '_v3')     # V3 cache
      enable_data_process=True, processor_version='v3_mtf'  → (V3MTF, '_v3_mtf')  # V3 + multi-TF broadcast
    """
    if not hp.data.enable_data_process:
        suffix = "_OHLCV" if getattr(hp.data, "enable_data_volume", False) else "_raw"
        return None, suffix
    version = getattr(hp.data, "processor_version", "v1")
    if version == "v5":
        return RealTimeDataProcessorV5(hp=hp), "_v5"
    if version == "v4":
        return RealTimeDataProcessorV4(hp=hp), "_v4"
    if version == "v3_mtf":
        return RealTimeDataProcessorV3MTF(hp=hp), "_v3_mtf"
    if version == "v3":
        return RealTimeDataProcessorV3(hp=hp), "_v3"
    if version == "v2":
        return RealTimeDataProcessorV2(hp=hp), "_v2"
    return RealTimeDataProcessor(hp=hp), ""


def main():
    """主函數：載入 raw、可選處理、保存 npy + 欄位清單。

    透過 --data.enable_data_process 控制是否套用技術指標處理器：
      True  → 依 --data.processor_version 分派 V1/V2，Date 轉為 Unix timestamp
              輸出 {SYMBOL}_{FREQ}.npy（V1）或 {SYMBOL}_{FREQ}_v2.npy（V2）
      False → 保留原始 OHLCV，Date 保持 datetime，輸出 {SYMBOL}_{FREQ}_raw.npy

    每個 symbol 各自產生對應的 .txt 欄位清單，與 .npy 同 stem。

    載入階段強制 force_raw=True，避免讀到已處理的 cache 後再次處理。
    """
    args = parse_args()
    hp = Hyperparameters.from_args(args)

    data_processor, suffix = _build_processor_and_suffix(hp)
    use_processor = data_processor is not None

    data_loader = DataLoader(hyperparameters=hp)

    output_dir = "Datas"
    os.makedirs(output_dir, exist_ok=True)

    proc_label = (
        f"{type(data_processor).__name__} (suffix='{suffix}')"
        if use_processor
        else f"raw export (suffix='{suffix}')"
    )
    print(f"開始處理: {hp.data.symbols}  → {proc_label}")

    for df, symbol in data_loader.load_stocks(hp.data.symbols, force_raw=True):
        if df is None or df.empty:
            print(f"警告: {symbol} 資料為空，已跳過。")
            continue

        print(f"正在處理 {symbol}...")
        stem = f"{symbol.upper()}_{hp.data.kline_freq.lower()}{suffix}"

        if use_processor:
            out_df = data_processor.process(df)
            out_df['Date'] = out_df['Date'].astype(np.int64) // 10**9
        else:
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
