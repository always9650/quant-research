
import os

from modules.arg_parser import parse_args
from modules.params import Hyperparameters
from modules.load_data import DataLoader, padding_by_date, split_df_by_date, split_df_by_rate # 數據載入
from modules.dataprocess import DataProcessor # 特徵工程
from modules.train import Trainer


def main():
    
    # 1. 解析命令行參數
    args = parse_args()

    # 2. 載入超參數 (從 args 創建 Hyperparameters 實例)
    hp = Hyperparameters.from_args(args)
    print("超參數載入完成。")

    # 創建目錄 (如果不存在)
    os.makedirs(hp.log_dir, exist_ok=True)
    os.makedirs(hp.tensorboard_log_dir, exist_ok=True)
    os.makedirs(hp.model_dir, exist_ok=True)
    os.makedirs(hp.checkpoint_dir, exist_ok=True)

    # 根據 argparse 參數創建 Hyperparameters 實例
    # 這裡需要手動將 argparse.Namespace 轉換為 Hyperparameters 期望的字典或直接傳遞
    # 假設 Hyperparameters 類別有一個 from_argparse 方法或可以直接從字典初始化
    # 為了簡化，我們將直接從 args 創建一個字典
    hp_dict = vars(hp)
    
    hyperparameters = Hyperparameters(**hp_dict)


    # 初始化並啟動訓練器
    trainer = Trainer(hyperparameters)
    if hp.mode == "train":
        trainer.train()
    elif hp.mode == "evaluate":
        trainer.evaluate()
    else:
        raise ValueError(f"不支援的模式: {hp.mode}")
if __name__ == "__main__":
    main()
