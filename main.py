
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

    # 初始化並啟動訓練器
    trainer = Trainer(hp)
    if hp.mode == "train":
        trainer.train()
    elif hp.mode == "evaluate":
        trainer.evaluate()
    else:
        raise ValueError(f"不支援的模式: {hp.mode}")
if __name__ == "__main__":
    main()
