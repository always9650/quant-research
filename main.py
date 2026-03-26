import yaml
import os

from modules.arg_parser import parse_args
from modules.params import Hyperparameters
from modules.load_data import DataLoader
from modules.train import run_train, run_evaluate, run_tune, run_retrain


def _load_config(hp: Hyperparameters) -> dict:
    with open('modules/Fit_Model.yaml', 'r') as f:
        fit_model_config = yaml.safe_load(f)
    config = next(
        (item for item in fit_model_config['fit_model'] if item['Design_for'] == hp.fit_model),
        None,
    )
    if config is None:
        raise ValueError(f"Fit_Model.yaml 中找不到 {hp.fit_model} 的設定")
    return config


def main():
    # 1. 解析命令行參數並建立超參數
    args = parse_args()
    hp = Hyperparameters.from_args(args)
    print("超參數載入完成。")

    # 2. 確保必要目錄存在
    for d in (hp.log_dir, hp.tensorboard_log_dir, hp.model_dir, hp.checkpoint_dir):
        os.makedirs(d, exist_ok=True)

    # 3. 載入資料與模型設定（一次性）
    data_loader = DataLoader(hp)
    data = data_loader.prepare_all_data(hp.symbols)
    config = _load_config(hp)

    # 4. 根據模式分派
    dispatch = {
        "train":    run_train,
        "evaluate": run_evaluate,
        "tune":     run_tune,
        "retrain":  run_retrain,
    }
    mode = hp.mode
    if mode not in dispatch:
        raise ValueError(f"不支援的模式: {mode}")

    dispatch[mode](hp, data, config)


if __name__ == "__main__":
    main()
