"""Platform entry point: parse CLI/YAML into Hyperparameters, load data, dispatch by mode.

Only the argument parser is imported at module level, so `python main.py --help` works without
the training stack (torch, stable-baselines3, database drivers). Those are imported after the
arguments are parsed and the mode is known.
"""
import os
from pathlib import Path

import yaml

from modules.arg_parser import parse_args
from modules.params import Hyperparameters

FIT_MODEL_CONFIG = Path(__file__).resolve().parent / "modules" / "Fit_Model.yaml"
MODES = ("train", "evaluate", "tune", "retrain")


def _load_config(hp: Hyperparameters, path: Path = FIT_MODEL_CONFIG) -> dict:
    with open(path, 'r') as f:
        fit_model_config = yaml.safe_load(f)
    config = next(
        (item for item in fit_model_config['fit_model'] if item['Design_for'] == hp.fit_model),
        None,
    )
    if config is None:
        raise ValueError(f"Fit_Model.yaml 中找不到 {hp.fit_model} 的設定")
    return config


def _resolve_runner(mode: str):
    """Import the training stack only now, after the mode has been validated."""
    if mode not in MODES:
        raise ValueError(f"不支援的模式: {mode}")
    from modules import train
    return getattr(train, f"run_{mode}")


def main():
    # 1. 解析命令行參數並建立超參數（--help 在這裡結束，不載入訓練依賴）
    args = parse_args()
    hp = Hyperparameters.from_args(args)
    print("超參數載入完成。")
    runner = _resolve_runner(hp.mode)
    if hp.mode == "tune":
        # 評估不到的設定在載入資料前就報錯（run_tune 開頭也會再檢查一次）
        from modules.tuning import check_trial_reaches_eval, check_tune_search
        check_tune_search(hp)
        check_trial_reaches_eval(hp, n_envs=1)

    # 2. 確保必要目錄存在
    for d in (hp.log_dir, hp.tensorboard_log_dir, hp.model_dir, hp.checkpoint_dir):
        os.makedirs(d, exist_ok=True)

    # 3. 載入資料與模型設定（一次性）
    from modules.load_data import DataLoader
    data = DataLoader(hp).prepare_all_data(hp.symbols)
    config = _load_config(hp)

    # 4. 根據模式分派
    runner(hp, data, config)


if __name__ == "__main__":
    main()
