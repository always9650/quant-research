import os
import optuna
from stable_baselines3.common.callbacks import CallbackList

from modules.train import Trainer
from modules.params import Hyperparameters
from modules.callback import OptunaPruningCallback

def objective(trial: optuna.Trial, args) -> float:
    """
    Optuna 的 objective 函數，用於執行一次超參數搜索試驗。

    Args:
        trial (optuna.Trial): Optuna 的 trial 物件，用於建議參數和報告結果。
        args: 從 main.py 傳入的命令行參數。

    Returns:
        float: 這次試驗的最終績效指標（例如，夏普比率）。
    """
    # 1. 建議超參數
    suggested_params = {
        'learning_rate': trial.suggest_float('learning_rate', 1e-6, 1e-5, log=True),
        'gamma': trial.suggest_float('gamma', 0.9, 0.9999),
        'gae_lambda': trial.suggest_float('gae_lambda', 0.9, 0.99),
        'ent_coef': trial.suggest_float('ent_coef', 0.01, 0.1),
        'clip_range': trial.suggest_float('clip_range', 0.1, 0.2),
    }

    # 2. 建立 Hyperparameters 物件並更新建議的參數
    hp = Hyperparameters.from_args(args)
    hp.learning_rate = suggested_params['learning_rate']
    hp.gamma = suggested_params['gamma']
    hp.gae_lambda = suggested_params['gae_lambda']
    hp.ent_coef = suggested_params['ent_coef']
    hp.clip_range = suggested_params['clip_range']

    # 4. 隔離 TensorBoard 日誌
    # 確保 trial_log_path 指向一個唯一的目錄
    hp.tensorboard_log_dir = os.path.join(hp.tensorboard_log_dir, f"trial_{trial.number}")
    if hp.model_dir:
        hp.model_dir = os.path.join(hp.model_dir, f"trial_{trial.number}")

    # 5. 建立 Trainer
    trainer = Trainer(hp=hp, args=args)
    
    # 3. 實例化 Callbacks
    eval_callback = trainer.eval_callback
    
    pruning_callback = OptunaPruningCallback(trial, eval_callback)
    callback_list = CallbackList([eval_callback, pruning_callback])

    try:
        # 6. 執行訓練
        trainer.model.learn(total_timesteps=hp.total_timesteps, callback=callback_list)
    except optuna.exceptions.TrialPruned as e:
        # 處理剪枝
        print(e)
        raise  # 必須重新拋出例外，Optuna 才能正確處理
    except Exception as e:
        print(f"An error occurred during training for trial {trial.number}: {e}")
        # 可以在這裡決定要返回一個懲罰值，還是讓試驗失敗
        return -1.0 # 返回一個差的分數

    # 7. 從 Callback 獲取最佳分數並返回
    best_score = eval_callback.best_metric_value
    return best_score if best_score > -float('inf') else -1.0
