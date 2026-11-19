import gc
import math
import traceback

import optuna
import torch

from modules.params import Hyperparameters
from modules.callback import build_callbacks, EvalContext
from modules.performance_metrics import PerformanceMetrics
from modules.train import _build_model


def objective(
    trial: optuna.Trial,
    hp: Hyperparameters,
    train_env,
    eval_env,
    performance_metrics: PerformanceMetrics,
    args,
) -> float:
    """
    Optuna 的 objective 函數，用於執行一次超參數搜索試驗。
    此版本經過重構，以接收預先初始化的環境，避免在每個 trial 中重複創建。
    """
    # 1. 建議超參數並更新 Hyperparameters 物件
    hp.learning_rate = trial.suggest_float("learning_rate", 1e-6, 1e-5, log=True)
    hp.gamma = trial.suggest_float("gamma", 0.9, 0.9999)
    hp.gae_lambda = trial.suggest_float("gae_lambda", 0.9, 0.99)
    hp.ent_coef = trial.suggest_float("ent_coef", 0.01, 0.1)
    hp.clip_range = trial.suggest_float("clip_range", 0.1, 0.2)

    hp.expert_reward_weight_profit_factor = trial.suggest_float("expert_reward_weight_profit_factor", 0.1, 5.0)
    hp.expert_reward_weight_rsi_signal = trial.suggest_float("expert_reward_weight_rsi_signal", 0.1, 1.0)
    hp.expert_reward_weight_macd_cross_signal = trial.suggest_float("expert_reward_weight_macd_cross_signal", 0.1, 1.0)
    hp.expert_reward_weight_candlestick_pattern = trial.suggest_float("expert_reward_weight_candlestick_pattern", 0.1, 1.0)
    hp.expert_reward_weight_complete_trade = trial.suggest_float("expert_reward_weight_complete_trade", 0.1, 1.0)
    hp.expert_reward_weight_hold_incentive = trial.suggest_float("expert_reward_weight_hold_incentive", 0.1, 1.0)

    # 2. 建立模型（policy / extractor / algo 選擇封裝在 _build_model 中）
    model = _build_model(hp, train_env, tensorboard_log=None, verbose=0)

    # 3. 實例化 Callbacks（共享 EvalContext 以便事後讀取 best_metric）
    eval_ctx = EvalContext()
    callback_list = build_callbacks(
        hp=hp,
        eval_env=eval_env,
        train_env=train_env,
        performance_metrics=performance_metrics,
        trial=trial,
        eval_ctx=eval_ctx,
        verbose=0,
    )

    try:
        # 4. 執行訓練
        model.learn(total_timesteps=hp.total_timesteps / 20, callback=callback_list)
    except optuna.exceptions.TrialPruned as e:
        print(f"Trial {trial.number} pruned: {e}")
        raise
    except Exception:
        # 崩潰的 trial 不給分數：記下 traceback 後重新拋出，由 study.optimize(catch=...)
        # 標成 FAIL。回傳哨兵分數（舊版 -1.0）會讓崩潰 trial 排在負分的正常 trial 前面。
        tb = traceback.format_exc()
        print(f"Trial {trial.number} failed:\n{tb}")
        trial.set_user_attr("error", tb)
        raise
    finally:
        # 5. 資源清理（環境的清理在 study 結束後進行）
        del model
        del callback_list
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    best_score = eval_ctx.best_metric
    if not math.isfinite(best_score):
        # 沒有任何一次評估完成：沒有可比較的分數，同樣標成 FAIL 而不是給哨兵值。
        trial.set_user_attr("error", "no finite best_metric (no evaluation completed)")
        raise RuntimeError(f"Trial {trial.number}: no evaluation produced a finite metric")
    return best_score
