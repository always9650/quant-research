import optuna
import torch
import gc
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3 import PPO
from sb3_contrib import MaskablePPO

from modules.params import Hyperparameters
from modules.callback import build_callbacks, EvalContext
from modules.network import (
    CustomActorCriticPolicy, MultiTargetActorCriticPolicy,
    TransformerFeaturesExtractor, LSTMFeaturesExtractor, Transformer3DFeaturesExtractor,
)
from modules.performance_metrics import PerformanceMetrics


def objective(
    trial: optuna.Trial,
    hp: Hyperparameters,
    train_env: DummyVecEnv,
    eval_env: DummyVecEnv,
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

    # 2. 隔離 TensorBoard 日誌
    # 確保 trial_log_path 指向一個唯一的目錄
    tensorboard_log_dir = os.path.join(hp.tensorboard_log_dir, f"trial_{trial.number}")

    # 3. 根據 env_mode 選擇 policy / features extractor / RL algo
    _PPO_MODES = {'multi_long', 'multi_long_leverage'}
    env_mode = hp.env_mode
    is_multi = env_mode.startswith('multi')

    if is_multi:
        d_model = hp.transformer_hidden_dim
        policy_class = MultiTargetActorCriticPolicy
        policy_kwargs = {
            "features_extractor_class": Transformer3DFeaturesExtractor,
            "features_extractor_kwargs": {
                "num_encoder_layers": hp.transformer_num_layers,
                "d_model": d_model,
                "nhead": hp.transformer_num_heads,
                "dim_feedforward": hp.transformer_dim_feedforward,
                "dropout_rate": hp.transformer_dropout_rate,
            },
            "m_target": hp.m_target,
            "d_model": d_model,
        }
        AlgoClass = PPO if env_mode in _PPO_MODES else MaskablePPO
    else:
        if hp.nn_model_type == "Transformer":
            features_extractor_class = TransformerFeaturesExtractor
            features_extractor_kwargs = {
                "num_encoder_layers": hp.transformer_num_layers,
                "d_model": hp.transformer_hidden_dim,
                "nhead": hp.transformer_num_heads,
                "dim_feedforward": hp.transformer_dim_feedforward,
                "dropout_rate": hp.transformer_dropout_rate,
            }
            net_arch = dict(pi=[hp.transformer_hidden_dim]*2, vf=[hp.transformer_hidden_dim]*2)
        elif hp.nn_model_type == "LSTM":
            features_extractor_class = LSTMFeaturesExtractor
            features_extractor_kwargs = {
                "hidden_size": hp.lstm_hidden_size,
                "num_layers": hp.lstm_num_layers,
                "dropout_rate": hp.lstm_dropout_rate,
            }
            net_arch = dict(pi=[hp.lstm_hidden_size]*2, vf=[hp.lstm_hidden_size]*2)
        else:
            raise ValueError(f"不支援的網路模型: {hp.nn_model_type}")
        policy_class = CustomActorCriticPolicy
        policy_kwargs = {
            "features_extractor_class": features_extractor_class,
            "features_extractor_kwargs": features_extractor_kwargs,
            "net_arch": net_arch,
        }
        AlgoClass = MaskablePPO

    # 4. 建立模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AlgoClass(
        policy_class,
        train_env,
        learning_rate=hp.learning_rate,
        n_steps=hp.rollout_length,
        batch_size=hp.batch_size,
        n_epochs=hp.n_epochs,
        gamma=hp.gamma,
        gae_lambda=hp.gae_lambda,
        clip_range=hp.clip_range,
        ent_coef=hp.ent_coef,
        vf_coef=hp.vf_coef,
        max_grad_norm=hp.max_grad_norm,
        tensorboard_log=None,
        policy_kwargs=policy_kwargs,
        verbose=0,  # 在超參數搜索中減少輸出
        device=device,
        seed=hp.seed,
    )

    # 5. 實例化 Callbacks（共享 EvalContext 以便事後讀取 best_metric）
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

    best_score = -float("inf")  # 初始化 best_score
    try:
        # 6. 執行訓練
        model.learn(total_timesteps=hp.total_timesteps / 20, callback=callback_list)
        # 訓練成功後，從 EvalContext 獲取分數
        best_score = eval_ctx.best_metric
    except optuna.exceptions.TrialPruned as e:
        # 處理剪枝
        print(f"Trial {trial.number} pruned: {e}")
        raise
    except Exception as e:
        print(f"An error occurred during training for trial {trial.number}: {e}")
        return -1.0  # 返回一個差的分數
    finally:
        # 8. 資源清理
        # 環境的清理將在 study 結束後進行，此處不再 close()
        del model
        del callback_list
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # 7. 返回儲存的分數
    # 確保 trial 在剪枝或失敗時不會返回無限小
    return best_score if best_score > -float("inf") else -1.0
