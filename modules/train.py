import torch
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Callable

from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import MaskablePPO

from modules.params import Hyperparameters
from modules.make_env import make_env
from modules.network import CustomActorCriticPolicy, TransformerFeaturesExtractor, LSTMFeaturesExtractor
from modules.performance_metrics import PerformanceMetrics
from modules.recoder import Recoder
from modules.callback import (
    MaskableEvalCallback, 
    LogResultsCallback, 
    SaveBestModelCallback, 
    EarlyStoppingCallback,
    OptunaPruningCallback,
)
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList
from sb3_contrib.common.maskable.evaluation import evaluate_policy


class Trainer:
    # 定義動作常量
    Sell = 0
    Buy = 1
    Hold = 2
    # 定義交易結果常量
    Fail = 0
    Success = 1
    # 定義持倉狀態常量
    ShortPosition = -1
    NoPosition = 0
    BuyPosition = 1
    
    def __init__(self, hp: Hyperparameters, args: Optional[Dict[str, Any]] = None, data: Optional[tuple] = None, config=None):
        self.hp = hp
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.recorder = Recoder(self.hp)
        self.config = config

        # --- 1. 資料載入與預處理 ---
        if data:
            # 如果外部傳入了資料，直接使用
            self.recorder.log_text("使用外部傳入的已載入數據。")
            train_datas, valid_datas, test_datas = data
        else:
            self.recorder.log_text("未提供外部數據...")
            raise ValueError("未提供外部數據")

        self.train_datas = train_datas 
        self.valid_datas = valid_datas
        self.test_datas = test_datas # 保存測試數據供 evaluate 方法使用

        # --- 2. 建立訓練和評估環境 ---
        self.env = DummyVecEnv([make_env(
            datas=self.train_datas,
            mode="train",
            hp=self.hp,
            trainer=self, # 傳遞 trainer 實例
            config=self.config,
            Sell=self.Sell, 
            Buy=self.Buy, 
            Hold=self.Hold, 
            Fail=self.Fail, 
            Success=self.Success,
        )])
        
        self.eval_env = DummyVecEnv([make_env(
            datas=self.valid_datas,
            mode="valid",
            hp=self.hp,
            trainer=self, # 傳遞 trainer 實例
            config=self.config,
            Sell=self.Sell, 
            Buy=self.Buy, 
            Hold=self.Hold, 
            Fail=self.Fail, 
            Success=self.Success,
        )])

        # 根據模型類型選擇特徵提取器
        if self.hp.nn_model_type == 'Transformer':
            features_extractor_class = TransformerFeaturesExtractor
            features_extractor_kwargs = {
                "num_encoder_layers": self.hp.transformer_num_layers,
                "d_model": self.hp.transformer_hidden_dim,
                "nhead": self.hp.transformer_num_heads,
                "dim_feedforward": self.hp.transformer_dim_feedforward,
                "dropout_rate": self.hp.transformer_dropout_rate,
            }
            net_arch = dict(pi=[hp.transformer_hidden_dim]*2, vf=[hp.transformer_hidden_dim]*2)
        elif self.hp.nn_model_type == 'LSTM':
            features_extractor_class = LSTMFeaturesExtractor
            features_extractor_kwargs = {
                "hidden_size": self.hp.lstm_hidden_size,
                "num_layers": self.hp.lstm_num_layers,
                "dropout_rate": self.hp.lstm_dropout_rate,
            }
            net_arch = dict(pi=[hp.lstm_hidden_size]*2, vf=[hp.lstm_hidden_size]*2)
        else:
            raise ValueError(f"不支援的網路模型: {self.hp.nn_model_type}")
        
        policy_kwargs = {
            "features_extractor_class": features_extractor_class,
            "features_extractor_kwargs": features_extractor_kwargs,
            "net_arch": net_arch,
        }

        self.model = MaskablePPO(
            CustomActorCriticPolicy,
            self.env,
            learning_rate=self.hp.learning_rate,
            n_steps=self.hp.n_steps,
            batch_size=self.hp.batch_size,
            n_epochs=self.hp.n_epochs,
            gamma=self.hp.gamma,
            gae_lambda=self.hp.gae_lambda,
            clip_range=self.hp.clip_range,
            ent_coef=self.hp.ent_coef,
            vf_coef=self.hp.vf_coef,
            max_grad_norm=self.hp.max_grad_norm,
            tensorboard_log=self.hp.tensorboard_log_dir,
            policy_kwargs=policy_kwargs,
            verbose=0,
            device=self.device,
            seed=self.hp.seed,
        )

        # 如果提供了模型路徑，則載入模型
        if self.hp.model_path:
            self.model.load(self.hp.model_path, device=self.device)
            self.recorder.log_text(f"已載入模型: {self.hp.model_path}")
        elif self.hp.mode == "evaluate":
            self.recorder.log_text("警告: 評估模式未提供模型路徑。")

        # 在環境創建後初始化 PerformanceMetrics
        self.performance_metrics = PerformanceMetrics(
            initial_cash=self.hp.initial_balance,
            hyperparameters=self.hp,
            Buy=self.Buy, Sell=self.Sell, Hold=self.Hold,
        )

    def _log_expert_rewards(self, expert_rewards: Dict, step_count: int, label: str):
        for rule_name, rule_reward_list in expert_rewards.items():
            if rule_reward_list: # 確保列表不為空
                self.recorder.log_histogram(
                    tag=f"{label}/expert_rewards/{rule_name}",
                    values=np.array(rule_reward_list),
                    global_step=step_count
                )

    def train(self):
        """
        執行訓練循環。
        """
        if self.hp.mode == "evaluate":
            self.evaluate()
            return

        # 在新架構下，數據已在環境中，我們只需調用 learn 一次。
        # 訓練的總時長現在由 hp.total_timesteps 決定。
        total_timesteps = self.hp.total_timesteps
        n_eval_episodes = 2 if self.hp.fit_model.endswith("USDT") else 1  

        self.recorder.log_text(f"開始訓練，總時長為 {total_timesteps} steps。")
        
        # 根據我們的模組化設計組合 Callbacks
        callbacks = [
            EarlyStoppingCallback(hp=self.hp, verbose=1),
            MaskableEvalCallback(
                eval_env=self.eval_env,
                train_env=self.env,
                n_eval_episodes=n_eval_episodes,
                hp=self.hp,
                performance_metrics=self.performance_metrics,
                deterministic=True,
                render=False,
                verbose=1,
            ),
            LogResultsCallback(hp=self.hp, verbose=1),
            SaveBestModelCallback(hp=self.hp, verbose=1),
        ]

        if self.hp.enable_checkpoint:
            callbacks.append(CheckpointCallback(
                save_freq=self.hp.checkpoint_interval,
                save_path=self.hp.checkpoint_dir,
                name_prefix='rl_model',
                save_replay_buffer=True,
                save_vecnormalize=True,
            ))

        # 如果在超參數調整模式，加入 Optuna 剪枝回呼
        if self.hp.mode == "tune" and self.args and 'trial' in self.args:
            callbacks.append(OptunaPruningCallback(trial=self.args['trial'], verbose=1))
            
        callback = CallbackList(callbacks)
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=1,
            tb_log_name="PPO_Training",
            reset_num_timesteps=True,
            progress_bar=self.hp.enable_tqdm,
        )

        self.recorder.log_text("訓練完成。")
        self.recorder.close()

    def choose_evaluate_data(self, ):
        if self.hp.evaluate_data == 'train':
            return self.train_datas
        elif self.hp.evaluate_data == 'validate':
            return self.valid_datas
        elif self.hp.evaluate_data == 'test':
            return self.test_datas
        else:
            raise ValueError(f"不支援的模式: {self.hp.evaluate_data}")

    def evaluate(self,) -> Dict[str, float]:
        """
        執行獨立的評估循環，現在使用 evaluate_policy。
        """
        if self.hp.mode != "evaluate":
            self.recorder.log_text("僅在評估模式下執行獨立評估。")
            return {}

        eval_data_dict = self.choose_evaluate_data()
        if not eval_data_dict:
            self.recorder.log_text("沒有可用的測試數據進行評估。")
            return {}

        eval_one_env = DummyVecEnv([make_env(
            datas=eval_data_dict, mode="eval", hp=self.hp, trainer=self,
            Sell=self.Sell, Buy=self.Buy, Hold=self.Hold, Fail=self.Fail, Success=self.Success,
            render_mode="human",
        )])

        for episode, symbol in enumerate(eval_data_dict):
            eval_one_env.env_method("set_active_data", symbol)

            evaluate_policy(
                self.model,
                eval_one_env,
                n_eval_episodes=1,
                deterministic=True,
                render=False,
                warn=False,
                use_masking=True,
            )

        self.recorder.log_text("評估完成。")
        self.recorder.close()
        return {}


if __name__ == "__main__":
    # 這裡可以創建一個 Hyperparameters 實例並啟動訓練
    pass
    # hp = MockHyperparameters()
    # trainer = Trainer(hp)
    # trainer.train()
