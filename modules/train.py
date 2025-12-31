import torch
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Callable

from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import MaskablePPO

from modules.params import Hyperparameters
from modules.load_data import (DataLoader, 
                               split_df_by_date, 
                               split_df_by_rate, 
                               split_train_valid_test_data, # 導入新的分割函數
                               padding_by_date)

from modules.make_env import make_env 
from modules.network import CustomActorCriticPolicy, TransformerFeaturesExtractor, LSTMFeaturesExtractor
from modules.performance_metrics import PerformanceMetrics
from modules.recoder import Recoder
from modules.callback import MultiEnvEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList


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
    
    def __init__(self, hyperparameters: Hyperparameters):
        self.hp = hyperparameters
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.recorder = Recoder(self.hp)

        # --- 1. 資料載入與預處理 ---
        train_datas, valid_datas, test_datas = self._prepare_all_data()
        self.train_datas = train_datas 
        self.valid_datas = valid_datas
        self.test_datas = test_datas # 保存測試數據供 evaluate 方法使用

        # --- 2. 建立訓練和評估環境 ---
        self.env = DummyVecEnv([make_env(
            datas=self.train_datas,
            mode="train",
            hp=self.hp,
            trainer=self, # 傳遞 trainer 實例
            Sell=self.Sell, 
            Buy=self.Buy, 
            Hold=self.Hold, 
            Fail=self.Fail, 
            Success=self.Success,
        )])
        
        self.eval_env = DummyVecEnv([make_env(
            datas=self.valid_datas,
            mode="eval",
            hp=self.hp,
            trainer=self, # 傳遞 trainer 實例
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
        elif self.hp.nn_model_type == 'LSTM':
            features_extractor_class = LSTMFeaturesExtractor
            features_extractor_kwargs = {
                "hidden_size": self.hp.lstm_hidden_size,
                "num_layers": self.hp.lstm_num_layers,
                "dropout_rate": self.hp.lstm_dropout_rate,
            }
        else:
            raise ValueError(f"不支援的網路模型: {self.hp.nn_model_type}")

        policy_kwargs = {
            "features_extractor_class": features_extractor_class,
            "features_extractor_kwargs": features_extractor_kwargs,
            "net_arch": [dict(pi=[self.hp.transformer_hidden_dim, self.hp.transformer_hidden_dim], vf=[self.hp.transformer_hidden_dim, self.hp.transformer_hidden_dim])] if self.hp.nn_model_type == 'Transformer' else [dict(pi=[self.hp.lstm_hidden_size, self.hp.lstm_hidden_size], vf=[self.hp.lstm_hidden_size, self.hp.lstm_hidden_size])],
        }

        self.model = MaskablePPO(
            CustomActorCriticPolicy,
            self.env,
            learning_rate=self.hp.learning_rate,
            n_steps=self.hp.rollout_length,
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
            verbose=1,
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
        # 初始化新的 MultiEnvEvalCallback
        if self.hp.mode == 'train':
            # 初始化新的 MultiEnvEvalCallback
            self.eval_callback = MultiEnvEvalCallback(
                eval_env=self.eval_env,
                train_env=self.env,
                best_model_save_path=self.hp.model_dir,
                log_path=self.hp.log_dir,
                eval_freq=self.hp.evaluation_interval * self.hp.rollout_length,
                deterministic=True,
                render=False,
                verbose=1,
                performance_metrics = self.performance_metrics,
                log_expert_rewards = self.hp.log_expert_rewards
            )
            # 實例化 CheckpointCallback
            self.checkpoint_callback = CheckpointCallback(
                save_freq=self.hp.checkpoint_interval,
                save_path=self.hp.checkpoint_dir,
                name_prefix='rl_model',
                save_replay_buffer=True,
                save_vecnormalize=True,
            )

    def _prepare_all_data(self) -> tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """
        一次性載入、處理並分割所有股票數據。
        """
        data_loader = DataLoader(self.hp)
        all_stock_files = {symbol: df for df, symbol in data_loader.load_stocks(self.hp.symbols)}
        all_symbols = list(all_stock_files.keys())
        
        train_datas, valid_datas, test_datas = {}, {}, {}

        for symbol in all_symbols:
            df = all_stock_files[symbol]
            if df is None or df.empty:
                self.recorder.log_text(f"警告: 股票 {symbol} 數據為空，已跳過。")
                continue
            
            train_end_date = pd.to_datetime(self.hp.train_end_date)
            warmup_period = pd.Timedelta(days=2 * max(self.hp.window_sizes))
            valid_start_date = pd.to_datetime('2020-08-20') - warmup_period
            test_start_date= pd.to_datetime(self.hp.test_start_date) 
            
            train_df = split_df_by_date(df, end=train_end_date, column_name="Date")
            valid_df = split_df_by_date(df, start=valid_start_date, end=test_start_date, column_name="Date")
            test_df = split_df_by_date(df, start=test_start_date, column_name="Date")
            
            if not train_df.empty:
                train_datas[symbol] = train_df
            if not valid_df.empty:
                valid_datas[symbol] = valid_df
            if not test_df.empty:
                test_datas[symbol] = test_df
        
        self.recorder.log_text("所有股票數據已載入和處理完成。")
        return train_datas, valid_datas, test_datas

    def _calculate_and_log_evaluation_metrics(self,
                                             training_episode: Optional[int],
                                             eval_episode_num: Optional[int],
                                             trade_log: List[Dict[str, Any]],
                                             portfolio_value_history: List[float],
                                             dates: pd.DatetimeIndex,
                                             symbol_name: str = None,
                                             tag: Optional[str] = 'eval',
                                             accumulated_expert_rewards: Optional[Dict[str, List[float]]] = None) -> Dict[str, float]:
        if self.performance_metrics is None:
            raise ValueError("PerformanceMetrics 未初始化。")
            
        metrics = self.performance_metrics.calculate_metrics(
            trade_log=trade_log,
            portfolio_value_history=portfolio_value_history,
            dates=dates
        )
        
        # Calculate total_assets if portfolio_value_history is not empty
        total_assets = portfolio_value_history[-1] if portfolio_value_history else self.hp.initial_balance # Fallback to initial_cash if history is empty

        # Add total_assets to metrics for consistent access, if not already present
        if 'total_assets' not in metrics:
            metrics['total_assets'] = total_assets
        
        # Use 'profit_factor' from metrics, assuming it's available after performance_metrics.calculate_metrics is updated
        profit_factor = metrics.get('profit_factor', 0.0) # Use 'profit_factor' key
        sharpe_ratio = metrics.get('Sharpe Ratio', 0.0) # Keep 'Sharpe Ratio' as is
        total_trades = metrics.get('Total Trades', 0.0) 
        
        if training_episode is not None:
            if eval_episode_num is not None:
                # 訓練過程中的評估
                log_prefix = f"Evaluation Episode {eval_episode_num + 1} (train_eval_episode_{training_episode + 1}): "
            else:
                # 訓練週期的日誌
                log_prefix = f"Train Episode {training_episode + 1}"
        elif eval_episode_num is not None:
            # 獨立評估模式
            log_prefix = f"Evaluation Episode {eval_episode_num + 1} (eval): "
        else:
            raise ValueError("Must provide either training_episode or eval_episode_num")
        # Updated log_text to include total_assets and profit_factor
        log_message = (
            f"{log_prefix} "
            f"CAGR = {metrics.get('CAGR', 0):.4f}, "
            f"Sharpe Ratio = {sharpe_ratio:.4f}, "
            f"Max Drawdown = {metrics.get('Max Drawdown', 0):.4f}, "
            f"Total Assets = {total_assets:.4f}, "
            f"Profit Factor = {profit_factor:.4f}, "
            f"Total Trades = {total_trades:.2f}"
        )
        self.recorder.log_text(log_message)
        
        # Updated log_scaler calls
        if self.hp.mode == 'train':
            self.recorder.log_scaler(tag=f"{tag}/CAGR", scalar_value=metrics.get("CAGR", 0), global_step=training_episode if training_episode is not None else eval_episode_num, write_type="scalar")
            self.recorder.log_scaler(tag=f"{tag}/Sharpe_Ratio", scalar_value=sharpe_ratio, global_step=training_episode if training_episode is not None else eval_episode_num, write_type="scalar")
            self.recorder.log_scaler(tag=f"{tag}/Max_Drawdown", scalar_value=metrics.get("Max Drawdown", 0), global_step=training_episode if training_episode is not None else eval_episode_num, write_type="scalar")
            self.recorder.log_scaler(tag=f"{tag}/Total_Assets", scalar_value=total_assets, global_step=training_episode if training_episode is not None else eval_episode_num, write_type="scalar")
            self.recorder.log_scaler(tag=f"{tag}/Profit_Factor", scalar_value=profit_factor, global_step=training_episode if training_episode is not None else eval_episode_num, write_type="scalar")
            self.recorder.log_scaler(tag=f"{tag}/Total_Trades", scalar_value=total_trades, global_step=training_episode if training_episode is not None else eval_episode_num, write_type="scalar")
        
        elif self.hp.mode == "evaluate":
            # 如果 portfolio_value_history 為空，則直接返回
            if not portfolio_value_history:
                self.recorder.log_text(f"警告: {symbol_name} 的 portfolio_value_history 為空，跳過日誌記錄。")
                return

            # 合併 trade_log 和 portfolio_value_history 並輸出為 CSV
            trade_df = pd.DataFrame(trade_log)
            portfolio_df = pd.DataFrame({
                'Date': dates[:len(portfolio_value_history)], # 確保長度一致
                'Portfolio_Value': portfolio_value_history
            })
            
            # 確保日期格式一致以便合併
            if 'Date' in trade_df.columns:
                trade_df['Date'] = pd.to_datetime(trade_df['Date'])
            portfolio_df['Date'] = pd.to_datetime(portfolio_df['Date'])

            # 根據日期合併兩個 DataFrame
            # 使用 merge 而不是 join，因為 trade_log 可能不是每個日期都有記錄
            merged_df = pd.merge(portfolio_df, trade_df, on='Date', how='left')
            
            if self.hp.log_expert_rewards and \
               accumulated_expert_rewards is not None:
                
                expert_rewards_df = pd.DataFrame(accumulated_expert_rewards)
                # Assuming the length matches, otherwise need more sophisticated merging
                if len(expert_rewards_df) == len(merged_df):
                    merged_df = pd.concat([merged_df, expert_rewards_df], axis=1)

            # 輸出合併後的 DataFrame
            file_name_suffix = f"{symbol_name}_trade_log.csv"
            self.recorder.log_dataframe(merged_df, name=file_name_suffix)
        else:
            raise ValueError(f"不支援的模式: {self.hp.mode}")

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
        
        self.recorder.log_text(f"開始訓練，總時長為 {total_timesteps} steps。")
        
        # 根據設定建立回呼列表
        callbacks = [self.eval_callback]
        if self.hp.enable_checkpoint:
            callbacks.append(self.checkpoint_callback)
        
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

    def evaluate(self, training_episode: Optional[int] = None) -> Dict[str, float]:
        """
        執行獨立的評估循環。
        """
        if self.hp.mode != "evaluate":
            self.recorder.log_text("僅在評估模式下執行獨立評估。")
            return {}

        # 選擇要評估的數據
        eval_data_dict = self.choose_evaluate_data()
        if not eval_data_dict:
            self.recorder.log_text("沒有可用的測試數據進行評估。")
            return {}
            
        for episode, symbol in enumerate(eval_data_dict):
            
            # 建立一個臨時的評估環境
            eval_one_env = DummyVecEnv([make_env(
                datas=eval_data_dict,
                mode="eval",
                hp=self.hp,
                trainer=self, 
                Sell=self.Sell, 
                Buy=self.Buy, 
                Hold=self.Hold, 
                Fail=self.Fail, 
                Success=self.Success,
            )])
            eval_one_env.env_method("set_active_data", symbol)
            observations = eval_one_env.reset()
            done = False
            episode_rewards = []
            accumulated_expert_rewards = {}
            
            step_count = 0
            while not done:
                # 獲取動作遮罩
                action_masks_list = eval_one_env.env_method("action_masks")
                action_masks = action_masks_list[0]
                
                # 使用模型預測動作
                action, _ = self.model.predict(observations, deterministic=True, action_masks=action_masks)
                
                # 執行動作
                # 根據 stable-baselines3 的 DummyVecEnv 實現，step 返回 4 個值
                observations, rewards, dones, infos = eval_one_env.step(action)
                
                # 從回傳值中重新建構 terminated 和 truncated
                # dones[0] 是 terminated or truncated 的結果
                # infos[0]["TimeLimit.truncated"] 是 truncated and not terminated
                truncated = infos[0].get("TimeLimit.truncated", False)
                terminated = dones[0] and not truncated
                done = dones[0] # done 是 terminated 或 truncated
                
                if self.hp.log_expert_rewards:
                    current_expert_rewards = infos[0].get("expert_rewards", {})
                    for key, val in current_expert_rewards.items():
                        if key not in accumulated_expert_rewards:
                            accumulated_expert_rewards[key] = []
                        accumulated_expert_rewards[key].append(val)

                episode_rewards.append(rewards[0])
                step_count += 1

            if self.hp.log_expert_rewards:
                self._log_expert_rewards(accumulated_expert_rewards, training_episode, label='eval')

            # 獲取評估結果
            current_trade_log = eval_one_env.get_attr("trade_log")
            current_portfolio_history = eval_one_env.get_attr("portfolio_value_history")
            current_dates = eval_one_env.get_attr("datetime")

            self._calculate_and_log_evaluation_metrics(
                training_episode=None, 
                eval_episode_num=episode,
                trade_log=current_trade_log,
                portfolio_value_history=current_portfolio_history,
                dates=current_dates,
                symbol_name=symbol,
                tag='evaluate', 
                accumulated_expert_rewards=accumulated_expert_rewards
            )
            
        return {} 


if __name__ == "__main__":
    # 這裡可以創建一個 Hyperparameters 實例並啟動訓練
    # 為了簡化，這裡只是一個示例
    class MockHyperparameters:
        def __init__(self):
            self.initial_balance = 100000
            self.leverage = 1
            self.symbols = ["AAPL"] 
            self.train_start_date = "2020-01-01"
            self.train_end_date = "2021-12-31"
            self.test_start_date = "2022-01-01"
            self.test_end_date = "2022-12-31"
            self.metric_for_best_model = "total_assets"
            self.eval_interval = 10
            self.checkpoint_dir = "checkpoints"
            self.checkpoint_interval = 50
            self.data_source = "csv"
            self.use_data_augmentation = False
            self.num_action_space = 3
            self.slide_window = 7 
            self.feature_dim = 66 
            self.look_back_window = 30
            self.transformer_hidden_dim = 128
            self.transformer_num_heads = 4
            self.transformer_num_layers = 2
            self.transformer_dim_feedforward = 512
            self.transformer_dropout_rate = 0.1 
            self.learning_rate = 1e-4
            self.lr_decay_step = 100
            self.lr_decay_gamma = 0.9
            self.clip_range = 0.2
            self.gamma = 0.99
            self.gae_lambda = 0.95
            self.n_epochs = 10
            self.batch_size = 64
            self.vf_coef = 0.5
            self.ent_coef = 0.01
            self.num_episodes = 1000
            self.rollout_length = 2048
            self.save_interval = 100
            self.log_dir = "logs/train"
            self.tensorboard_log_dir = "runs/train"
            self.max_grad_norm = 0.5
            self.enable_checkpoint = True
            self.model_save_dir = "models"
            self.mode = "train" 
            self.train_single_stock = True 
            self.train_valid_split_rate = 0.7
            self.eval_num_episodes = 1 
            self.margin_ratio = 0.0 
            self.verbose = False 
            self.slide_window = 30 

    hp = MockHyperparameters()
    trainer = Trainer(hp)
    trainer.train()
