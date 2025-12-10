import torch
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Callable
import random
from datetime import time
from tqdm import tqdm # 導入 tqdm
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from modules.params import Hyperparameters
from modules.load_data import (DataLoader, 
                               split_df_by_date, 
                               split_df_by_rate, 
                               split_train_valid_test_data, # 導入新的分割函數
                               padding_by_date)
from modules.data_augmentation import DataAugmentation
from modules.dataprocess import DataProcessor
from modules.account import AccountManager
from modules.broker import Broker
from modules.trading_rules import TradingRules
from modules.trading_environment import TradingEnvironment
from modules.network import CustomActorCriticPolicy, TransformerFeaturesExtractor, LSTMFeaturesExtractor
from modules.performance_metrics import PerformanceMetrics
from modules.expert_feedback import ExpertFeedback
from modules.recoder import Recoder


class DynamicDataEvalCallback(EvalCallback):
    """
    自定義的 EvalCallback，支援在評估前動態更新評估環境的數據。
    需要傳入 Trainer 實例以訪問數據更新方法。
    """
    def __init__(self, trainer, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trainer = trainer

    def _on_step(self) -> bool:
        """
        在每個訓練步驟後調用，如果達到評估頻率，則更新評估環境數據並進行評估。
        """
        # 檢查是否達到評估頻率
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # 從 Trainer 獲取當前的驗證數據
            if hasattr(self.trainer, 'current_valid_data') and self.trainer.current_valid_data is not None:
                # 更新評估環境的數據
                self.trainer._update_env_data(self.eval_env, self.trainer.current_valid_data)
        return super()._on_step()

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
        self.recorder = Recoder(self.hp) # 初始化 recorder

        # 透過處理一份樣本數據來動態確定 feature_dim
        # 獲取一份訓練數據樣本
        _, sample_train_data, _, _= next(self._get_data_split(1))
        if self.hp.train_single_stock:
            # -5 是因為 'Date', 'Open', 'High', 'Low', 'Close'
            self.feature_dim = sample_train_data.shape[1] - 5
        else:
            # 多股票模式，從字典中隨機選一個 DataFrame 計算
            first_key = next(iter(sample_train_data))
            self.feature_dim = sample_train_data[first_key].shape[1] - 5
        
        # self.recorder.log_text(f"動態計算的 feature_dim 為: {self.feature_dim}") # 移除此行


        # 計算 total_feature_dim
        time_feature_dim = 1 # dayofweek
        if self.hp.has_hour_minute_features:
            time_feature_dim += 2 # hour, minute
        if self.hp.has_second_features:
            time_feature_dim += 1 # second
        
        # feature_dim 來自 Dataprocess 產生欄位數量，預設扣除 Date 與 OHCP。
        self.total_feature_dim = self.feature_dim + time_feature_dim 

        # 創建環境工廠函數
        def make_env(env_data: Any, mode: str) -> Callable[[], gym.Env]:
            def _init():
                env_account_manager = AccountManager(
                    initial_cash=self.hp.initial_balance,
                    leverage=self.hp.leverage,
                    margin_ratio=self.hp.margin_ratio,
                    verbose=self.hp.verbose
                )
                env_trading_rules = TradingRules(hyperparameters=self.hp)
                env_broker = Broker(
                    account=env_account_manager,
                    trading_rules=env_trading_rules,
                    hyperparameters=self.hp,
                    datetime_series=pd.Series([], dtype='datetime64[ns]'),
                    Sell=self.Sell, Buy=self.Buy, Hold=self.Hold, Fail=self.Fail, Success=self.Success,
                )
                env_expert_feedback = ExpertFeedback(self.hp)
                
                env = TradingEnvironment(
                    account_module=env_account_manager,
                    broker_module=env_broker,
                    trading_rules_module=env_trading_rules,
                    expert_feedback_module=env_expert_feedback,
                    total_feature_dim=self.total_feature_dim,
                    has_hour_minute_features = self.hp.has_hour_minute_features,
                    has_second_features = self.hp.has_second_features,
                    initial_balance=self.hp.initial_balance,
                    look_back_window=self.hp.look_back_window,
                    slide_window=self.hp.slide_window,
                    mode=mode,
                    buy=self.Buy, 
                    sell= self.Sell,
                    hold=self.Hold, 
                    hp=self.hp,
                    data=env_data # 數據在環境創建時傳入
                )
                env = ActionMasker(env, action_mask_fn=lambda env: env.action_masks())
                # 將環境包裝在 Monitor 中以記錄訓練日誌
                return Monitor(env, self.hp.log_dir)
            return _init

        # 初始化訓練環境和評估環境
        # 數據將在 _get_data_split 中動態生成並傳入
        self.env = DummyVecEnv([make_env(None, "train")]) # 初始為 None，數據將在訓練循環中更新
        self.eval_env = DummyVecEnv([make_env(None, "eval")]) # 初始為 None，數據將在訓練循環中更新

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

        
        self.model = MaskablePPO(
            CustomActorCriticPolicy,
            self.env,
            learning_rate=self.hp.learning_rate,
            n_steps=self.hp.rollout_length,
            batch_size=self.hp.ppo_mini_batch_size,
            n_epochs=self.hp.ppo_epochs,
            gamma=self.hp.ppo_gamma,
            gae_lambda=self.hp.ppo_gae_lambda,
            clip_range=self.hp.ppo_clip_epsilon,
            ent_coef=self.hp.ppo_entropy_coef,
            vf_coef=self.hp.ppo_value_loss_coef,
            max_grad_norm=self.hp.max_grad_norm,
            tensorboard_log=self.hp.tensorboard_log_dir,
            policy_kwargs={
                "features_extractor_class": features_extractor_class,
                "features_extractor_kwargs": features_extractor_kwargs,
                "net_arch": [dict(pi=[self.hp.transformer_hidden_dim, self.hp.transformer_hidden_dim], vf=[self.hp.transformer_hidden_dim, self.hp.transformer_hidden_dim])] if self.hp.nn_model_type == 'Transformer' else [dict(pi=[self.hp.lstm_hidden_size, self.hp.lstm_hidden_size], vf=[self.hp.lstm_hidden_size, self.hp.lstm_hidden_size])],
            },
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

        # 初始化自定義的 DynamicDataEvalCallback
        self.eval_callback = DynamicDataEvalCallback(
            self,
            self.eval_env,
            best_model_save_path=self.hp.model_save_dir,
            log_path=self.hp.log_dir,
            eval_freq=self.hp.evaluation_interval * self.hp.rollout_length, # 評估頻率應基於 timesteps
            n_eval_episodes=self.hp.eval_num_episodes,
            deterministic=True,
            render=False,
            callback_on_new_best=None, # 自定義保存邏輯
            verbose=1,
        )
        
        # 在環境創建後初始化 PerformanceMetrics
        self.performance_metrics = PerformanceMetrics(
            initial_cash=self.hp.initial_balance,
            hyperparameters=self.hp,
            Buy=self.Buy, Sell=self.Sell, Hold=self.Hold,
        )

    def _get_train_valid_data_for_symbol(self, symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        為單一股票獲取訓練和驗證數據。
        """
        df = self.raw_stocks_data[symbol].copy()
        
        if self.hp.use_data_augmentation:
            df = self.data_augmentation.augment_data(df)
            self.recorder.log_text(f"已對 {symbol} 數據進行增生。")
        
        train_df, valid_df, _ = split_train_valid_test_data(
            df, 
            self.hp.train_start_date, 
            self.hp.train_end_date, 
            self.hp.test_start_date, 
            self.hp.test_end_date,
            self.hp.train_valid_split_rate
        )
        return train_df, valid_df

    def _get_test_data_for_symbol(self, symbol: str) -> pd.DataFrame:
        """
        為單一股票獲取測試數據。
        """
        df = self.raw_stocks_data[symbol].copy()
        _, _, test_df = split_train_valid_test_data(
            df, 
            self.hp.train_start_date, 
            self.hp.train_end_date, 
            self.hp.test_start_date, 
            self.hp.test_end_date,
            self.hp.train_valid_split_rate
        )
        return test_df

    def _prepare_single_stock_split(self, iteration_index: int) -> tuple[Any, Any, Any, Any]:
        """
        準備單一股票的數據分割，用於訓練或評估。

        Args:
            iteration_index (int): 當前迭代的索引，用於評估模式下選擇股票。

        Returns:
            tuple[Any, Any, Any, Any]: 股票代碼、訓練數據、驗證數據和測試數據。
        """
        if self.hp.mode == "train":
            # 在訓練模式下，從所有股票中隨機選擇一個
            symbol = random.choice(list(self.data_loader.load_all_stock_data().keys()))
        elif self.hp.mode == "evaluate":
            # 在評估模式下，按順序選擇股票
            all_symbols = list(self.data_loader.load_all_stock_data().keys())
            symbol = all_symbols[iteration_index % len(all_symbols)]
        else:
            raise ValueError(f"不支援的模式: {self.hp.mode}")

        df = self.data_loader.load_single_stock_data(symbol)
        df = self.data_processor.process_data(df)

        # 數據增生只應用於訓練數據
        train_df, valid_df, test_df = split_train_valid_test_data(
            df,
            self.hp.train_start_date,
            self.hp.train_end_date,
            self.hp.test_start_date,
            self.hp.test_end_date,
            self.hp.train_valid_split_rate,
            slide_window=self.hp.slide_window
        )

        if self.hp.use_data_augmentation:
            train_df = self.data_augmentation.augment_data(train_df)
            self.recorder.log_text(f"已對 {symbol} 訓練數據進行增生。")
        
        self.recorder.log_text(f"{symbol} 數據分割完成。")
        return symbol, train_df, valid_df, test_df
    
    def _prepare_multi_stock_split(self) -> tuple[Any, Any, Any]:
        """
        準備多股票的數據分割，用於訓練或評估。

        Returns:
            tuple[Any, Any, Any]: 訓練數據、驗證數據和測試數據。
        """
        all_symbols = self.data_loader.load_all_stock_data().keys()
        
        train_data = {}
        valid_data = {}
        test_data = {}

        for symbol in all_symbols:
            df = self.data_loader.load_single_stock_data(symbol)
            df = self.data_processor.process_data(df)

            train_df, valid_df, test_df = split_train_valid_test_data(
                df,
                self.hp.train_start_date,
                self.hp.train_end_date,
                self.hp.test_start_date,
                self.hp.test_end_date,
                self.hp.train_valid_split_rate,
                slide_window=self.hp.slide_window
            )

            if self.hp.use_data_augmentation:
                train_df = self.data_augmentation.augment_data(train_df)
                self.recorder.log_text(f"已對 {symbol} 訓練數據進行增生。")
            
            train_data[symbol] = train_df
            valid_data[symbol] = valid_df
            test_data[symbol] = test_df
        
        train_data = padding_by_date(train_data)
        valid_data = padding_by_date(valid_data)
        test_data = padding_by_date(test_data)
        
        self.recorder.log_text("所有股票數據分割完成。")
        return train_data, valid_data, test_data

    def _get_data_split(self, iter_n: int) -> Any:
        """
        處理數據載入、增生和分割。
        根據訓練模式和單一/多股票設定，生成訓練/驗證或測試數據。

        Args:
            iter_n (int): 迭代次數，通常為劇集數或評估股票數。

        Yields:
            Any: 準備好的數據。在訓練模式下為 (symbol, train_data, valid_data, test_data)，在評估模式下為 (symbol, test_data)。
        """
        # 初始化數據載入、處理和增生模組
        self.data_loader = DataLoader(self.hp)
        self.data_processor = DataProcessor(self.hp)
        self.data_augmentation = DataAugmentation(self.hp)

        if self.hp.train_single_stock:
            for i in range(iter_n):
                symbol, train_data, valid_data, test_data = self._prepare_single_stock_split(i)
                yield symbol, train_data, valid_data, test_data
        else:
            # 多股票模式下，數據只載入和處理一次
            train_data, valid_data, test_data = self._prepare_multi_stock_split()
            if self.hp.mode == "train":
                yield None, train_data, valid_data, None # 多股票模式下不返回單一 symbol
            elif self.hp.mode == "evaluate":
                yield None, None, None, test_data # 多股票評估模式下只返回 test_data

    def _update_env_data(self, env, data):
        """
        更新 DummyVecEnv 中所有子環境的數據。

        Args:
            env (DummyVecEnv): 向量化環境。
            data (Any): 要設定的數據。
        """
        # 檢查數據類型，如果是字典（多股票模式），則不支援
        if isinstance(data, dict):
            raise NotImplementedError("多股票模式尚未實作，請設定 train_single_stock=True。")
        # 使用 env_method 呼叫每個子環境的 set_data 方法
        env.env_method("set_data", data)
        # 注意：set_data 方法現在會自動更新 broker_module 的 datetime_series

    def _update_environment_data(self, train_data: Any, valid_data: Any):
        """
        更新訓練環境和評估環境的數據。

        Args:
            train_data (Any): 用於訓練的數據。
            valid_data (Any): 用於驗證/評估的數據。
        """
        if train_data is not None:
            self._update_env_data(self.env, train_data)
        if valid_data is not None:
            self._update_env_data(self.eval_env, valid_data)

    def _log_episode_results(self, total_reward: float, step_count: int, info:Dict[str, Any]):
        final_portfolio_value = info['total_assets']
        self.recorder.log_text(f"Episode {self.current_episode + 1}: Total Reward = {total_reward:.2f}, Steps = {step_count}, Final Portfolio Value = {final_portfolio_value:.2f}")
        
        if self.hp.mode == 'train':
            self.recorder.log_scaler(
                tag="train/total_reward", scalar_value=total_reward, global_step=self.current_episode, write_type="scalar"
            )
            self.recorder.log_scaler(
                tag="train/final_portfolio_value", scalar_value=final_portfolio_value, global_step=self.current_episode, write_type="scalar"
            )
            # Stable-Baselines3 會自動處理學習率排程，無需手動記錄
            # current_lr = self.optimizer.param_groups[0]['lr']
            # self.recorder.log_scaler(
            #     tag="train/learning_rate", scalar_value=current_lr, global_step=self.current_episode, write_type="scalar"
            # )

    def _handle_evaluation_and_model_save(self, episode: int) -> Dict[str, float]:
        # EvalCallback 會自動處理模型保存和評估，此方法不再需要
        return {}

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
            # 合併 trade_log 和 portfolio_value_history 並輸出為 CSV
            trade_df = pd.DataFrame(trade_log)
            portfolio_df = pd.DataFrame({
                'Date': dates,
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
               accumulated_expert_rewards is not None and \
               self.hp.log_expert_rewards:
                
                expert_rewards_df = pd.DataFrame(accumulated_expert_rewards)
                # Assuming the length matches, otherwise need more sophisticated merging
                if len(expert_rewards_df) == len(merged_df):
                    merged_df = pd.concat([merged_df, expert_rewards_df], axis=1)

            # 輸出合併後的 DataFrame
            file_name_suffix = f"{symbol_name}_trade_log.csv"
            self.recorder.log_dataframe(merged_df, name=file_name_suffix)
        else:
            raise ValueError(f"不支援的模式: {self.hp.mode}")

        return metrics

    def _log_expert_rewards(self, expert_rewards: Dict, step_count: int, label: str):
        for rule_name, rule_reward_list in expert_rewards.items():
            if rule_reward_list: # 確保列表不為空
                self.recorder.log_histogram(
                    tag=f"{label}/expert_rewards/{rule_name}",
                    values=np.array(rule_reward_list),
                    global_step=self.current_episode
                )

    def train(self):
        """
        執行訓練循環。
        """
        if self.hp.mode == "evaluate":
            self.evaluate()
            return

        # 初始化數據迭代器
        data_iterator = self._get_data_split(self.hp.num_episodes)

        for episode in range(self.hp.num_episodes):
            # 獲取當前episode的數據
            try:
                symbol, train_data, valid_data, test_data = next(data_iterator)
            except StopIteration:
                # 如果迭代器耗盡，則重新創建迭代器
                data_iterator = self._get_data_split(self.hp.num_episodes - episode)
                symbol, train_data, valid_data, test_data = next(data_iterator)

            # 設置當前的驗證數據，供 DynamicDataEvalCallback 使用
            self.current_valid_data = valid_data

            # 更新環境數據
            self._update_environment_data(train_data, valid_data)

            # 重置訓練環境，因為數據已經更新
            self.env.reset()

            # 訓練一個rollout，並使用 DynamicDataEvalCallback 進行評估和模型保存
            self.model.learn(
                total_timesteps=self.hp.rollout_length,
                callback=self.eval_callback,  # 使用自定義回調進行評估
                log_interval=1,
                tb_log_name=f"PPO_Training_episode_{episode}",
                reset_num_timesteps=False,  # 我們希望累計時間步數
                progress_bar=self.hp.enable_tqdm,
            )

            # 記錄當前 episode 的訓練進度
            self.recorder.log_text(f"Episode {episode} 訓練完成。")

        self.recorder.close()

    def choose_evaluate_data(self, data):
        symbol, train_data, valid_data, test_data = data
        if self.hp.evaluate_data == 'train':
            return symbol, train_data
        elif self.hp.evaluate_data == 'validate':
            return symbol, valid_data
        elif self.hp.evaluate_data == 'test':
            return symbol, test_data
        else:
            raise ValueError(f"不支援的模式: {self.hp.evaluate_data}")

    def evaluate(self, training_episode: Optional[int] = None) -> Dict[str, float]:
        """
        執行評估循環，使用 stable-baselines3 的模型進行預測。
        """
        if self.eval_env is None:
            raise ValueError("評估環境未初始化。")

        if self.hp.mode == "evaluate":
            data_iterator = self._get_data_split(len(self.raw_stocks_data))
        else:
            data_iterator = range(1)
        
        for episode, data in enumerate(data_iterator):
            symbol = ''
            if self.hp.mode == "evaluate":
                symbol, choose_data = self.choose_evaluate_data(data)
                self._update_env_data(self.eval_env, choose_data)
            
            # 重置環境（DummyVecEnv 返回一個數組，形狀為 (num_envs, *obs_shape)）
            observations = self.eval_env.reset()
            done = False
            episode_rewards = []
            accumulated_expert_rewards = {}
            
            step_count = 0
            while not done:
                # 獲取動作遮罩（如果環境支援）
                action_masks = None
                
                action_masks_list = self.eval_env.env_method("action_masks")
                action_masks = action_masks_list[0]  # 假設只有一個子環境
                
                # 使用模型預測動作
                if action_masks is not None:
                    # 使用 MaskablePPO 的 predict 方法，傳遞動作遮罩
                    action, _ = self.model.predict(observations, deterministic=True, action_masks=action_masks)
                else:
                    # 使用標準 PPO 的 predict 方法
                    action, _ = self.model.predict(observations, deterministic=True)
                
                # 執行動作（DummyVecEnv 期望動作是一個數組，形狀為 (num_envs,)）
                observations, rewards, terminateds, truncateds, infos = self.eval_env.step(action)
                done = terminateds[0] or truncateds[0]  # 假設只有一個環境
                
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

            # 在評估循環結束後，獲取所需的數據
            # 注意：由於我們只有一個環境，我們可以從第一個子環境獲取數據
            current_trade_log = self.eval_env.env_method("trade_log")[0]
            current_portfolio_history = self.eval_env.env_method("portfolio_value_history")[0]
            current_dates = self.eval_env.env_method("datetime")[0]

            metrics = self._calculate_and_log_evaluation_metrics(
                training_episode,
                episode,
                current_trade_log,
                current_portfolio_history,
                current_dates,
                symbol_name=symbol,
                tag='eval',
                accumulated_expert_rewards=accumulated_expert_rewards)

            # 記錄評估階段的單集總獎勵
            if self.hp.mode == 'train' and training_episode is not None:
                self.recorder.log_scaler(tag=f"eval/episode_total_reward", scalar_value=sum(episode_rewards), global_step=training_episode, write_type="scalar")
            
        return metrics # 在評估模式下返回指標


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
            self.ppo_clip_epsilon = 0.2
            self.ppo_gamma = 0.99
            self.ppo_gae_lambda = 0.95
            self.ppo_epochs = 10
            self.ppo_mini_batch_size = 64
            self.ppo_value_loss_coef = 0.5
            self.ppo_entropy_coef = 0.01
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
