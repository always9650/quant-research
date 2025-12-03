import torch
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
import random
from datetime import time
from tqdm import tqdm # 導入 tqdm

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
from modules.network import Transformer, LSTMNetwork
from modules.performance_metrics import PerformanceMetrics
from modules.expert_feedback import ExpertFeedback
from modules.recoder import Recoder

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

        self._initialize_data_core_modules()
        self._load_and_process_all_stock_data() # 提前載入數據以確定 feature_dim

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
        
        self.recorder.log_text(f"動態計算的 feature_dim 為: {self.feature_dim}")

        self._initialize_network_and_optimizer()
        self._initialize_ppo_parameters()
        self._initialize_tracking_variables()

        self.env: Optional[TradingEnvironment] = None
        self.eval_env: Optional[TradingEnvironment] = None

        if self.hp.mode == "train":
            self._create_environment(mode="train")
            self._create_environment(mode="eval") # 為訓練過程中的評估初始化評估環境
        elif self.hp.mode == "evaluate":
            self._create_environment(mode="eval")

        # 如果提供了模型路徑，則載入模型
        if self.hp.model_path:
            self.policy_value_network.load_state_dict(torch.load(self.hp.model_path, map_location=self.device))
            self.recorder.log_text(f"已載入模型: {self.hp.model_path}")
        elif self.hp.mode == "evaluate":
            # 如果是評估模式但未提供模型路徑，則發出警告
            self.recorder.log_text("警告: 評估模式未提供模型路徑。")

    def _initialize_data_core_modules(self):
        self.data_loader = DataLoader(self.hp)
        self.data_augmentation = DataAugmentation(self.hp)
        self.data_processor = DataProcessor(self.hp)
        self.recorder = Recoder(self.hp)
        self.performance_metrics: Optional[PerformanceMetrics] = None

    def _initialize_network_and_optimizer(self):
        # 計算 total_feature_dim
        time_feature_dim = 1 # dayofweek
        if self.hp.has_hour_minute_features:
            time_feature_dim += 2 # hour, minute
        if self.hp.has_second_features:
            time_feature_dim += 1 # second
        
        # feature_dim 來自 Dataprocess 產生欄位數量，預設扣除 Date 與 OHCP。
        self.total_feature_dim = self.feature_dim + time_feature_dim 

        if self.hp.nn_model_type == 'Transformer':
            self.policy_value_network = Transformer(
                n_step=self.hp.slide_window,
                feature_dim=self.total_feature_dim, # 使用計算出的 total_feature_dim
                num_actions=self.hp.num_action_space,
                num_encoder_layers=self.hp.transformer_num_layers,
                d_model=self.hp.transformer_hidden_dim,
                nhead=self.hp.transformer_num_heads,
                dim_feedforward=self.hp.transformer_dim_feedforward,
                dropout_rate=self.hp.transformer_dropout_rate
            ).to(self.device)
        elif self.hp.nn_model_type == 'LSTM':
            self.policy_value_network = LSTMNetwork(
                n_step=self.hp.slide_window,
                feature_dim=self.total_feature_dim,
                num_actions=self.hp.num_action_space,
                hidden_size=self.hp.lstm_hidden_size,
                num_layers=self.hp.lstm_num_layers,
                dropout_rate=self.hp.lstm_dropout_rate
            ).to(self.device)
        else:
            raise ValueError(f"不支援的網路模型: {self.hp.nn_model_type}")

        self.optimizer = optim.Adam(self.policy_value_network.parameters(), lr=self.hp.learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=self.hp.lr_decay_step, gamma=self.hp.lr_decay_gamma)

    def _initialize_ppo_parameters(self):
        self.clip_epsilon = self.hp.ppo_clip_epsilon
        self.gamma = self.hp.ppo_gamma
        self.gae_lambda = self.hp.ppo_gae_lambda
        self.ppo_epochs = self.hp.ppo_epochs
        self.mini_batch_size = self.hp.ppo_mini_batch_size
        self.value_loss_coef = self.hp.ppo_value_loss_coef
        self.entropy_coef = self.hp.ppo_entropy_coef
        self.sampling_temperature = self.hp.sampling_temperature # 新增採樣溫度

    def _initialize_tracking_variables(self):
        self.buffer = []
        self.best_metric_value = -float('inf')
        self.best_model_path = ""

    def _load_and_process_all_stock_data(self):
        """
        載入所有股票數據並進行預處理。
        """
        self.raw_stocks_data = {}
        for df, symbol in self.data_loader.load_stocks(self.hp.symbols):
            self.raw_stocks_data[symbol] = df
            if self.raw_stocks_data[symbol].empty:
                self.recorder.log_text(f"警告: 股票 {symbol} 的數據為空。")
                del self.raw_stocks_data[symbol]
        
        if not self.raw_stocks_data:
            raise ValueError("沒有可用的股票數據進行訓練或評估。")

    def _create_environment(self, mode: str):
        """
        根據模式創建訓練或評估環境。
        數據將在訓練或評估循環中通過 set_data 方法設置。

        Args:
            mode (str): 環境模式 ("train" 或 "eval")。
        """
        env_account_manager = AccountManager(
            initial_cash=self.hp.initial_balance,
            leverage=self.hp.leverage,
            margin_ratio=self.hp.margin_ratio, # 新增 margin_ratio
            verbose=self.hp.verbose # 從 hyperparameters 獲取 verbose
        )
        env_trading_rules = TradingRules(hyperparameters=self.hp)
        env_broker = Broker(
            account=env_account_manager,
            trading_rules=env_trading_rules,
            hyperparameters=self.hp,
            datetime_series=pd.Series([], dtype='datetime64[ns]'), # 初始為空，將在 set_data 中更新
            Sell=self.Sell, Buy=self.Buy, Hold=self.Hold, Fail=self.Fail, Success=self.Success,
        )
        env_expert_feedback = ExpertFeedback(self.hp)
        target_env = "env" if mode == "train"  else "eval_env"

        # 創建 TradingEnvironment 實例，但不傳入 data
        # data 將在訓練或評估循環中動態設置
        environment = TradingEnvironment(
            account_module=env_account_manager,
            broker_module=env_broker,
            trading_rules_module=env_trading_rules,
            expert_feedback_module=env_expert_feedback,
            total_feature_dim=self.total_feature_dim, # 傳入計算出的 total_feature_dim
            has_hour_minute_features = self.hp.has_hour_minute_features,
            has_second_features = self.hp.has_second_features,
            initial_balance=self.hp.initial_balance,
            look_back_window=self.hp.look_back_window,
            slide_window=self.hp.slide_window, # 新增 slide_window
            mode=mode,
            buy=self.Buy, 
            sell= self.Sell,
            hold=self.Hold, 
            hp=self.hp,
            data=None # 初始為 None，數據將通過 set_data 更新
        )

        if target_env == "env":
            self.env = environment
        else:
            self.eval_env = environment
        
        # 在環境創建後初始化 PerformanceMetrics
        self.performance_metrics = PerformanceMetrics(
            initial_cash=self.hp.initial_balance,
            hyperparameters=self.hp,
            Buy=self.Buy, Sell=self.Sell, Hold=self.Hold,
        )

    def _save_checkpoint(self, episode: int, metrics: Dict[str, float]):
        """
        保存訓練過程中的檢查點。

        Args:
            episode (int): 當前的訓練劇集數。
            metrics (Dict[str, float]): 當前評估的績效指標。
        """
        checkpoint_path = f"{self.hp.checkpoint_dir}/checkpoint_episode_{episode + 1}.pth"
        torch.save({
            'episode': episode,
            'policy_value_network_state_dict': self.policy_value_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_metric_value': self.best_metric_value,
            'best_model_path': self.best_model_path,
            'metrics': metrics
        }, checkpoint_path)
        self.recorder.log(f"檢查點已保存至 {checkpoint_path}")

    def _augment_and_split_single_stock_data(self, symbol: str,) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        對單一股票數據進行增生（如果啟用）和按日期分割。

        Args:
            stock_data (pd.DataFrame): 原始股票數據。
            end_date (str): 分割數據的結束日期。
            start_date (Optional[str]): 分割數據的開始日期，僅在評估模式下使用。

        Returns:
            pd.DataFrame: 處理後的股票數據。
        """
        stock_data = self.raw_stocks_data[symbol]

        if self.hp.use_data_augmentation and self.hp.mode == "train":
            df = self.data_augmentation.augment_data(stock_data)
            df = self.data_processor.process(df)
        else:
            df = self.data_processor.process(stock_data)

        split_data = split_df_by_date(df, end=self.hp.train_end_date, column_name="Date")
        train_data, valid_data = split_df_by_rate(split_data, self.hp.train_valid_split_rate)
        test_data = split_df_by_date(df, start=self.hp.test_start_date, column_name="Date")

        return train_data, valid_data.reset_index(drop=True), test_data.reset_index(drop=True)

    def _prepare_single_stock_split(self, iteration_index: int) -> tuple[Any, Any]:
        """
        準備單一股票的數據分割，用於訓練或評估。

        Args:
            iteration_index (int): 當前迭代的索引，用於評估模式下選擇股票。

        Returns:
            tuple[Any, Any]: 訓練數據和驗證數據（訓練模式），或測試數據（評估模式）。
        """
        if self.hp.mode == "train":
            symbol = random.choice(list(self.raw_stocks_data.keys()))    
        elif self.hp.mode == "evaluate":
            symbol = list(self.raw_stocks_data.keys())[iteration_index]
        else:
            raise ValueError(f"不支援的模式: {self.hp.mode}")
        
        train_data, valid_data, test_data = self._augment_and_split_single_stock_data(symbol)

        return symbol, train_data, valid_data, test_data
    
    def _prepare_multi_stock_split(self) -> tuple[Any, Any]:
        """
        準備多股票的數據分割，用於訓練或評估。

        Returns:
            tuple[Any, Any]: 訓練數據和驗證數據（訓練模式），或測試數據（評估模式）。
        """
        if self.hp.mode == "train":
            train_data = {}
            valid_data = {}
            for symbol in self.raw_stocks_data.keys():
                train_df, valid_df = self._get_train_valid_data_for_symbol(symbol)
                train_data[symbol] = train_df
                valid_data[symbol] = valid_df
            
            train_data = padding_by_date(train_data)
            valid_data = padding_by_date(valid_data)
            return train_data, valid_data
        elif self.hp.mode == "evaluate":
            test_data = {}
            for symbol in self.raw_stocks_data.keys():
                test_df = self._get_test_data_for_symbol(symbol)
                test_data[symbol] = test_df
            
            test_data = padding_by_date(test_data)
            return test_data, None
        else:
            raise ValueError(f"不支援的模式: {self.hp.mode}")

    def _get_data_split(self, iter_n: int) -> Any:
        """
        處理數據載入、增生和分割。
        根據訓練模式和單一/多股票設定，生成訓練/驗證或測試數據。

        Args:
            iter_n (int): 迭代次數，通常為劇集數或評估股票數。

        Yields:
            Any: 準備好的數據。在訓練模式下為 (train_data, valid_data)，在評估模式下為 test_data。
        """
        for i in range(iter_n):
            if self.hp.train_single_stock:
                symbol, train_data, valid_data, test_data = self._prepare_single_stock_split(i)
                yield symbol, train_data, valid_data, test_data
            else:
                data, valid_data = self._prepare_multi_stock_split()
                if self.hp.mode == "train":
                    yield data, valid_data
                elif self.hp.mode == "evaluate":
                    yield data

    def _update_environment_data(self, train_data: Any, valid_data: Any):
        """
        更新訓練環境和評估環境的數據。

        Args:
            train_data (Any): 用於訓練的數據。
            valid_data (Any): 用於驗證/評估的數據。
        """
        if train_data is not None:
            self.env.set_data(train_data)
            self.env.broker_module.set_datetime_series(self.env.datetime)
        if valid_data is not None:
            # valid_data = valid_data.reset_index(drop=True)
            self.eval_env.set_data(valid_data)
            self.eval_env.broker_module.set_datetime_series(self.eval_env.datetime)

    def _process_state_for_network(self, state: Any) -> torch.Tensor:
        """
        將環境返回的原始狀態轉換為神經網路所需的 PyTorch 張量格式。
        處理單股票和多股票狀態。

        Args:
            state (Any): 環境返回的原始狀態。

        Returns:
            torch.Tensor: 網路輸入張量。
        """
        if isinstance(state, dict):
            state_tensors = []
            for symbol in state.keys():
                state_tensors.append(torch.tensor(state[symbol], dtype=torch.float32, device=self.device))
            if not state_tensors:
                self.recorder.log("警告: 沒有可用的股票狀態，返回空張量。")
                return torch.empty(0, self.hp.slide_window, self.total_feature_dim, device=self.device) # 使用 total_feature_dim
            return torch.stack(state_tensors).reshape(len(state_tensors), self.hp.slide_window, self.total_feature_dim) # 使用 total_feature_dim
        else:
            return torch.tensor(state, dtype=torch.float32, device=self.device).reshape(1, self.hp.slide_window, self.total_feature_dim) # 使用 total_feature_dim

    def _select_action_and_value(self, state: Any, valid_actions: Optional[List[int]] = None, is_eval: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        根據當前狀態，通過策略網路選擇動作、計算對數機率和預測價值。
        處理多股票情況下的動作和價值聚合，並根據 is_eval 參數決定是採樣動作還是選擇確定性動作。

        Args:
            state (Any): 環境返回的原始狀態。
            valid_actions (Optional[List[int]]): 合法動作列表，用於動作遮罩。
            is_eval (bool): 是否為評估模式。

        Returns:
            tuple: 包含動作、對數機率和價值的元組。
        """
        state_tensor = self._process_state_for_network(state)
        
        if state_tensor.numel() == 0: # 檢查是否為空張量
            num_actions = self.hp.num_action_space
            random_action = torch.tensor(random.randint(0, num_actions - 1), device=self.device)
            return random_action, torch.tensor(0.0, device=self.device), torch.tensor(0.0, device=self.device)

        action_logits, value = self.policy_value_network(state_tensor)

        if isinstance(state, dict) and state_tensor.shape[0] > 1:
            action_logits = torch.mean(action_logits, dim=0, keepdim=True)
            value = torch.mean(value, dim=0, keepdim=True)

        # 應用動作遮罩 (Action Masking)
        if self.hp.mode == "train" and valid_actions is not None:
            mask = torch.full(action_logits.shape, float('-inf'), device=self.device)
            mask[:, valid_actions] = 0
            action_logits += mask

        if is_eval:
            action = torch.argmax(action_logits, dim=-1)
            log_prob = torch.tensor(0.0, device=self.device)
        else:
            dist = torch.distributions.Categorical(logits=action_logits / self.sampling_temperature)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        
        return action, log_prob, value.squeeze(0)

    def _handle_ppo_update_and_scheduler(self):
        """
        檢查緩衝區是否達到 rollout_length，然後執行 PPO 演算法更新並調整學習率。
        """
        if len(self.buffer) >= self.hp.rollout_length:
            self._ppo_update()
            if self.scheduler:
                self.scheduler.step()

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
            # 記錄當前學習率
            current_lr = self.optimizer.param_groups[0]['lr']
            self.recorder.log_scaler(
                tag="train/learning_rate", scalar_value=current_lr, global_step=self.current_episode, write_type="scalar"
            )

    def _handle_evaluation_and_model_save(self, episode: int) -> Dict[str, float]:
        eval_metrics = {}
        if (episode + 1) % self.hp.evaluation_interval == 0: # 修正為 evaluation_interval
            eval_metrics = self.evaluate(training_episode=episode)
            self._save_best_model(episode, eval_metrics)
        return eval_metrics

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

    def _save_best_model(self, episode: int, metrics: Dict[str, float]):
        """
        根據評估指標保存最佳模型。

        Args:
            episode (int): 當前的訓練劇集數。
            metrics (Dict[str, float]): 當前評估的績效指標。
        """
        metric_name = self.hp.metric_for_best_model
        current_metric_value = metrics.get(metric_name)

        # Check if the metric is available
        if current_metric_value is None:
            # Provide a more specific warning if the metric is not found in the returned metrics
            available_metrics = list(metrics.keys())
            self.recorder.log_text(f"警告: 無法找到指標 '{metric_name}'。可用的指標有: {available_metrics}。不保存最佳模型。")
            return

        # For metrics like 'total_assets' and 'profit_factor', we want to maximize.
        # The current logic `current_metric_value > self.best_metric_value` already handles maximization.
        # If there were minimization metrics, we would need to adjust `self.best_metric_value` initialization and comparison.
        
        # Assuming maximization for all metrics for now, as per the original code's implication.
        # If 'total_assets' or 'profit_factor' are chosen, they are maximized.
        if current_metric_value > self.best_metric_value:
            self.best_metric_value = current_metric_value
            # Ensure the metric name in the path is consistent
            self.best_model_path = f"{self.hp.model_dir}/best_model_episode_{episode + 1}_{metric_name}_{current_metric_value:.4f}.pth"
            torch.save(self.policy_value_network.state_dict(), self.best_model_path)
            self.recorder.log_text(f"新的最佳模型已保存至 {self.best_model_path}，指標 '{metric_name}' = {self.best_metric_value:.4f}")

    def _ppo_update(self):
        """
        執行 PPO 演算法更新。
        """
        states, actions, rewards, next_states, dones, old_log_probs, old_values = zip(*self.buffer)

        states = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.array(actions), dtype=torch.long, device=self.device)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32, device=self.device)
        
        # 對獎勵進行標準化
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        
        dones = torch.tensor(np.array(dones), dtype=torch.float32, device=self.device)
        old_log_probs = torch.tensor(np.array(old_log_probs), dtype=torch.float32, device=self.device)
        old_values = torch.tensor(np.array(old_values), dtype=torch.float32, device=self.device)

        # 計算目標價值 (Target Value)
        with torch.no_grad():
            # 處理 next_states 可能為多個股票的情況
            if isinstance(next_states[-1], dict):
                # 如果是多股票，需要處理每個股票的最後一個狀態
                next_values_list = []
                for symbol in next_states[-1].keys():
                    next_state_tensor = torch.tensor(np.array(next_states[-1][symbol]), dtype=torch.float32, device=self.device).unsqueeze(0)
                    _, next_val = self.policy_value_network(next_state_tensor)
                    next_values_list.append(next_val.squeeze(0))
                next_values = torch.mean(torch.stack(next_values_list), dim=0) # 取平均值作為多股票的價值
            else:
                # 單股票情況
                _, next_values = self.policy_value_network(torch.tensor(np.array(next_states[-1]), dtype=torch.float32, device=self.device).unsqueeze(0))
                next_values = next_values.squeeze(0)
            
            returns = torch.zeros_like(rewards, device=self.device)
            R = next_values * (1 - dones[-1]) # 處理最後一個狀態的價值
            for i in reversed(range(len(rewards))):
                R = rewards[i] + self.gamma * R * (1 - dones[i])
                returns[i] = R
            
            # 計算優勢 (Advantages)
            advantages = returns - old_values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO 訓練多個 epoch
        for _ in range(self.ppo_epochs):
            # 隨機採樣 mini-batch
            indices = torch.randperm(len(states))
            for start_idx in range(0, len(states), self.mini_batch_size):
                end_idx = start_idx + self.mini_batch_size
                batch_indices = indices[start_idx:end_idx]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_old_values = old_values[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]

                # 獲取當前策略的輸出
                action_probs, values = self.policy_value_network(batch_states)
                values = values.squeeze(-1) # 確保 value 的形狀正確

                dist = torch.distributions.Categorical(logits=action_probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                # 計算策略損失 (Policy Loss)
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # 計算價值損失 (Value Loss)
                value_loss = torch.nn.functional.mse_loss(values, batch_returns)

                # 總損失
                loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy

                # 優化
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_value_network.parameters(), self.hp.max_grad_norm)
                self.optimizer.step()

        # 記錄 PPO 損失到 TensorBoard
        if self.hp.mode == 'train':
            self.recorder.log_scaler(tag="ppo/policy_loss", scalar_value=policy_loss.item(), global_step=self.current_episode, write_type="scalar")
            self.recorder.log_scaler(tag="ppo/value_loss", scalar_value=value_loss.item(), global_step=self.current_episode, write_type="scalar")
            self.recorder.log_scaler(tag="ppo/entropy", scalar_value=entropy.item(), global_step=self.current_episode, write_type="scalar")
            self.recorder.log_scaler(tag="ppo/total_loss", scalar_value=loss.item(), global_step=self.current_episode, write_type="scalar")

        self.buffer.clear() # 清空緩衝區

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
        self.current_episode = 0
        
        # 根據 enable_tqdm 決定是否使用 tqdm
        data_iterator = self._get_data_split(self.hp.num_episodes)
        if self.hp.enable_tqdm:
            data_iterator = tqdm(data_iterator, total=self.hp.num_episodes, desc="訓練劇集")

        for _, train_data, valid_data, _ in data_iterator:
            
            if train_data is None or valid_data is None: # 檢查任一數據為空
                self.recorder.log_text(f"警告: Episode {self.current_episode} 訓練或驗證數據準備失敗，跳過此劇集。")
                if self.hp.enable_tqdm:
                    data_iterator.update(1) # 如果跳過，也要更新 tqdm 進度
                continue # 如果沒有數據，跳過此劇集
            self._update_environment_data(train_data, valid_data)
            
            # Ensure the network is in training mode at the start of each episode
            self.policy_value_network.train()
            state = self.env.reset()
            valid_actions = self.env.get_valid_actions() # 獲取初始合法動作
            
            done = False
            total_reward = 0
            step_count = 0
            accumulated_expert_rewards = {}

            while not done:
                action, log_prob, value = self._select_action_and_value(state, valid_actions=valid_actions)
                if action.numel() == 0: # 如果沒有可用的股票狀態，_select_action_and_value 會返回空張量
                    break
                next_state, reward, done, info = self.env.step(action.item())
                valid_actions = info.get("valid_actions") # 獲取下一個狀態的合法動作

                if self.hp.log_expert_rewards:
                    current_expert_rewards = info.get("expert_rewards", {})
                    for key, val in current_expert_rewards.items():
                        if key not in accumulated_expert_rewards:
                            accumulated_expert_rewards[key] = []
                        accumulated_expert_rewards[key].append(val)

                self.buffer.append((state, action.item(), reward, next_state, done, log_prob.item(), value.item()))

                state = next_state
                total_reward += reward
                step_count += 1

                self._handle_ppo_update_and_scheduler()

                if done:
                    # 如果劇集結束，但緩衝區還有數據，則進行最後一次更新
                    self._handle_ppo_update_and_scheduler()
                    break
            
            if self.hp.log_expert_rewards:
                self._log_expert_rewards(accumulated_expert_rewards, self.current_episode, label='train')

            self._calculate_and_log_evaluation_metrics(self.current_episode, None, self.env.trade_log, self.env.portfolio_value_history, self.env.datetime, tag='train')
            self._log_episode_results(total_reward, step_count, info)
            # 記錄其他需要監控的指標

            eval_metrics = self._handle_evaluation_and_model_save(self.current_episode)

            # 定期保存檢查點
            if self.hp.enable_checkpoint and (self.current_episode + 1) % self.hp.checkpoint_interval == 0:
                self._save_checkpoint(self.current_episode, eval_metrics)

            self.current_episode += 1
            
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
        執行評估循環。
        """
        if self.eval_env is None:
            raise ValueError("評估環境未初始化。")

        self.policy_value_network.eval() # 設置為評估模式
        
        if self.hp.mode == "evaluate":
            data_iterator = self._get_data_split(len(self.raw_stocks_data))
        else:
            data_iterator = range(1)
        
        for episode, data in enumerate(data_iterator):
            symbol = ''
            if self.hp.mode == "evaluate":
                symbol, choose_data = self.choose_evaluate_data(data)
                self.eval_env.set_data(choose_data)
                self.eval_env.broker_module.set_datetime_series(self.eval_env.datetime)
            done = False
            state = self.eval_env.reset()
            valid_actions = self.eval_env.get_valid_actions() # 獲取初始合法動作
            episode_rewards = []
            accumulated_expert_rewards = {}
            
            with torch.no_grad():
                step_count = 0
                while not done:
                    action, _, _ = self._select_action_and_value(state, valid_actions=valid_actions, is_eval=True)
                    if action.numel() == 0: # 如果沒有可用的股票狀態，_select_action_and_value 會返回空張量
                        break
                    action_item = action.item() # 獲取動作的數值

                    next_state, reward, done, info = self.eval_env.step(action_item)
                    valid_actions = info.get("valid_actions") # 獲取下一個狀態的合法動作
                    
                    if self.hp.log_expert_rewards:
                        current_expert_rewards = info.get("expert_rewards", {})
                        for key, val in current_expert_rewards.items():
                            if key not in accumulated_expert_rewards:
                                accumulated_expert_rewards[key] = []
                            accumulated_expert_rewards[key].append(val)

                    episode_rewards.append(reward)
                    state = next_state
                    step_count += 1

            if self.hp.log_expert_rewards:
                self._log_expert_rewards(accumulated_expert_rewards, training_episode, label='eval')

            # 在評估循環結束後，獲取所需的數據
            current_trade_log = self.eval_env.trade_log
            current_portfolio_history = self.eval_env.portfolio_value_history
            current_dates = self.eval_env.datetime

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
            
            
        # self.recorder.close()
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
