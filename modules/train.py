import torch
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from datetime import time

# 假設這些模組已經存在或將被創建
from modules.params import Hyperparameters # 超參數管理
from modules.load_data import DataLoader # 數據載入
from modules.data_augmentation import DataAugmentation # 資料增生
from modules.dataprocess import DataProcessor # 特徵工程
from modules.account import AccountManager # 帳戶管理
from modules.broker import Broker # 經紀人
from modules.trading_rules import TradingRules # 交易規則
from modules.trading_environment import TradingEnvironment # 交易環境
from modules.network import Transformer # 神經網路 (Transformer)
from modules.performance_metrics import PerformanceMetrics # 績效指標
from modules.expert_feedback import ExpertFeedback # 專家回饋
from modules.recoder import Recoder # 記錄器
import random # 新增 random 模組

class Trainer:
    def __init__(self, hyperparameters: Hyperparameters):
        """
        初始化訓練器。

        Args:
            hyperparameters (Hyperparameters): 超參數實例。
        """
        self.hp = hyperparameters
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._initialize_core_modules()
        self._initialize_network_and_optimizer()
        self._initialize_ppo_parameters()
        self._initialize_tracking_variables()

        # 載入所有股票數據
        self._load_all_stock_data()

        # 根據模式初始化環境
        self.env: Optional[TradingEnvironment] = None
        self.eval_env: Optional[TradingEnvironment] = None

        if self.hp.mode == "train":
            self._create_environment(mode="train")
            self._create_environment(mode="eval") # 為訓練過程中的評估初始化評估環境
        elif self.hp.mode == "evaluate":
            self._create_environment(mode="eval")
            # 在評估模式下，載入模型
            if self.hp.model_path:
                self.policy_value_network.load_state_dict(torch.load(self.hp.model_path, map_location=self.device))
                self.recorder.log(f"已載入模型: {self.hp.model_path}")
            else:
                self.recorder.log("警告: 評估模式未提供模型路徑。")

    def _initialize_core_modules(self):
        """
        初始化核心模組，例如數據載入、數據處理、帳戶管理等。
        """
        self.data_loader = DataLoader()
        self.data_augmentation = DataAugmentation()
        self.data_processor = DataProcessor(self.hp)
        self.account_manager = AccountManager(self.hp.initial_balance, self.hp.leverage)
        self.broker = Broker(self.hp)

        settlement_times_obj = None
        if self.hp.settlement_times:
            settlement_times_obj = [time.fromisoformat(t) for t in self.hp.settlement_times]

        self.trading_rules = TradingRules(
            allow_day_trading=self.hp.allow_day_trading,
            allow_swing_trading=self.hp.allow_overnight_trading,
            manage_funding_rate=self.hp.allow_funding_rate,
            funding_rate_settlement_times=settlement_times_obj
        )
        self.expert_feedback = ExpertFeedback(self.hp)
        self.recorder = Recoder(self.hp.log_dir, self.hp.tensorboard_log_dir)
        self.performance_metrics = PerformanceMetrics()

    def _initialize_network_and_optimizer(self):
        """
        初始化神經網路和優化器。
        """
        self.policy_value_network = Transformer(
            n_step=self.hp.n_step,
            feature_dim=self.hp.feature_dim,
            num_actions=len(self.hp.action_space),
            num_encoder_layers=self.hp.transformer_num_layers,
            d_model=self.hp.transformer_hidden_dim,
            nhead=self.hp.transformer_num_heads,
            dim_feedforward=self.hp.transformer_dim_feedforward,
            dropout_rate=self.hp.transformer_dropout_rate
        ).to(self.device)

        self.optimizer = optim.Adam(self.policy_value_network.parameters(), lr=self.hp.learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=self.hp.lr_decay_step, gamma=self.hp.lr_decay_gamma)

    def _initialize_ppo_parameters(self):
        """
        初始化 PPO 相關參數。
        """
        self.clip_epsilon = self.hp.ppo_clip_epsilon
        self.gamma = self.hp.ppo_gamma
        self.gae_lambda = self.hp.ppo_gae_lambda
        self.ppo_epochs = self.hp.ppo_epochs
        self.mini_batch_size = self.hp.ppo_mini_batch_size
        self.value_loss_coef = self.hp.ppo_value_loss_coef
        self.entropy_coef = self.hp.ppo_entropy_coef

    def _initialize_tracking_variables(self):
        """
        初始化用於追蹤訓練進度和最佳模型的變數。
        """
        self.buffer = [] # 儲存 (state, action, reward, next_state, done, log_prob, value)
        self.best_metric_value = -float('inf')
        self.best_model_path = ""

    def _load_all_stock_data(self):
        """
        載入所有股票數據。
        """
        self.all_stocks_data = {}
        for df, symbol in self.data_loader.load_stocks(self.hp.symbols):
            self.all_stocks_data[symbol] = df
            if self.all_stocks_data[symbol].empty:
                self.recorder.log(f"警告: 股票 {symbol} 的數據為空。")
                del self.all_stocks_data[symbol]
        
        if not self.all_stocks_data:
            raise ValueError("沒有可用的股票數據進行訓練或評估。")

    def _create_environment(self, mode: str):
        """
        根據模式創建訓練或評估環境。
        數據將在訓練或評估循環中通過 set_data 方法設置。

        Args:
            mode (str): 環境模式 ("train" 或 "eval")。
        """
        if mode == "train":
            env_account_manager = self.account_manager
            env_broker = self.broker
            env_trading_rules = self.trading_rules
            env_expert_feedback = self.expert_feedback
            target_env = "env"
            start_date = self.hp.train_start_date
            end_date = self.hp.train_end_date
        elif mode == "eval":
            # 評估環境使用獨立的帳戶管理器、經紀人、交易規則和專家回饋
            env_account_manager = AccountManager(self.hp.initial_balance, self.hp.leverage)
            env_broker = Broker(self.hp)
            settlement_times_obj = None
            if self.hp.settlement_times:
                settlement_times_obj = [time.fromisoformat(t) for t in self.hp.settlement_times]
            env_trading_rules = TradingRules(
                allow_day_trading=self.hp.allow_day_trading,
                allow_swing_trading=self.hp.allow_overnight_trading,
                manage_funding_rate=self.hp.allow_funding_rate,
                funding_rate_settlement_times=settlement_times_obj
            )
            env_expert_feedback = ExpertFeedback(self.hp)
            target_env = "eval_env"
            start_date = self.hp.test_start_date
            end_date = self.hp.test_end_date
        else:
            raise ValueError(f"無效的環境模式: {mode}")

        # 創建 TradingEnvironment 實例，但不傳入 data
        # data 將在訓練或評估循環中動態設置
        environment = TradingEnvironment(
            data={}, # 初始為空字典，數據將通過 set_data 更新
            dataprocess_module=self.data_processor,
            account_module=env_account_manager,
            broker_module=env_broker,
            trading_rules_module=env_trading_rules,
            expert_feedback_module=env_expert_feedback,
            action_space=self.hp.action_space,
            n_step=self.hp.n_step,
            feature_dim=self.hp.feature_dim,
            initial_balance=self.hp.initial_balance,
            look_back_window=self.hp.look_back_window,
            mode=mode
        )

        if target_env == "env":
            self.env = environment
        else:
            self.eval_env = environment

    def _compute_advantages(self, rewards: list, values: list, dones: list) -> torch.Tensor:
        """
        計算廣義優勢估計 (Generalized Advantage Estimation, GAE)。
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

    def _save_best_model(self, episode: int, metrics: Dict[str, float]):
        """
        根據評估指標保存最佳模型。

        Args:
            episode (int): 當前的訓練劇集數。
            metrics (Dict[str, float]): 當前評估的績效指標。
        """
        current_metric_value = metrics.get(self.hp.metric_for_best_model)
        if current_metric_value is None:
            self.recorder.log(f"警告: 無法找到指標 '{self.hp.metric_for_best_model}'。不保存最佳模型。")
            return

        if current_metric_value > self.best_metric_value:
            self.best_metric_value = current_metric_value
            self.best_model_path = f"{self.hp.checkpoint_dir}/best_model_episode_{episode + 1}.pth" # 修改為 checkpoint_dir
            torch.save(self.policy_value_network.state_dict(), self.best_model_path)
            self.recorder.log(f"新的最佳模型已保存至 {self.best_model_path}，指標 '{self.hp.metric_for_best_model}' = {self.best_metric_value:.4f}")

    def _ppo_update(self):
        """
        執行 PPO 演算法更新。
        """
        states, actions, rewards, next_states, dones, old_log_probs, old_values = zip(*self.buffer)

        states = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.array(actions), dtype=torch.long, device=self.device)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32, device=self.device)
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

        self.buffer.clear() # 清空緩衝區

    def train(self):
        """
        執行訓練循環。
        """
        if self.hp.mode == "evaluate":
            self.evaluate()
            return

        for episode in range(self.hp.num_episodes):
            self.current_episode = episode # 更新當前劇集數
            
            train_data = None
            valid_data = None

            if self.hp.train_single_stock:
                # 單股票訓練模式，每個 episode 隨機選擇一個股票進行訓練
                selected_symbol = random.choice(list(self.all_stocks_data.keys()))
                current_stock_data = self.all_stocks_data[selected_symbol].loc[self.hp.train_start_date:self.hp.train_end_date]
                if current_stock_data.empty:
                    self.recorder.log(f"警告: 股票 {selected_symbol} 在訓練日期範圍內沒有數據，跳過此劇集。")
                    continue
                
                # 資料增生
                augmented_data = self.data_augmentation.augment_data(current_stock_data) if self.hp.use_data_augmentation else current_stock_data
                
                # 資料分割
                train_size = int(len(augmented_data) * self.hp.train_valid_split_rate)
                train_data = augmented_data.iloc[:train_size]
                valid_data = augmented_data.iloc[train_size:]
            else:
                # 多股票訓練模式，將所有股票數據合併
                combined_train_data = {}
                for symbol, data in self.all_stocks_data.items():
                    stock_data = data.loc[self.hp.train_start_date:self.hp.train_end_date]
                    if stock_data.empty:
                        self.recorder.log(f"警告: 股票 {symbol} 在訓練日期範圍內沒有數據，將跳過。")
                        continue
                    combined_train_data[symbol] = stock_data
                
                if not combined_train_data:
                    raise ValueError("在訓練日期範圍內沒有可用的多股票數據。")

                # 在多股票模式下，資料增生和分割邏輯將在 train 方法中處理
                # 這裡簡化處理，假設所有股票數據都用於訓練，不進行增生和分割
                # 如果需要，可以在這裡實現更複雜的邏輯
                train_data = combined_train_data
                
                # 為多股票評估環境準備數據
                combined_eval_data = {}
                for symbol, data in self.all_stocks_data.items():
                    stock_data = data.loc[self.hp.test_start_date:self.hp.test_end_date]
                    if stock_data.empty:
                        self.recorder.log(f"警告: 股票 {symbol} 在評估日期範圍內沒有數據，將跳過。")
                        continue
                    combined_eval_data[symbol] = stock_data
                valid_data = combined_eval_data

            # 更新環境數據
            if train_data is not None:
                self.env.set_data(train_data)
            if valid_data is not None:
                self.eval_env.set_data(valid_data)
            
            state = self.env.reset()
            episode_rewards = []
            episode_log_probs = []
            episode_values = []
            episode_dones = []
            episode_states = []
            episode_actions = []
            
            done = False
            total_reward = 0
            step_count = 0

            while not done:
                # 將狀態重塑為 (1, n_step, feature_dim)
                # 如果是多股票模式，state 可能是字典，需要處理
                if isinstance(state, dict):
                    # 將字典中的每個股票狀態堆疊起來，增加一個維度表示股票數量
                    state_tensors = []
                    for symbol in state.keys(): # 遍歷當前環境中的股票
                        state_tensors.append(torch.tensor(state[symbol], dtype=torch.float32, device=self.device))
                    if not state_tensors:
                        # 如果沒有可用的股票狀態，則跳過此步驟
                        self.recorder.log("警告: 沒有可用的股票狀態，跳過此步驟。")
                        break
                    state_tensor = torch.stack(state_tensors).reshape(len(state_tensors), self.hp.n_step, self.hp.feature_dim)
                else:
                    state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).reshape(1, self.hp.n_step, self.hp.feature_dim)
                
                action_logits, value = self.policy_value_network(state_tensor)
                
                # 如果是多股票模式，action_logits 和 value 可能有多個輸出，需要聚合
                if isinstance(state, dict) and len(state_tensors) > 1:
                    # 這裡可以選擇不同的聚合策略，例如平均、加權平均等
                    # 為了簡化，這裡假設我們取所有股票的 action_logits 的平均值來決定最終動作
                    action_logits = torch.mean(action_logits, dim=0, keepdim=True)
                    value = torch.mean(value, dim=0, keepdim=True)

                dist = torch.distributions.Categorical(logits=action_logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)

                next_state, reward, done, info = self.env.step(action.item())

                self.buffer.append((state, action.item(), reward, next_state, done, log_prob.item(), value.item()))

                episode_rewards.append(reward)
                episode_log_probs.append(log_prob.item())
                episode_values.append(value.item())
                episode_dones.append(done)
                episode_states.append(state)
                episode_actions.append(action.item())

                state = next_state
                total_reward += reward
                step_count += 1

                if len(self.buffer) >= self.hp.rollout_length:
                    self._ppo_update()
                    # 更新學習率
                    if self.scheduler:
                        self.scheduler.step()

                if done:
                    # 如果劇集結束，但緩衝區還有數據，則進行最後一次更新
                    if len(self.buffer) > 0:
                        self._ppo_update()
                        if self.scheduler:
                            self.scheduler.step()
                    break
            
            # 記錄每個劇集的結果
            self.recorder.log(f"Episode {self.current_episode + 1}: Total Reward = {total_reward:.2f}, Steps = {step_count}, Final Balance = {self.account_manager.balance:.2f}, Total Assets = {self.account_manager.total_assets:.2f}")
            self.recorder.to_tensorboard(
                tag="train/total_reward", value=total_reward, step=self.current_episode
            )
            self.recorder.to_tensorboard(
                tag="train/final_balance", value=self.account_manager.balance, step=self.current_episode
            )
            self.recorder.to_tensorboard(
                tag="train/total_assets", value=self.account_manager.total_assets, step=self.current_episode
            )
            # 記錄其他需要監控的指標

            # 定期評估模型
            if (self.current_episode + 1) % self.hp.eval_interval == 0:
                eval_metrics = self.evaluate(self.current_episode) # 呼叫新的 evaluate 方法
                self._save_best_model(self.current_episode, eval_metrics)

            # 定期保存檢查點
            if self.hp.enable_checkpoint and (self.current_episode + 1) % self.hp.checkpoint_interval == 0:
                self._save_checkpoint(self.current_episode, eval_metrics if 'eval_metrics' in locals() else {}) # 傳遞評估指標

        self.recorder.close()

    def evaluate(self):
        """
        執行評估循環。
        """
        if self.eval_env is None:
            raise ValueError("評估環境未初始化。")

        self.policy_value_network.eval() # 設置為評估模式
        
        for episode in range(self.hp.eval_num_episodes): # 使用 eval_num_episodes
            state = self.eval_env.reset()
            done = False
            episode_rewards = []
            actions_taken = []
            
            with torch.no_grad():
                while not done:
                    # 將狀態重塑為 (1, n_step, feature_dim)
                    if isinstance(state, dict):
                        state_tensors = []
                        for symbol in self.hp.symbols:
                            if symbol in state:
                                state_tensors.append(torch.tensor(state[symbol], dtype=torch.float32, device=self.device))
                        if not state_tensors:
                            self.recorder.log("警告: 沒有可用的股票狀態，跳過此步驟。")
                            break
                        state_tensor = torch.stack(state_tensors).reshape(len(state_tensors), self.hp.n_step, self.hp.feature_dim)
                    else:
                        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).reshape(1, self.hp.n_step, self.hp.feature_dim)
                    
                    action_logits, _ = self.policy_value_network(state_tensor)
                    
                    if isinstance(state, dict) and len(state_tensors) > 1:
                        action_logits = torch.mean(action_logits, dim=0, keepdim=True)

                    action = torch.argmax(action_logits, dim=-1).item() # 在評估時選擇確定性動作

                    next_state, reward, done, info = self.eval_env.step(action)
                    
                    episode_rewards.append(reward)
                    actions_taken.append(action)
                    state = next_state

            # 計算績效指標
            metrics = self.performance_metrics.calculate_metrics(
                self.eval_env.account_module.history,
                self.eval_env.data.index[-len(self.eval_env.account_module.history):] # 確保日期對齊
            )
            
            # 記錄評估結果
            self.recorder.log(f"Evaluation Episode {episode + 1}: Total Assets = {metrics.get('total_assets', 0):.2f}, Sharpe Ratio = {metrics.get('sharpe_ratio', 0):.4f}, Profit Factor = {metrics.get('profit_factor', 0):.4f}")
            self.recorder.to_tensorboard(tag=f"final_eval/total_assets_episode_{episode+1}", value=metrics.get("total_assets", 0), step=episode)
            self.recorder.to_tensorboard(tag=f"final_eval/sharpe_ratio_episode_{episode+1}", value=metrics.get("sharpe_ratio", 0), step=episode)
            self.recorder.to_tensorboard(tag=f"final_eval/profit_factor_episode_{episode+1}", value=metrics.get("profit_factor", 0), step=episode)
            
        self.recorder.close()


if __name__ == "__main__":
    # 這裡可以創建一個 Hyperparameters 實例並啟動訓練
    # 為了簡化，這裡只是一個示例
    class MockHyperparameters:
        def __init__(self):
            self.initial_balance = 100000
            self.leverage = 1
            self.symbols = ["AAPL"] # 修改為 symbols 列表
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
            self.action_space = ['hold', 'buy', 'sell'] # 動作空間列表
            self.n_step = 7 # Transformer 輸入的時間步長
            self.feature_dim = 66 # Transformer 輸入的每個時間步的特徵維度
            self.look_back_window = 30
            self.transformer_hidden_dim = 128
            self.transformer_num_heads = 4
            self.transformer_num_layers = 2
            self.transformer_dim_feedforward = 512 # 新增 Transformer 前饋網路維度
            self.transformer_dropout_rate = 0.1 # 新增 Transformer Dropout 率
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
            self.model_save_dir = "models" # 這個參數在 _save_best_model 中被替換為 checkpoint_dir
            self.mode = "train" # 新增 mode
            self.train_single_stock = True # 新增 train_single_stock
            self.train_valid_split_rate = 0.7 # 新增 train_valid_split_rate
            self.eval_num_episodes = 1 # 新增 eval_num_episodes

    hp = MockHyperparameters()
    trainer = Trainer(hp)
    trainer.train()
