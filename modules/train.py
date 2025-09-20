import torch
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

# 假設這些模組已經存在或將被創建
from modules.params import Hyperparameters # 超參數管理
from modules.load_data import DataLoader # 數據載入
from modules.data_augmentation import DataAugmentation # 資料增生
from modules.dataprocess import DataProcessor # 特徵工程
from modules.account import AccountManager # 帳戶管理
from modules.broker import Broker # 經紀人
from modules.trading_rules import TradingRules # 交易規則
from modules.trading_environment import TradingEnvironment # 交易環境
from modules.network import PolicyValueNetwork # 神經網路 (PolicyValueNetwork)
from modules.performance_metrics import PerformanceMetrics # 績效指標
from modules.expert_feedback import ExpertFeedback # 專家回饋
from modules.recoder import Recoder # 記錄器

class Trainer:
    def __init__(self, hyperparameters: Hyperparameters):
        """
        初始化訓練器。

        Args:
            hyperparameters (Hyperparameters): 超參數實例。
        """
        self.hp = hyperparameters
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 初始化各個模組
        self.data_loader = DataLoader()
        self.data_augmentation = DataAugmentation()
        self.data_processor = DataProcessor(self.hp)
        self.account_manager = AccountManager(self.hp.initial_balance, self.hp.leverage)
        self.broker = Broker(self.hp)
        self.trading_rules = TradingRules(self.hp)
        self.expert_feedback = ExpertFeedback(self.hp)
        self.recorder = Recoder(self.hp.log_dir, self.hp.tensorboard_log_dir)
        self.performance_metrics = PerformanceMetrics()

        # 載入訓練數據
        train_data = self.data_loader.load_stocks(
            symbol=self.hp.symbol,
            start_date=self.hp.train_start_date,
            end_date=self.hp.train_end_date,
            data_source=self.hp.data_source
        )
        # 這裡可以選擇是否對訓練數據進行增生
        augmented_train_data = self.data_augmentation.augment_data(train_data) if self.hp.use_data_augmentation else train_data

        # 初始化訓練交易環境
        self.env = TradingEnvironment(
            data=augmented_train_data,
            dataprocess_module=self.data_processor,
            account_module=self.account_manager,
            broker_module=self.broker,
            trading_rules_module=self.trading_rules,
            expert_feedback_module=self.expert_feedback,
            action_space=self.hp.action_space,
            observation_space=self.hp.observation_space,
            initial_balance=self.hp.initial_balance,
            look_back_window=self.hp.look_back_window,
            mode="train"
        )

        # 載入評估數據
        eval_data = self.data_loader.load_stocks(
            symbol=self.hp.symbol,
            start_date=self.hp.test_start_date,
            end_date=self.hp.test_end_date,
            data_source=self.hp.data_source
        )
        # 初始化評估交易環境
        self.eval_env = TradingEnvironment(
            data=eval_data,
            dataprocess_module=self.data_processor,
            account_module=AccountManager(self.hp.initial_balance, self.hp.leverage), # 評估使用獨立的帳戶管理器
            broker_module=Broker(self.hp),
            trading_rules_module=TradingRules(self.hp),
            expert_feedback_module=ExpertFeedback(self.hp),
            action_space=self.hp.action_space,
            observation_space=self.hp.observation_space,
            initial_balance=self.hp.initial_balance,
            look_back_window=self.hp.look_back_window,
            mode="eval"
        )

        # 初始化神經網路 (Policy-Value Network)
        self.policy_value_network = PolicyValueNetwork(
            input_dim=self.hp.observation_space['shape'][0],
            action_dim=self.hp.action_space['n'],
            hidden_dim=self.hp.transformer_hidden_dim,
            num_heads=self.hp.transformer_num_heads,
            num_layers=self.hp.transformer_num_layers
        ).to(self.device)

        # 初始化優化器
        self.optimizer = optim.Adam(self.policy_value_network.parameters(), lr=self.hp.learning_rate)
        # 學習率排程器 (可選)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=self.hp.lr_decay_step, gamma=self.hp.lr_decay_gamma)

        # 最佳模型保存相關
        self.best_metric_value = -float('inf') # 用於追蹤最佳模型指標
        self.best_model_path = None
        self.current_episode = 0 # 用於檢查點和日誌記錄
        # 初始化神經網路 (Policy-Value Network)
        # 這裡的 self.transformer 應該改為 self.policy_value_network
        # 由於之前的替換，這裡需要手動修正
        # self.policy_value_network = PolicyValueNetwork(
        #     input_dim=self.hp.observation_space['shape'][0],
        #     action_dim=self.hp.action_space['n'],
        #     hidden_dim=self.hp.transformer_hidden_dim,
        #     num_heads=self.hp.transformer_num_heads,
        #     num_layers=self.hp.transformer_num_layers
        # ).to(self.device)

        # 初始化優化器
        self.optimizer = optim.Adam(self.transformer.parameters(), lr=self.hp.learning_rate)
        # 學習率排程器 (可選)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=self.hp.lr_decay_step, gamma=self.hp.lr_decay_gamma)

        # PPO 相關參數
        self.clip_epsilon = self.hp.ppo_clip_epsilon
        self.gamma = self.hp.ppo_gamma
        self.gae_lambda = self.hp.ppo_gae_lambda
        self.ppo_epochs = self.hp.ppo_epochs
        self.mini_batch_size = self.hp.ppo_mini_batch_size
        self.value_loss_coef = self.hp.ppo_value_loss_coef
        self.entropy_coef = self.hp.ppo_entropy_coef

        # 經驗回放緩衝區
        self.buffer = [] # 儲存 (state, action, reward, next_state, done, log_prob, value)

    def _evaluate_model(self, episode: int) -> Dict[str, float]:
        """
        評估當前模型在評估環境中的表現。

        Args:
            episode (int): 當前的訓練劇集數。

        Returns:
            Dict[str, float]: 包含評估指標的字典。
        """
        self.policy_value_network.eval() # 設置為評估模式
        
        state = self.eval_env.reset()
        done = False
        episode_rewards = []
        actions_taken = []
        
        with torch.no_grad():
            while not done:
                state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                action_probs, _ = self.policy_value_network(state_tensor)
                action = torch.argmax(action_probs, dim=-1).item() # 在評估時選擇確定性動作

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
        self.recorder.log(f"Episode {episode + 1} Evaluation: Total Assets = {metrics.get('total_assets', 0):.2f}, Sharpe Ratio = {metrics.get('sharpe_ratio', 0):.4f}, Profit Factor = {metrics.get('profit_factor', 0):.4f}")
        self.recorder.to_tensorboard(tag="eval/total_assets", value=metrics.get("total_assets", 0), step=episode)
        self.recorder.to_tensorboard(tag="eval/sharpe_ratio", value=metrics.get("sharpe_ratio", 0), step=episode)
        self.recorder.to_tensorboard(tag="eval/profit_factor", value=metrics.get("profit_factor", 0), step=episode)
        
        self.policy_value_network.train() # 恢復訓練模式
        return metrics

    def _compute_advantages(self, rewards: list, values: list, dones: list) -> torch.Tensor:
        """
        計算廣義優勢估計 (Generalized Advantage Estimation, GAE)。
        """
        advantages = []
        gae = 0
        for i in reversed(range(len(rewards))):
            delta = rewards[i] + self.gamma * values[i+1] * (1 - dones[i]) - values[i]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[i]) * gae
            advantages.insert(0, gae)
        return torch.tensor(advantages, dtype=torch.float32, device=self.device)

    def _save_checkpoint(self, episode: int, metrics: Dict[str, float]):
        """
        保存訓練檢查點。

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
            self.best_model_path = f"{self.hp.model_save_dir}/best_model_episode_{episode + 1}.pth"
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
        for episode in range(self.hp.num_episodes):
            self.current_episode = episode # 更新當前劇集數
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
                state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                action_probs, value = self.policy_value_network(state_tensor)
                
                dist = torch.distributions.Categorical(logits=action_probs)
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
                eval_metrics = self._evaluate_model(self.current_episode)
                self._save_best_model(self.current_episode, eval_metrics)

            # 定期保存檢查點
            if self.hp.enable_checkpoint and (self.current_episode + 1) % self.hp.checkpoint_interval == 0:
                self._save_checkpoint(self.current_episode, eval_metrics if 'eval_metrics' in locals() else {}) # 傳遞評估指標

        self.recorder.close()

if __name__ == "__main__":
    # 這裡可以創建一個 Hyperparameters 實例並啟動訓練
    # 為了簡化，這裡只是一個示例
    class MockHyperparameters:
        def __init__(self):
            self.initial_balance = 100000
            self.leverage = 1
            self.symbol = "AAPL"
            self.train_start_date = "2020-01-01"
            self.train_end_date = "2021-12-31"
            self.test_start_date = "2022-01-01" # 新增
            self.test_end_date = "2022-12-31" # 新增
            self.metric_for_best_model = "total_assets" # 新增
            self.eval_interval = 10 # 新增
            self.checkpoint_dir = "checkpoints" # 新增
            self.checkpoint_interval = 50 # 新增
            self.data_source = "csv" # 或 "postgresql"
            self.use_data_augmentation = False
            self.action_space = {'n': 3, 'actions': ['hold', 'buy', 'sell']} # 假設 0:hold, 1:buy, 2:sell
            self.observation_space = {'shape': (100,)} # 假設狀態向量長度為 100
            self.look_back_window = 30
            self.transformer_hidden_dim = 128
            self.transformer_num_heads = 4
            self.transformer_num_layers = 2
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
            self.rollout_length = 2048 # 每次 PPO 更新前收集的步數
            self.save_interval = 100 # 這個參數現在可能不再直接用於模型保存，而是由 _save_best_model 和 _save_checkpoint 管理
            self.log_dir = "logs/train"
            self.tensorboard_log_dir = "runs/train"
            self.max_grad_norm = 0.5
            self.enable_checkpoint = True # 新增
            self.model_save_dir = "models" # 新增，用於保存最佳模型

    hp = MockHyperparameters()
    trainer = Trainer(hp)
    trainer.train()
