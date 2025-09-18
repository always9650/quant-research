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
from modules.network import PolicyValueNetwork # 神經網路 (Transformer)
from modules.expert_feedback import ExpertFeedback # 專家回饋
from modules.recoder import Recorder # 記錄器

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
        self.recorder = Recorder(self.hp.log_dir, self.hp.tensorboard_log_dir)

        # 載入數據
        train_data = self.data_loader.load_stocks(
            symbol=self.hp.symbol,
            start_date=self.hp.train_start_date,
            end_date=self.hp.train_end_date,
            data_source=self.hp.data_source
        )
        # 這裡可以選擇是否對訓練數據進行增生
        augmented_train_data = self.data_augmentation.augment_data(train_data) if self.hp.use_data_augmentation else train_data

        # 初始化交易環境
        # 假設 action_space 和 observation_space 在 Hyperparameters 中定義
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

        # 初始化神經網路 (Policy-Value Network)
        self.policy_value_net = PolicyValueNetwork(
            input_dim=self.hp.observation_space['shape'][0],
            action_dim=self.hp.action_space['n'],
            hidden_dim=self.hp.transformer_hidden_dim,
            num_heads=self.hp.transformer_num_heads,
            num_layers=self.hp.transformer_num_layers
        ).to(self.device)

        # 初始化優化器
        self.optimizer = optim.Adam(self.policy_value_net.parameters(), lr=self.hp.learning_rate)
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
            _, next_values = self.policy_value_net(torch.tensor(np.array(next_states[-1]), dtype=torch.float32, device=self.device).unsqueeze(0))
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
                action_probs, values = self.policy_value_net(batch_states)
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
                torch.nn.utils.clip_grad_norm_(self.policy_value_net.parameters(), self.hp.max_grad_norm)
                self.optimizer.step()

        self.buffer.clear() # 清空緩衝區

    def train(self):
        """
        執行訓練循環。
        """
        for episode in range(self.hp.num_episodes):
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
                action_probs, value = self.policy_value_net(state_tensor)
                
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
            self.recorder.log(f"Episode {episode + 1}: Total Reward = {total_reward:.2f}, Steps = {step_count}, Final Balance = {self.account_manager.balance:.2f}, Total Assets = {self.account_manager.total_assets:.2f}")
            self.recorder.to_tensorboard(
                tag="train/total_reward", value=total_reward, step=episode
            )
            self.recorder.to_tensorboard(
                tag="train/final_balance", value=self.account_manager.balance, step=episode
            )
            self.recorder.to_tensorboard(
                tag="train/total_assets", value=self.account_manager.total_assets, step=episode
            )
            # 記錄其他需要監控的指標

            # 定期保存模型
            if (episode + 1) % self.hp.save_interval == 0:
                model_path = f"{self.hp.model_save_dir}/policy_value_net_episode_{episode + 1}.pth"
                torch.save(self.policy_value_net.state_dict(), model_path)
                self.recorder.log(f"Model saved to {model_path}")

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
            self.save_interval = 100
            self.log_dir = "logs/train"
            self.tensorboard_log_dir = "runs/train"
            self.max_grad_norm = 0.5

    hp = MockHyperparameters()
    trainer = Trainer(hp)
    trainer.train()
