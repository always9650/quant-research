import torch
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
from modules.performance_metrics import PerformanceMetrics # 績效指標計算

class Evaluator:
    def __init__(self, hyperparameters: Hyperparameters):
        """
        初始化評估器。

        Args:
            hyperparameters (Hyperparameters): 超參數實例。
        """
        self.hp = hyperparameters
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 初始化各個模組
        self.data_loader = DataLoader()
        self.data_augmentation = DataAugmentation() # 可選，用於評估增生數據的泛化能力
        self.data_processor = DataProcessor(self.hp)
        self.account_manager = AccountManager(self.hp.initial_balance, self.hp.leverage)
        self.broker = Broker(self.hp)
        self.trading_rules = TradingRules(self.hp)
        self.expert_feedback = ExpertFeedback(self.hp) # 評估時也需要專家回饋來計算獎勵
        self.recorder = Recorder(self.hp.log_dir, self.hp.tensorboard_log_dir)
        self.performance_metrics = PerformanceMetrics()

        # 載入測試數據
        test_data = self.data_loader.load_stocks(
            symbol=self.hp.symbol,
            start_date=self.hp.test_start_date,
            end_date=self.hp.test_end_date,
            data_source=self.hp.data_source
        )
        # 這裡可以選擇是否對測試數據進行增生 (通常評估時不增生，除非是為了測試模型的魯棒性)
        # augmented_test_data = self.data_augmentation.augment_data(test_data) if self.hp.use_data_augmentation else test_data
        augmented_test_data = test_data # 評估時通常直接使用原始測試數據

        # 初始化交易環境
        self.env = TradingEnvironment(
            data=augmented_test_data,
            dataprocess_module=self.data_processor,
            account_module=self.account_manager,
            broker_module=self.broker,
            trading_rules_module=self.trading_rules,
            expert_feedback_module=self.expert_feedback,
            action_space=self.hp.action_space,
            observation_space=self.hp.observation_space,
            initial_balance=self.hp.initial_balance,
            look_back_window=self.hp.look_back_window,
            mode="evaluate"
        )

        # 初始化神經網路 (Policy-Value Network)
        self.policy_value_net = PolicyValueNetwork(
            input_dim=self.hp.observation_space['shape'][0],
            action_dim=self.hp.action_space['n'],
            hidden_dim=self.hp.transformer_hidden_dim,
            num_heads=self.hp.transformer_num_heads,
            num_layers=self.hp.transformer_num_layers
        ).to(self.device)

        # 載入預訓練好的模型權重
        if self.hp.model_path:
            self.policy_value_net.load_state_dict(torch.load(self.hp.model_path, map_location=self.device))
            self.policy_value_net.eval() # 設置為評估模式
            self.recorder.log(f"Model loaded from {self.hp.model_path}")
        else:
            raise ValueError("請在超參數中指定模型路徑 (model_path) 進行評估。")

    def evaluate(self):
        """
        執行評估循環 (回測)。
        """
        state = self.env.reset()
        done = False
        total_reward = 0
        step_count = 0
        
        # 儲存每個時間步的帳戶價值，用於績效計算
        portfolio_values = [self.account_manager.total_assets]
        trade_logs = []

        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            
            with torch.no_grad(): # 評估模式下不需要梯度計算
                action_probs, _ = self.policy_value_net(state_tensor)
                # 在評估模式下，通常選擇確定性動作 (機率最大的動作)
                action = torch.argmax(action_probs, dim=-1).item()

            next_state, reward, done, info = self.env.step(action)

            state = next_state
            total_reward += reward
            step_count += 1
            portfolio_values.append(self.account_manager.total_assets)
            trade_logs.append(info['trade_info']) # 記錄交易信息

            if done:
                break
        
        # 計算績效指標
        metrics = self.performance_metrics.calculate_metrics(
            portfolio_values=portfolio_values,
            trade_logs=trade_logs,
            initial_balance=self.hp.initial_balance,
            trading_period_days=(pd.to_datetime(self.hp.test_end_date) - pd.to_datetime(self.hp.test_start_date)).days
        )

        # 輸出評估結果
        self.recorder.log("\n--- Evaluation Results ---")
        self.recorder.log(f"Total Reward: {total_reward:.2f}")
        self.recorder.log(f"Total Steps: {step_count}")
        self.recorder.log(f"Final Balance: {self.account_manager.balance:.2f}")
        self.recorder.log(f"Final Total Assets: {self.account_manager.total_assets:.2f}")
        for metric_name, metric_value in metrics.items():
            self.recorder.log(f"{metric_name}: {metric_value:.4f}")
        
        # 將詳細交易日誌輸出到 CSV
        self.recorder.to_csv(
            data=pd.DataFrame(trade_logs),
            filename="evaluation_trade_log.csv",
            output_dir=self.hp.log_dir
        )
        self.recorder.log(f"Detailed trade log saved to {self.hp.log_dir}/evaluation_trade_log.csv")

        self.recorder.close()

if __name__ == "__main__":
    # 這裡可以創建一個 Hyperparameters 實例並啟動評估
    class MockHyperparameters:
        def __init__(self):
            self.initial_balance = 100000
            self.leverage = 1
            self.symbol = "AAPL"
            self.test_start_date = "2022-01-01"
            self.test_end_date = "2022-12-31"
            self.data_source = "csv" # 或 "postgresql"
            self.action_space = {'n': 3, 'actions': ['hold', 'buy', 'sell']} # 假設 0:hold, 1:buy, 2:sell
            self.observation_space = {'shape': (100,)} # 假設狀態向量長度為 100
            self.look_back_window = 30
            self.transformer_hidden_dim = 128
            self.transformer_num_heads = 4
            self.transformer_num_layers = 2
            self.model_path = "path/to/your/trained_model.pth" # 替換為實際的模型路徑
            self.log_dir = "logs/evaluate"
            self.tensorboard_log_dir = "runs/evaluate" # 評估時通常不需要 TensorBoard

    hp = MockHyperparameters()
    evaluator = Evaluator(hp)
    evaluator.evaluate()
