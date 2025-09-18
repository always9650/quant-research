import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

class TradingEnvironment:
    def __init__(self,
                 data: pd.DataFrame,
                 dataprocess_module: Any, # Placeholder for dataprocess.py instance
                 account_module: Any,     # Placeholder for account.py instance
                 broker_module: Any,      # Placeholder for broker.py instance
                 trading_rules_module: Any, # Placeholder for trading_rules.py instance
                 expert_feedback_module: Any, # Placeholder for expert_feedback.py instance
                 action_space: Dict[str, Any],
                 observation_space: Dict[str, Any],
                 initial_balance: float = 100000,
                 look_back_window: int = 30,
                 mode: str = "train"):
        """
        初始化交易環境。

        Args:
            data (pd.DataFrame): 原始市場數據，包含 OHLCV 和其他原始特徵。
            dataprocess_module (Any): dataprocess.py 模組的實例，用於特徵提取。
            account_module (Any): account.py 模組的實例，用於帳戶管理。
            broker_module (Any): broker.py 模組的實例，用於交易執行。
            trading_rules_module (Any): trading_rules.py 模組的實例，用於交易規則檢查。
            expert_feedback_module (Any): expert_feedback.py 模組的實例，用於計算專家獎勵。
            action_space (Dict[str, Any]): 定義動作空間的字典。
            observation_space (Dict[str, Any]): 定義狀態空間的字典。
            initial_balance (float): 初始帳戶餘額。
            look_back_window (int): 觀察窗口大小，用於特徵計算。
            mode (str): 環境模式 ("train" 或 "evaluate")。
        """
        self.data = data.copy()
        self.dataprocess_module = dataprocess_module
        self.account_module = account_module
        self.broker_module = broker_module
        self.trading_rules_module = trading_rules_module
        self.expert_feedback_module = expert_feedback_module
        self.action_space = action_space
        self.observation_space = observation_space
        self.initial_balance = initial_balance
        self.look_back_window = look_back_window
        self.mode = mode

        self.current_step = 0
        self.processed_data = None
        self.state = None
        self.done = False

        self._prepare_data()
        self.reset()

    def _prepare_data(self):
        """
        準備數據，包括特徵工程。
        """
        # 確保數據按日期排序
        if 'date' in self.data.columns:
            self.data = self.data.sort_values(by='date').reset_index(drop=True)
        else:
            raise ValueError("數據中必須包含 'date' 列。")

        # 執行特徵工程
        self.processed_data = self.dataprocess_module.process_data(self.data)

        # 移除因 look_back_window 產生的 NaN 行
        self.processed_data = self.processed_data.iloc[self.look_back_window - 1:].reset_index(drop=True)
        self.data = self.data.iloc[self.look_back_window - 1:].reset_index(drop=True)

        if self.processed_data.empty:
            raise ValueError("經過特徵工程後數據為空，請檢查數據和 look_back_window 設置。")

    def reset(self) -> np.ndarray:
        """
        重置交易環境到初始狀態。

        Returns:
            np.ndarray: 初始環境狀態。
        """
        self.current_step = 0
        self.account_module.reset(self.initial_balance)
        self.done = False
        self.state = self._get_observation()
        return self.state

    def _get_observation(self) -> np.ndarray:
        """
        根據當前時間步生成環境狀態。

        Returns:
            np.ndarray: 當前環境狀態。
        """
        if self.current_step >= len(self.processed_data):
            # 如果數據已經用完，返回一個表示結束的狀態
            return np.zeros(self.observation_space['shape'])

        current_market_data = self.processed_data.iloc[self.current_step]
        account_info = self.account_module.get_account_info()

        # 將市場數據和帳戶信息結合為狀態
        # 這裡需要根據實際的 observation_space 定義來組合特徵
        # 假設 observation_space['shape'] 是一個扁平化的向量
        # 這裡需要將 current_market_data (Series) 和 account_info (Dict) 轉換為 numpy 數組並拼接
        market_features = current_market_data.values # 假設 processed_data 已經是數值特徵
        
        # 提取 account_info 中需要作為狀態的數值
        # 這裡需要根據 account_module.get_account_info() 的實際返回內容來調整
        # 假設 account_info 包含 'balance', 'total_assets', 'current_position' 等
        account_features = np.array([
            account_info['balance'],
            account_info['total_assets'],
            account_info['current_position'],
            account_info['unrealized_pnl'],
            account_info['realized_pnl']
            # ... 其他帳戶相關特徵
        ])

        # 確保拼接後的狀態符合 observation_space['shape']
        # 這裡需要根據實際的特徵數量和 observation_space['shape'] 進行調整
        # 簡單示例：直接拼接
        state_vector = np.concatenate([market_features, account_features])

        # 如果狀態維度不匹配，可能需要進行填充或截斷
        if state_vector.shape[0] != self.observation_space['shape'][0]:
            # 這裡可以根據實際情況處理維度不匹配
            # 例如，如果 state_vector 太短，可以填充 0
            # 如果 state_vector 太長，可以截斷
            # 為了簡化，這裡先假設維度匹配
            pass

        return state_vector

    def step(self, action: int) -> tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        執行一個時間步的交易動作。

        Args:
            action (int): 代理 (Agent) 選擇的動作。

        Returns:
            tuple[np.ndarray, float, bool, Dict[str, Any]]:
                - np.ndarray: 新的環境狀態。
                - float: 獎勵。
                - bool: 是否結束。
                - Dict[str, Any]: 額外信息。
        """
        if self.done:
            raise RuntimeError("環境已結束，請調用 reset() 重置。")

        current_price_data = self.data.iloc[self.current_step]
        
        # 執行交易
        trade_info = self.broker_module.execute_trade(
            action=action,
            current_price_data=current_price_data,
            account=self.account_module,
            trading_rules=self.trading_rules_module
        )

        # 更新帳戶狀態
        self.account_module.update_account(trade_info)

        # 計算獎勵
        reward = self.expert_feedback_module.calculate_reward(
            current_price_data=current_price_data,
            account=self.account_module,
            trade_info=trade_info
        )

        # 推進時間步
        self.current_step += 1

        # 判斷是否結束
        self.done = (self.current_step >= len(self.processed_data)) or \
                    self.account_module.is_bankrupt() or \
                    self.trading_rules_module.should_terminate_episode(self.account_module) # 根據交易規則判斷是否結束

        # 生成新的狀態
        new_state = self._get_observation()

        info = {
            "current_step": self.current_step,
            "date": current_price_data['date'] if 'date' in current_price_data else None,
            "balance": self.account_module.balance,
            "total_assets": self.account_module.total_assets,
            "current_position": self.account_module.current_position,
            "trade_info": trade_info
        }

        return new_state, reward, self.done, info

    def render(self, mode: str = 'human'):
        """
        渲染環境狀態 (可選)。
        """
        # 這裡可以實現視覺化邏輯，例如繪製淨值曲線、交易點位等
        pass

    def close(self):
        """
        關閉環境 (如果需要釋放資源)。
        """
        pass
