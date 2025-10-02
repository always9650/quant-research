import numpy as np
import pandas as pd
import collections
from typing import Dict, Any, Optional

class TradingEnvironment:
    Date, Open, Higt, Low, Close, other = range(6)
    def __init__(self,
                 account_module: Any,     # Placeholder for account.py instance
                 broker_module: Any,      # Placeholder for broker.py instance
                 trading_rules_module: Any, # Placeholder for trading_rules.py instance
                 expert_feedback_module: Any, # Placeholder for expert_feedback.py instance
                 action_space: Dict[str, Any],
                 num_feature: int = 66,
                 initial_balance: float = 100000,
                 look_back_window: int = 30,
                 slide_window: int = 1, # 新增 slide_window 參數
                 mode: str = "train",
                 data: Optional[pd.DataFrame] = None): # 將 data 設為可選參數
        """
        初始化交易環境。

        Args:
            account_module (Any): account.py 模組的實例，用於帳戶管理。
            broker_module (Any): broker.py 模組的實例，用於交易執行。
            trading_rules_module (Any): trading_rules.py 模組的實例，用於交易規則檢查。
            expert_feedback_module (Any): expert_feedback.py 模組的實例，用於計算專家獎勵。
            action_space (Dict[str, Any]): 定義動作空間的字典。
            observation_space (Dict[str, Any]): 定義狀態空間的字典。
            initial_balance (float): 初始帳戶餘額。
            look_back_window (int): 觀察窗口大小，用於特徵計算。
            slide_window (int): 滑動窗口大小，用於歷史觀察。
            mode (str): 環境模式 ("train" 或 "evaluate")。
            data (Optional[pd.DataFrame]): 原始市場數據，包含 OHLCV 和其他原始特徵。
        """
        self.account_module = account_module
        self.broker_module = broker_module
        self.trading_rules_module = trading_rules_module
        self.expert_feedback_module = expert_feedback_module
        self.action_space = action_space
        self._num_market_features = num_feature
        self.observation_space = {'shape': (self.slide_window, self._num_market_features)}
        self.initial_balance = initial_balance
        self.look_back_window = look_back_window
        self.slide_window = slide_window # 初始化 slide_window
        self.mode = mode

        self.data: Optional[pd.DataFrame] = None 

        self.current_step = 0
        self.state = None
        self.done = False
        self._account_state_cache: collections.deque = collections.deque(maxlen=self.slide_window) # 儲存 n_step 狀態的緩存

        if data is not None:
            self.set_data(data)

    def set_data(self, data: pd.DataFrame):
        """
        設置環境的數據

        Args:
            data (pd.DataFrame): 原始市場數據。
        """
        self.data = data.copy()
        self.reset()

    def _initialize_state_cache(self):
        """
        初始化 _account_state_cache，用全零的觀測向量填充。
        """
        # 清空現有的緩存
        self._account_state_cache.clear()
        # 填充 slide_window 個全零的觀測向量
        dummy_observation = np.zeros(self._num_market_features)
        for _ in range(self.slide_window):
            self._account_state_cache.append(dummy_observation)

    def reset(self) -> np.ndarray:
        """
        重置交易環境到初始狀態。

        Returns:
            np.ndarray: 初始環境狀態。
        """
        self.current_step = 0
        self.account_module.reset(self.initial_balance)
        self.done = False
        self._initialize_state_cache() # 初始化滑動窗口緩存
        self.state = self._get_observation()
        return self.state

    def _get_observation(self) -> np.ndarray:
        """
        根據當前時間步生成環境狀態。

        Returns:
            np.ndarray: 當前環境狀態。
        """
        if self.data is None or self.data.empty:
            raise ValueError("processed_data 為空，請先調用 set_data() 方法設置數據並進行預處理。")

        if self.current_step >= len(self.data):
            # 如果數據已經用完，返回一個表示結束的狀態
            return np.zeros(self.observation_space['shape'])

        current_market_data = self.data.iloc[self.current_step]

        # 觀測只包含市場數據
        market_features = current_market_data.values[:self._num_market_features] # 確保只取市場特徵的數量
        
        current_step_observation = market_features

        # 將當前觀測添加到滑動窗口緩存中
        self._account_state_cache.append(current_step_observation)

        # 返回滑動窗口中的所有觀測，形成 (slide_window, num_features) 的形狀
        return np.array(list(self._account_state_cache))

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

        if self.data is None or self.data.empty:
            raise ValueError("數據為空，請先調用 set_data() 方法設置數據並進行預處理。")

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
        self.done = (self.current_step >= len(self.data)) or \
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
