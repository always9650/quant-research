import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
from modules.account import AccountManager
from modules.broker import Broker
from modules.trading_rules import TradingRules
from modules.expert_feedback import ExpertFeedback
from modules.params import Hyperparameters
from modules.dataprocess import DataProcessor # 導入 DataProcessor

class TradingEnvironment:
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

    def __init__(self,
                 hyperparameters: Hyperparameters,
                 processed_data: pd.DataFrame): # 接收 hyperparameters 和 processed_data
        """
        初始化交易環境。

        Args:
            hyperparameters (Hyperparameters): 超參數實例。
            processed_data (pd.DataFrame): 已經過預處理的市場數據，包含特徵。
        """
        self.hyperparameters = hyperparameters
        self.processed_data = processed_data
        self.action_space_size = len(self.hyperparameters.action_space)
        
        # 確保 processed_data 包含 'Date' 列
        if 'Date' not in self.processed_data.columns:
            raise ValueError("processed_data 必須包含 'Date' 列。")
        
        # 初始化模組
        self.account_module = AccountManager(
            initial_cash=self.hyperparameters.initial_balance,
            leverage=self.hyperparameters.leverage,
            verbose=self.hyperparameters.verbose
        )
        
        # current_step_ref 用於在 Broker 中訪問環境的 current_step
        self.current_step_ref = [0] 
        self.broker_module = Broker(
            account=self.account_module,
            trading_rules=TradingRules(self.hyperparameters), # TradingRules 也需要 hyperparameters
            hyperparameters=self.hyperparameters,
            datetime_series=self.processed_data['Date'],
            current_step_ref=self.current_step_ref,
            Sell=self.Sell, Buy=self.Buy, Hold=self.Hold, Fail=self.Fail, Success=self.Success,
            ShortPosition=self.ShortPosition, NoPosition=self.NoPosition, BuyPosition=self.BuyPosition
        )
        self.trading_rules_module = TradingRules(self.hyperparameters)
        self.expert_feedback_module = ExpertFeedback(self.hyperparameters)

        self.current_step = 0
        self.state: Optional[np.ndarray] = None
        self.done = False
        self.portfolio_value_history: List[float] = []
        self.trade_log: List[Dict[str, Any]] = []
        self.previous_state: Optional[pd.Series] = None
        self.previous_previous_state: Optional[pd.Series] = None

        # 計算 observation_space 的形狀
        # 假設 processed_data 的特徵維度 + 帳戶特徵維度
        # 帳戶特徵包括: cash, position, portfolio_value, realized_pnl, unrealized_pnl, leverage, margin_ratio, required_margin, is_bankrupt
        # 總共 9 個帳戶特徵
        num_account_features = 9 
        self.feature_columns = [col for col in self.processed_data.columns if col not in ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']] # 排除原始 OHLCV 和 Date
        self.observation_space_shape = (len(self.feature_columns) + num_account_features,)
        
        self.reset()

    def reset(self) -> np.ndarray:
        """
        重置交易環境到初始狀態。
        """
        self.current_step = self.hyperparameters.look_back_window # 從 look_back_window 開始
        self.current_step_ref[0] = self.current_step # 更新 broker 的引用
        self.account_module.reset() # AccountManager 的 reset 不再需要 initial_balance
        self.done = False
        self.portfolio_value_history = [self.account_module.initial_cash]
        self.trade_log = []
        self.previous_state = None
        self.previous_previous_state = None
        self.state = self._get_observation()
        return self.state

    def _get_observation(self) -> np.ndarray:
        """
        根據當前時間步生成環境狀態。
        """
        if self.processed_data is None or self.processed_data.empty:
            raise ValueError("processed_data 為空，請先調用 set_data() 方法設置數據並進行預處理。")

        if self.current_step >= len(self.processed_data):
            return np.zeros(self.observation_space_shape)

        # 獲取當前市場數據 (特徵)
        current_market_data = self.processed_data.iloc[self.current_step]
        
        # 獲取當前價格 (用於計算帳戶狀態)
        current_price = current_market_data['Close'] # 假設 'Close' 是當前價格

        # 獲取帳戶信息
        account_info = self.account_module.get_current_account_state(current_price)

        # 提取市場特徵 (不包含 OHLCV 和 Date)
        market_features = current_market_data[self.feature_columns].values
        
        # 提取帳戶特徵
        account_features = np.array([
            account_info['cash'],
            account_info['position'],
            account_info['portfolio_value'],
            account_info['realized_pnl'],
            account_info['unrealized_pnl'],
            account_info['leverage'],
            account_info['margin_ratio'],
            account_info['required_margin'],
            1.0 if account_info['is_bankrupt'] else 0.0 # 將布林值轉換為浮點數
        ])

        state_vector = np.concatenate([market_features, account_features])

        if state_vector.shape[0] != self.observation_space_shape[0]:
            raise ValueError(f"狀態向量維度不匹配。預期: {self.observation_space_shape[0]}，實際: {state_vector.shape[0]}")

        return state_vector

    def step(self, action: int) -> tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        執行一個時間步的交易動作。
        """
        if self.done:
            raise RuntimeError("環境已結束，請調用 reset() 重置。")

        if self.processed_data is None or self.processed_data.empty:
            raise ValueError("數據為空，請先調用 set_data() 方法設置數據並進行預處理。")

        # 獲取當前市場數據和價格
        current_market_data = self.processed_data.iloc[self.current_step]
        current_price = current_market_data['Close']

        # 執行交易
        trade_success, trade_amount, action_type = self.broker_module.execute_trade(
            action_idx=action,
            current_price=current_price
        )

        # 獲取更新後的帳戶信息
        account_info_after_trade = self.account_module.get_current_account_state(current_price)
        
        # 計算獎勵
        reward = self.expert_feedback_module.calculate_reward(
            current_state=current_market_data,
            action=action,
            account_info=account_info_after_trade,
            previous_state=self.previous_state,
            previous_previous_state=self.previous_previous_state
        )

        # 推進時間步
        self.current_step += 1
        self.current_step_ref[0] = self.current_step # 更新 broker 的引用

        # 更新歷史狀態
        self.previous_previous_state = self.previous_state
        self.previous_state = current_market_data

        # 判斷是否結束
        self.done = (self.current_step >= len(self.processed_data)) or \
                    self.account_module.is_bankrupt(current_price) or \
                    self.trading_rules_module.should_terminate_episode(self.account_module, current_price)

        # 生成新的狀態
        new_state = self._get_observation()
        
        # 更新投資組合價值歷史
        self.portfolio_value_history.append(account_info_after_trade['portfolio_value'])

        # 記錄交易日誌
        self.trade_log.append({
            "step": self.current_step - 1, # 記錄發生交易的步數
            "datetime": current_market_data['Date'],
            "action_type": action_type,
            "trade_success": trade_success,
            "trade_amount": trade_amount,
            "current_cash": account_info_after_trade['cash'],
            "current_position": account_info_after_trade['position'],
            "current_price": current_price,
            "portfolio_value": account_info_after_trade['portfolio_value'],
            "reward": reward
        })

        info = {
            "current_step": self.current_step,
            "date": current_market_data['Date'],
            "cash": account_info_after_trade['cash'],
            "position": account_info_after_trade['position'],
            "portfolio_value": account_info_after_trade['portfolio_value'],
            "total_pnl": account_info_after_trade['total_pnl'],
            "trade_success": trade_success,
            "trade_amount": trade_amount,
            "action_type": action_type,
            "is_bankrupt": account_info_after_trade['is_bankrupt']
        }

        return new_state, reward, self.done, info

    def render(self, mode: str = 'human'):
        pass

    def close(self):
        pass
