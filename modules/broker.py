import numpy as np
import pandas as pd 
from datetime import datetime
from typing import Dict, Any, Tuple, List, Literal, Optional, Union

from modules.account import Account
from modules.trading_rules import TradingRules
from modules.params import Hyperparameters

class Broker:
    """
    負責執行交易邏輯的代理人。
    包含開倉、平倉、處理買賣動作等。
    """
    # Constants from TradingEnvironment, passed during initialization
    Sell: int
    Buy: int
    Hold: int
    Fail: int
    Success: int
    ShortPosition: int
    NoPosiotion: int
    BuyPosition: int

    def __init__(self,
                 account: Account,
                 trading_rules: TradingRules,
                 hyperparameters: Hyperparameters,
                 datetime_series: pd.Series, # Pass the datetime series
                 current_step_ref: List[int], # A mutable reference to current_step
                 Sell: int, Buy: int, Hold: int, Fail: int, Success: int,
                 ShortPosition: int, NoPosition: int, BuyPosition: int): # 更正 NoPosiotion 為 NoPosition
        """
        初始化 Broker。

        Args:
            account (Account): 帳戶實例。
            trading_rules (TradingRules): 交易規則實例。
            hyperparameters (Hyperparameters): 超參數實例。
            datetime_series (pd.Series): 包含所有時間步的 datetime 物件序列。
            current_step_ref (List[int]): 對 TradingEnvironment.current_step 的可變引用。
            Sell (int): Sell action constant.
            Buy (int): Buy action constant.
            Hold (int): Hold action constant.
            Fail (int): Trade Fail constant.
            Success (int): Trade Success constant.
            ShortPosition (int): Short position constant.
            NoPosition (int): No position constant.
            BuyPosition (int): Buy position constant.
        """
        self.account = account
        self.trading_rules = trading_rules
        self.hyperparameters = hyperparameters
        self.verbose = hyperparameters.verbose # 從 hyperparameters 獲取 verbose
        self.datetime_series = datetime_series
        self.current_step_ref = current_step_ref

        self.Sell = Sell
        self.Buy = Buy
        self.Hold = Hold
        self.Fail = Fail
        self.Success = Success
        self.ShortPosition = ShortPosition
        self.NoPosition = NoPosition # 更正 NoPosiotion 為 NoPosition
        self.BuyPosition = BuyPosition

    @property
    def current_step(self) -> int:
        return self.current_step_ref[0]

    def _log_trade_verbose(self, message: str):
        if self.verbose:
            print(message)

    def _check_min_trade_size_and_log(self, trade_amount: float, action_description: str) -> bool:
        if trade_amount < self.hyperparameters.min_trade_size:
            self._log_trade_verbose(f"在 {self.datetime_series[self.current_step]} 嘗試 {action_description}，但數量不足以達到最小交易量。")
            return False
        return True

    def _calculate_long_open_amount(self, current_price: Union[float, np.ndarray]) -> float:
        return max(self.hyperparameters.min_trade_size, (self.account.current_cash * 0.9) / current_price)

    def _calculate_short_open_amount(self, current_price: Union[float, np.ndarray]) -> float:
        return max(self.hyperparameters.min_trade_size, (self.account.calculate_portfolio_value(current_price) * 0.9) / current_price)

    def _execute_open_long(self, current_price: Union[float, np.ndarray]) -> Tuple[bool, float, int]:
        trade_success = False
        trade_amount = 0.0
        action_type = self.Buy
        if self.account.current_position == 0 and self.trading_rules.is_trade_allowed('buy', self.datetime_series[self.current_step]):
            trade_amount = self._calculate_long_open_amount(current_price)
            if not self._check_min_trade_size_and_log(trade_amount, "開多"):
                return False, 0.0, self.Hold
            trade_success = self.account.execute_buy_order(trade_amount, current_price, self.hyperparameters.trading_cost)
            self._log_trade_verbose(f"在 {self.datetime_series[self.current_step]} 成功開多 {trade_amount:.2f} 單位。" if trade_success else f"在 {self.datetime_series[self.current_step]} 嘗試開多失敗。")
        else:
            self._log_trade_verbose(f"在 {self.datetime_series[self.current_step]} 嘗試開多，但已有持倉或交易規則不允許。執行 'hold' 動作。")
            action_type = self.Hold
        return trade_success, trade_amount, action_type

    def _execute_close_long(self, current_price: Union[float, np.ndarray]) -> Tuple[bool, float, int]:
        trade_success = False
        trade_amount = 0.0
        action_type = self.Sell
        if self.account.current_position > 0 and self.trading_rules.is_trade_allowed('sell', self.datetime_series[self.current_step]):
            trade_amount = self.account.current_position
            trade_success = self.account.execute_sell_order(trade_amount, current_price, self.hyperparameters.trading_cost)
            self._log_trade_verbose(f"在 {self.datetime_series[self.current_step]} 成功平多 {trade_amount:.2f} 單位。" if trade_success else f"在 {self.datetime_series[self.current_step]} 嘗試平多失敗。")
        else:
            self._log_trade_verbose(f"在 {self.datetime_series[self.current_step]} 嘗試平多，但沒有多頭持倉或交易規則不允許。執行 'hold' 動作。")
            action_type = self.Hold
        return trade_success, trade_amount, action_type

    def _execute_open_short(self, current_price: Union[float, np.ndarray]) -> Tuple[bool, float, int]:
        trade_success = False
        trade_amount = 0.0
        action_type = self.Sell
        if self.account.current_position == 0 and self.trading_rules.is_trade_allowed('sell', self.datetime_series[self.current_step]):
            trade_amount = self._calculate_short_open_amount(current_price)
            if not self._check_min_trade_size_and_log(trade_amount, "開空"):
                return False, 0.0, self.Hold
            trade_success = self.account.execute_short_sell_order(trade_amount, current_price, self.hyperparameters.trading_cost)
            self._log_trade_verbose(f"在 {self.datetime_series[self.current_step]} 成功開空 {trade_amount:.2f} 單位。" if trade_success else f"在 {self.datetime_series[self.current_step]} 嘗試開空失敗。")
        else:
            self._log_trade_verbose(f"在 {self.datetime_series[self.current_step]} 嘗試開空，但已有持倉或交易規則不允許。執行 'hold' 動作。")
            action_type = self.Hold
        return trade_success, trade_amount, action_type

    def _execute_close_short(self, current_price: Union[float, np.ndarray]) -> Tuple[bool, float, int]:
        trade_success = False
        trade_amount = 0.0
        action_type = self.Buy
        if self.account.current_position < 0 and self.trading_rules.is_trade_allowed('buy', self.datetime_series[self.current_step]):
            trade_amount = abs(self.account.current_position)
            trade_success = self.account.execute_cover_short_order(trade_amount, current_price, self.hyperparameters.trading_cost)
            self._log_trade_verbose(f"在 {self.datetime_series[self.current_step]} 成功平空 {trade_amount:.2f} 單位。" if trade_success else f"在 {self.datetime_series[self.current_step]} 嘗試平空失敗。")
        else:
            self._log_trade_verbose(f"在 {self.datetime_series[self.current_step]} 嘗試平空，但沒有空頭持倉或交易規則不允許。執行 'hold' 動作。")
            action_type = self.Hold
        return trade_success, trade_amount, action_type

    def _handle_buy_action(self, current_price: Union[float, np.ndarray]) -> Tuple[bool, float, int]:
        if self.hyperparameters.complete_trade_type == "buy_then_sell":
            return self._execute_open_long(current_price)
        elif self.hyperparameters.complete_trade_type == "buy_sell_or_sell_buy":
            if self.account.current_position == 0:
                return self._execute_open_long(current_price)
            elif self.account.current_position < 0:
                return self._execute_close_short(current_price)
        return False, 0.0, self.Hold

    def _handle_sell_action(self, current_price: Union[float, np.ndarray]) -> Tuple[bool, float, int]:
        if self.hyperparameters.complete_trade_type == "buy_then_sell":
            return self._execute_close_long(current_price)
        elif self.hyperparameters.complete_trade_type == "buy_sell_or_sell_buy":
            if self.account.current_position > 0:
                return self._execute_close_long(current_price)
            elif self.account.current_position == 0:
                return self._execute_open_short(current_price)
        return False, 0.0, self.Hold

    def execute_trade(self, action_idx: int, current_price: Union[float, np.ndarray]) -> Tuple[bool, float, int]: # 更名 Execute_order 為 execute_trade
        """
        根據動作索引執行交易，並返回交易結果。
        """
        trade_success = False
        trade_amount = 0.0
        action_type = self.Hold

        if action_idx == self.Buy:
            trade_success, trade_amount, action_type = self._handle_buy_action(current_price)
        elif action_idx == self.Sell:
            trade_success, trade_amount, action_type = self._handle_sell_action(current_price)
        elif action_idx == self.Hold:
            self._log_trade_verbose(f"在 {self.datetime_series[self.current_step]} 執行 'hold' 動作。")
            trade_success = True
            trade_amount = 0.0
        else:
            raise ValueError(f"未知的動作: {action_idx}")
        
        return trade_success, trade_amount, action_type
