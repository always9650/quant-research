import numpy as np
import pandas as pd
from typing import Tuple, Union

from modules.account import AccountManager
from modules.trading_rules import TradingRules
from modules.params import Hyperparameters


# ── PositionSizer ─────────────────────────────────────────────────────────────

class PositionSizer:
    """計算開倉量（多空共用）。"""

    @staticmethod
    def calculate(
        portfolio_value: float,
        price: float,
        leverage: float,
        position_ratio: float,
        min_trade_size: float,
        max_trade_volume: float,
    ) -> float:
        """根據組合淨值、槓桿和倉位比例計算開倉名義量。"""
        if price < 1e-9:
            return 0.0
        max_notional = portfolio_value * leverage
        target_notional = max_notional * position_ratio
        amount = min(target_notional / price, max_trade_volume)
        return max(min_trade_size, amount)


# ── Broker ────────────────────────────────────────────────────────────────────

class Broker:
    """負責執行交易邏輯的代理人。"""

    Sell: int
    Buy: int
    Hold: int
    Fail: int
    Success: int

    def __init__(
        self,
        account: AccountManager,
        trading_rules: TradingRules,
        hyperparameters: Hyperparameters,
        datetime_series: pd.Series,
        Sell: int,
        Buy: int,
        Hold: int,
        Fail: int,
        Success: int,
    ):
        self.account = account
        self.trading_rules = trading_rules
        self.hyperparameters = hyperparameters
        self.verbose = hyperparameters.verbose
        self.datetime_series = datetime_series
        self.current_step = 0

        self.Sell = Sell
        self.Buy = Buy
        self.Hold = Hold
        self.Fail = Fail
        self.Success = Success
        self._entry_datetime = None  # 記錄開倉時間，用於 day/overnight 規則驗證

    def set_datetime_series(self, datetime_series: pd.Series):
        self.datetime_series = datetime_series

    # ── 工具 ──────────────────────────────────────────────────────────────────

    def _get_current_datetime(self):
        try:
            return self.datetime_series[self.current_step]
        except (IndexError, KeyError, TypeError):
            return None

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def _open_amount(self, current_price: Union[float, np.ndarray]) -> float:
        """PositionSizer.calculate() 的薄包裝（從 hyperparameters 讀取設定）。"""
        hp = self.hyperparameters
        portfolio_value = self.account.calculate_portfolio_value(current_price)
        return PositionSizer.calculate(
            portfolio_value=portfolio_value,
            price=float(current_price),
            leverage=hp.leverage,
            position_ratio=hp.position_ratio,
            min_trade_size=hp.min_trade_size,
            max_trade_volume=hp.max_trade_volume,
        )

    def _check_min_size(self, amount: float, desc: str) -> bool:
        if amount < self.hyperparameters.min_trade_size:
            self._log(f"[{self.datetime_series[self.current_step]}] {desc} 數量不足最小交易量。")
            return False
        return True

    # ── 原子交易操作 ──────────────────────────────────────────────────────────

    def _execute_open_long(self, current_price) -> Tuple[bool, float, int]:
        if self.account.current_position != 0:
            self._log(f"[{self.datetime_series[self.current_step]}] 已有持倉，無法開多。")
            return False, 0.0, self.Hold
        amount = self._open_amount(current_price)
        if not self._check_min_size(amount, "開多"):
            return False, 0.0, self.Hold
        ok = self.account.execute_buy_order(amount, current_price)
        if ok:
            self._entry_datetime = self._get_current_datetime()
        self._log(f"[{self.datetime_series[self.current_step]}] 開多 {amount:.4f} {'成功' if ok else '失敗'}")
        return ok, amount, self.Buy

    def _execute_close_long(self, current_price) -> Tuple[bool, float, int]:
        if self.account.current_position <= 0:
            self._log(f"[{self.datetime_series[self.current_step]}] 無多頭持倉可平。")
            return False, 0.0, self.Hold
        amount = self.account.current_position
        ok = self.account.execute_sell_order(amount, current_price)
        if ok:
            self._entry_datetime = None
        self._log(f"[{self.datetime_series[self.current_step]}] 平多 {amount:.4f} {'成功' if ok else '失敗'}")
        return ok, amount, self.Sell

    def _execute_open_short(self, current_price) -> Tuple[bool, float, int]:
        if self.account.current_position != 0:
            self._log(f"[{self.datetime_series[self.current_step]}] 已有持倉，無法開空。")
            return False, 0.0, self.Hold
        amount = self._open_amount(current_price)
        if not self._check_min_size(amount, "開空"):
            return False, 0.0, self.Hold
        ok = self.account.execute_short_sell_order(amount, current_price)
        if ok:
            self._entry_datetime = self._get_current_datetime()
        self._log(f"[{self.datetime_series[self.current_step]}] 開空 {amount:.4f} {'成功' if ok else '失敗'}")
        return ok, amount, self.Sell

    def _execute_close_short(self, current_price) -> Tuple[bool, float, int]:
        if self.account.current_position >= 0:
            self._log(f"[{self.datetime_series[self.current_step]}] 無空頭持倉可平。")
            return False, 0.0, self.Hold
        amount = abs(self.account.current_position)
        ok = self.account.execute_cover_short_order(amount, current_price)
        if ok:
            self._entry_datetime = None
        self._log(f"[{self.datetime_series[self.current_step]}] 平空 {amount:.4f} {'成功' if ok else '失敗'}")
        return ok, amount, self.Buy

    # ── 動作處理（維持與原版相同語意）────────────────────────────────────────

    def _handle_buy_action(self, current_price) -> Tuple[bool, float, int]:
        hp = self.hyperparameters
        if hp.complete_trade_type == "buy_then_sell":
            return self._execute_open_long(current_price)
        # buy_sell_or_sell_buy
        if self.account.current_position == 0:
            return self._execute_open_long(current_price)
        elif self.account.current_position < 0:
            return self._execute_close_short(current_price)
        return False, 0.0, self.Hold

    def _handle_sell_action(self, current_price) -> Tuple[bool, float, int]:
        hp = self.hyperparameters
        if hp.complete_trade_type == "buy_then_sell":
            return self._execute_close_long(current_price)
        # buy_sell_or_sell_buy
        if self.account.current_position > 0:
            return self._execute_close_long(current_price)
        elif self.account.current_position == 0:
            return self._execute_open_short(current_price)
        return False, 0.0, self.Hold

    def execute_trade(
        self,
        action_idx: int,
        current_price: Union[float, np.ndarray],
        current_step: int,
        leverage: float = 1.0,
    ) -> Tuple[bool, float, int]:
        """根據動作索引執行交易，返回 (success, amount, actual_action_type)。"""
        self.account.leverage = leverage
        self.current_step = current_step

        # TradingRules 驗證：確定交易類型並檢查是否允許
        current_dt = self._get_current_datetime()
        if action_idx != self.Hold and current_dt is not None:
            hp = self.hyperparameters
            pos = self.account.current_position
            is_closing = (
                (hp.complete_trade_type == 'buy_then_sell' and action_idx == self.Sell and pos > 0) or
                (hp.complete_trade_type != 'buy_then_sell' and (
                    (action_idx == self.Buy and pos < 0) or
                    (action_idx == self.Sell and pos > 0)
                ))
            )
            if is_closing and self._entry_datetime is not None:
                has_date = hasattr(current_dt, 'date') and hasattr(self._entry_datetime, 'date')
                trade_type = 'day_trade' if (has_date and current_dt.date() == self._entry_datetime.date()) else 'overnight_trade'
            elif is_closing:
                trade_type = 'overnight_trade'
            else:
                trade_type = 'buy' if action_idx == self.Buy else 'sell'

            if not self.trading_rules.is_trade_allowed(trade_type, current_dt, self._entry_datetime):
                self._log(f"[{current_dt}] 交易被 TradingRules 拒絕（{trade_type}）。")
                return False, 0.0, self.Hold

        if action_idx == self.Buy:
            return self._handle_buy_action(current_price)
        elif action_idx == self.Sell:
            return self._handle_sell_action(current_price)
        elif action_idx == self.Hold:
            self._log(f"[{self.datetime_series[self.current_step]}] Hold。")
            return True, 0.0, self.Hold
        else:
            raise ValueError(f"未知動作: {action_idx}")
