import numpy as np
import pandas as pd
from typing import Tuple, Union

from modules.account import AccountManager
from modules.trading_rules import TradingRules
from modules.params import Hyperparameters


# ── Broker ────────────────────────────────────────────────────────────────────

class Broker:
    """環境與帳戶的中間者：所有計算與驗證皆在此進行。"""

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
        self._entry_datetime = None
        self._last_open_rejected: bool = False

    def set_datetime_series(self, datetime_series: pd.Series):
        self.datetime_series = datetime_series

    # ── 帳戶計算（從 AccountManager 搬入）────────────────────────────────────

    def _unrealized_pnl(self, price: float) -> float:
        pos = self.account._pos
        if pos.current_position > 0 and pos._average_buy_price > 0:
            return (price - pos._average_buy_price) * pos.current_position
        elif pos.current_position < 0 and pos._average_short_price > 0:
            return (pos._average_short_price - price) * abs(pos.current_position)
        return 0.0

    def portfolio_value(self, price: float) -> float:
        """淨值 = 初始現金 + 已實現損益 + 未實現損益。"""
        return self.account.initial_cash + self.account._pos.realized_pnl + self._unrealized_pnl(price)

    def is_bankrupt(self, price: float) -> bool:
        if self.account.cash < 0:
            return True
        mr = self.account.margin_ratio
        if mr > 0:
            pv = self.portfolio_value(price)
            required = abs(self.account._pos.current_position * price) * mr
            if pv < required:
                return True
        threshold = self.hyperparameters.trade.bankruptcy_threshold
        if threshold > 0:
            pv = self.portfolio_value(price)
            if pv < self.account.initial_cash * threshold:
                return True
        return False

    def account_state(self, price: float) -> dict:
        """統一帳戶狀態查詢：unrealized PnL 只計算一次。"""
        unrealized = self._unrealized_pnl(price)
        portfolio = self.account.initial_cash + self.account._pos.realized_pnl + unrealized
        pos = self.account._pos.current_position
        mr = self.account.margin_ratio
        required_margin = abs(pos * price) * mr if mr > 0 else 0.0
        threshold = self.hyperparameters.trade.bankruptcy_threshold
        bankrupt = (
            (self.account.cash < 0)
            or (mr > 0 and portfolio < required_margin)
            or (threshold > 0 and portfolio < self.account.initial_cash * threshold)
        )
        return {
            "cash": self.account.cash,
            "position": pos,
            "portfolio_value": portfolio,
            "realized_pnl": self.account._pos.realized_pnl,
            "unrealized_pnl": unrealized,
            "total_pnl": self.account._pos.realized_pnl + unrealized,
            "leverage": self.account.leverage,
            "margin_ratio": mr,
            "required_margin": required_margin,
            "is_bankrupt": bankrupt,
            "is_unable_to_trade": self._last_open_rejected,
        }

    # ── 工具 ──────────────────────────────────────────────────────────────────

    def _get_current_datetime(self):
        try:
            return self.datetime_series[self.current_step]
        except (IndexError, KeyError, TypeError):
            return None

    def _calc_amount(self, price: float) -> float:
        """計算開倉量（從 portfolio_value 出發）。"""
        if price < 1e-9:
            return 0.0
        hp = self.hyperparameters
        pv = self.portfolio_value(float(price))
        target_notional = pv * self.account.leverage * hp.position_ratio
        amount = min(target_notional / price, hp.max_trade_volume)
        return max(hp.min_trade_size, amount)

    def _can_open(self, amount: float, price: float, is_long: bool) -> bool:
        """驗證現金與保證金是否足夠開倉。"""
        cost_rate = self.account.trading_cost_rate
        if is_long:
            notional = amount * price
            deduction = notional / self.account.leverage + notional * cost_rate
        else:
            total_revenue = amount * price
            deduction = total_revenue / self.account.leverage + total_revenue * cost_rate

        if self.account.cash < deduction:
            if self.verbose:
                print(f"[{self._get_current_datetime()}] 資金不足，無法開倉。")
            self._last_open_rejected = True
            return False

        mr = self.account.margin_ratio
        if mr > 0:
            future_pos = self.account.position + (amount if is_long else -amount)
            required = abs(future_pos * price) * mr
            # 使用 portfolio_value（equity）做維持保證金檢查，與 is_bankrupt() 邏輯一致
            # margin 鎖定後仍屬 equity；只有手續費是真正損耗
            fee = amount * price * self.account.trading_cost_rate
            if self.portfolio_value(price) - fee < required:
                if self.verbose:
                    print(f"[{self._get_current_datetime()}] 保證金不足。")
                self._last_open_rejected = True
                return False

        self._last_open_rejected = False
        return True

    # ── 原子交易操作 ──────────────────────────────────────────────────────────

    def _open(self, is_long: bool, price: float) -> Tuple[bool, float, int]:
        """開倉（多/空）。"""
        if self.account.position != 0:
            if self.verbose:
                print(f"[{self._get_current_datetime()}] 已有持倉，無法{'開多' if is_long else '開空'}。")
            return False, 0.0, self.Hold
        amount = self._calc_amount(price)
        if amount < self.hyperparameters.min_trade_size:
            if self.verbose:
                print(f"[{self._get_current_datetime()}] 數量不足最小交易量。")
            return False, 0.0, self.Hold
        if not self._can_open(amount, price, is_long):
            return False, 0.0, self.Hold
        if is_long:
            self.account.buy(amount, price)
        else:
            self.account.short(amount, price)
        self._entry_datetime = self._get_current_datetime()
        if self.verbose:
            print(f"[{self._get_current_datetime()}] {'開多' if is_long else '開空'} {amount:.4f} 成功")
        return True, amount, (self.Buy if is_long else self.Sell)

    def _close(self, is_long: bool, price: float) -> Tuple[bool, float, int]:
        """平倉（多/空）。"""
        pos = self.account.position
        if is_long and pos <= 0:
            if self.verbose:
                print(f"[{self._get_current_datetime()}] 無多頭持倉可平。")
            return False, 0.0, self.Hold
        if not is_long and pos >= 0:
            if self.verbose:
                print(f"[{self._get_current_datetime()}] 無空頭持倉可平。")
            return False, 0.0, self.Hold
        amount = pos if is_long else abs(pos)
        if is_long:
            self.account.sell(amount, price)
        else:
            self.account.cover(amount, price)
        self._entry_datetime = None
        if self.verbose:
            print(f"[{self._get_current_datetime()}] {'平多' if is_long else '平空'} {amount:.4f} 成功")
        return True, amount, (self.Sell if is_long else self.Buy)

    # ── 動作處理 ──────────────────────────────────────────────────────────────

    def _handle_buy_action(self, price: float) -> Tuple[bool, float, int]:
        hp = self.hyperparameters
        if hp.trading_direction == "long":
            return self._open(True, price)
        pos = self.account.position
        if pos == 0:
            return self._open(True, price)
        elif pos < 0:
            return self._close(False, price)
        return False, 0.0, self.Hold

    def _handle_sell_action(self, price: float) -> Tuple[bool, float, int]:
        hp = self.hyperparameters
        if hp.trading_direction == "long":
            return self._close(True, price)
        pos = self.account.position
        if pos > 0:
            return self._close(True, price)
        elif pos == 0:
            return self._open(False, price)
        return False, 0.0, self.Hold

    def execute(
        self,
        action_idx: int,
        current_price: Union[float, np.ndarray],
        current_step: int,
        leverage: float = 1.0,
    ) -> Tuple[bool, float, int]:
        """根據動作索引執行交易，返回 (success, amount, actual_action_type)。"""
        self.account.leverage = leverage
        self.current_step = current_step

        current_dt = self._get_current_datetime()
        if action_idx != self.Hold and current_dt is not None:
            hp = self.hyperparameters
            pos = self.account.position
            is_closing = (
                (hp.trading_direction == 'long' and action_idx == self.Sell and pos > 0) or
                (hp.trading_direction == 'long_short' and (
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
                if self.verbose:
                    print(f"[{current_dt}] 交易被 TradingRules 拒絕（{trade_type}）。")
                return False, 0.0, self.Hold

        if action_idx == self.Buy:
            return self._handle_buy_action(current_price)
        elif action_idx == self.Sell:
            return self._handle_sell_action(current_price)
        elif action_idx == self.Hold:
            if self.verbose:
                print(f"[{self._get_current_datetime()}] Hold。")
            return True, 0.0, self.Hold
        else:
            raise ValueError(f"未知動作: {action_idx}")

    # 向下相容別名
    execute_trade = execute
