import logging

import numpy as np
import pandas as pd
from typing import Tuple, Union, Optional

from modules.account import AccountManager
from modules.trading_rules import TradingRules
from modules.params import Hyperparameters

logger = logging.getLogger(__name__)


def is_bankrupt_state(
    *, cash: float, portfolio: float, position: float, price: float,
    margin_ratio: float, initial_cash: float, threshold: float,
) -> bool:
    """破產判斷的唯一定義（docs/accounting.md §3），三條件任一成立即破產：

    1. 現金 < 0
    2. margin_ratio > 0 且 淨值 < |持倉量 × 價格| × margin_ratio
    3. threshold > 0 且 淨值 < 初始現金 × threshold
    """
    if cash < 0:
        return True
    if margin_ratio > 0 and portfolio < abs(position * price) * margin_ratio:
        return True
    return threshold > 0 and portfolio < initial_cash * threshold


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

    @property
    def entry_datetime(self):
        """目前持倉的進場時間；無持倉時為 None（action mask 與第二道防線判斷當沖／隔夜用）。"""
        return self._entry_datetime

    def set_datetime_series(self, datetime_series: pd.Series):
        self.datetime_series = datetime_series

    # ── 帳戶計算（從 AccountManager 搬入）────────────────────────────────────

    def _unrealized_pnl(self, price: float) -> float:
        acc = self.account
        if acc.position > 0 and acc.average_buy_price > 0:
            return (price - acc.average_buy_price) * acc.position
        elif acc.position < 0 and acc.average_short_price > 0:
            return (acc.average_short_price - price) * abs(acc.position)
        return 0.0

    def portfolio_value(self, price: float) -> float:
        """淨值 = 初始現金 + 已實現損益 + 未實現損益。"""
        return self.account.initial_cash + self.account.realized_pnl + self._unrealized_pnl(price)

    def _bankrupt_at(self, portfolio: float, price: float) -> bool:
        return is_bankrupt_state(
            cash=self.account.cash, portfolio=portfolio, position=self.account.position,
            price=price, margin_ratio=self.account.margin_ratio,
            initial_cash=self.account.initial_cash,
            threshold=self.hyperparameters.trade.bankruptcy_threshold,
        )

    def is_bankrupt(self, price: float) -> bool:
        return self._bankrupt_at(self.portfolio_value(price), price)

    def account_state(self, price: float) -> dict:
        """統一帳戶狀態查詢：unrealized PnL 只計算一次。"""
        unrealized = self._unrealized_pnl(price)
        realized = self.account.realized_pnl
        portfolio = self.account.initial_cash + realized + unrealized
        pos = self.account.position
        mr = self.account.margin_ratio
        required_margin = abs(pos * price) * mr if mr > 0 else 0.0
        return {
            "cash": self.account.cash,
            "position": pos,
            "portfolio_value": portfolio,
            "realized_pnl": realized,
            "unrealized_pnl": unrealized,
            "total_pnl": realized + unrealized,
            "leverage": self.account.leverage,
            "margin_ratio": mr,
            "required_margin": required_margin,
            "is_bankrupt": self._bankrupt_at(portfolio, price),
            "is_unable_to_trade": self._last_open_rejected,
        }

    # ── Isolated margin liquidation ───────────────────────────────────────────

    def liquidation_price(self) -> Optional[float]:
        """Isolated 模式下的強平價（Binance maintenance margin 公式）。

        多倉：P_liq = avg * (1 - 1/L) / (1 - MMR)
        空倉：P_liq = avg * (1 + 1/L) / (1 + MMR)
        """
        acc = self.account
        L = acc.leverage
        mmr = acc.margin_ratio
        if L <= 0 or mmr >= 1.0:
            return None
        if acc.position > 0 and acc.average_buy_price > 0:
            return acc.average_buy_price * (1.0 - 1.0 / L) / (1.0 - mmr)
        if acc.position < 0 and acc.average_short_price > 0:
            return acc.average_short_price * (1.0 + 1.0 / L) / (1.0 + mmr)
        return None

    def check_intra_bar_liquidation(
        self, bar_low: float, bar_high: float,
    ) -> Optional[float]:
        """若 bar 內 wick 穿透強平價，回傳 liq_price；否則 None。"""
        if self.account.position == 0:
            return None
        liq = self.liquidation_price()
        if liq is None:
            return None
        if self.account.position > 0 and bar_low <= liq:
            return liq
        if self.account.position < 0 and bar_high >= liq:
            return liq
        return None

    def force_liquidate(self, liq_price: float) -> dict:
        """以 liq_price 強平該倉；episode 不終止。返回事件資訊。"""
        is_long = self.account.position > 0
        pos_before = self.account.position
        success, amount, _ = self._close(is_long, liq_price)
        self._entry_datetime = None
        if self.verbose and success:
            print(f"[{self._get_current_datetime()}] LIQUIDATED @ {liq_price:.4f}，"
                  f"position={pos_before:.4f} → 0")
        return {
            "liquidated": bool(success),
            "liq_price": liq_price,
            "position_before": pos_before,
            "amount": amount,
        }

    # ── Funding rate ──────────────────────────────────────────────────────────

    def apply_funding_fee(self, current_dt, price: float) -> float:
        """若當前 bar 命中 settlement_times 且持有部位，扣 funding fee。

        fee = abs(position) * price * funding_rate；多空雙向皆付（保守模擬）。
        返回實扣金額（0.0 = 未扣）。
        """
        hp = self.hyperparameters
        if not getattr(hp.trade, 'enable_funding_rate', False):
            return 0.0
        if self.account.position == 0 or price <= 0:
            return 0.0
        if not self.is_settlement_bar(current_dt):
            return 0.0
        rate = float(hp.trade.funding_rate)
        if rate <= 0:
            return 0.0
        fee = abs(self.account.position) * float(price) * rate
        self.account.charge_funding_fee(fee)
        if self.verbose:
            print(f"[{current_dt}] funding fee 扣 {fee:.4f}（rate={rate}）")
        return fee

    def is_settlement_bar(self, current_dt) -> bool:
        """current_dt 的 HH:MM 是否精確命中 settlement_times（不是 window）。"""
        if current_dt is None or not hasattr(current_dt, 'time'):
            return False
        settlement_times = self.hyperparameters.trade.settlement_times
        if not settlement_times:
            return False
        try:
            cur_hm = current_dt.time().strftime("%H:%M")
        except (AttributeError, TypeError, ValueError) as exc:
            # 有 .time 屬性卻取不出 HH:MM（例：NaT、非 datetime 物件）→ 不是結算 bar，但要留痕
            logger.warning("is_settlement_bar: cannot read HH:MM from %r (%s); treated as non-settlement",
                           current_dt, exc)
            return False
        return cur_hm in settlement_times

    # ── 工具 ──────────────────────────────────────────────────────────────────

    def _get_current_datetime(self):
        try:
            return self.datetime_series[self.current_step]
        except (IndexError, KeyError, TypeError):
            return None

    def open_amount(self, price: float) -> float:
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
        amount = self.open_amount(price)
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

    # ── target-state 語義（reward_dist v2；hp.network.target_state_actions=True）──

    def execute_target(
        self,
        target_idx: int,
        current_price: Union[float, np.ndarray],
        current_step: int,
        leverage: float = 1.0,
    ) -> Tuple[bool, float, int]:
        """target-state 語義執行：target_idx ∈ {0:SHORT, 1:FLAT, 2:LONG}。

        重複選當前 target = no-op（零成本 hold）；翻轉 = 同 step 平倉 + 反向開倉
        （兩腿成本自然入帳）。回傳 (success, total_amount, executed_target_idx)，
        executed_target_idx = 實際達成的最終倉位狀態（與 predict 分歧代表第二道防線
        拒絕或開倉失敗，分歧率應 ≈ 0）。
        """
        self.account.leverage = leverage
        self.current_step = current_step

        desired = int(target_idx) - 1                      # {-1, 0, +1}
        pos = self.account.position
        curr = 1 if pos > 0 else (-1 if pos < 0 else 0)
        if desired == curr:
            if self.verbose:
                print(f"[{self._get_current_datetime()}] target hold（{desired}）。")
            return True, 0.0, curr + 1

        current_dt = self._get_current_datetime()
        total_amount = 0.0

        # ── 第一腿：需要離開現有倉位（平倉）──────────────────────────────────
        if curr != 0:
            is_long = curr > 0
            if current_dt is not None:
                if self._entry_datetime is not None:
                    has_date = hasattr(current_dt, 'date') and hasattr(self._entry_datetime, 'date')
                    trade_type = ('day_trade'
                                  if (has_date and current_dt.date() == self._entry_datetime.date())
                                  else 'overnight_trade')
                else:
                    trade_type = 'overnight_trade'
                if not self.trading_rules.is_trade_allowed(trade_type, current_dt, self._entry_datetime):
                    if self.verbose:
                        print(f"[{current_dt}] target 平倉腿被 TradingRules 拒絕（{trade_type}）。")
                    return False, 0.0, curr + 1
            success, amount, _ = self._close(is_long, current_price)
            if not success:
                return False, 0.0, curr + 1
            total_amount += amount
            curr = 0

        # ── 第二腿：開新倉（desired ≠ 0）─────────────────────────────────────
        if desired != 0:
            if current_dt is not None:
                trade_type = 'buy' if desired > 0 else 'sell'
                if not self.trading_rules.is_trade_allowed(trade_type, current_dt, self._entry_datetime):
                    if self.verbose:
                        print(f"[{current_dt}] target 開倉腿被 TradingRules 拒絕（{trade_type}）。")
                    return False, total_amount, curr + 1
            success, amount, _ = self._open(desired > 0, current_price)
            if not success:
                # 平倉腿已成交、開倉腿失敗 → 停在 FLAT（如實回報）
                return False, total_amount, curr + 1
            total_amount += amount

        return True, total_amount, desired + 1

    # 向下相容別名
    execute_trade = execute
