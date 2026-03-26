from dataclasses import dataclass, field


# ── PositionState ─────────────────────────────────────────────────────────────

@dataclass
class PositionState:
    """純狀態容器：持倉量、加權均價、已實現損益。"""
    current_position: float = 0.0
    realized_pnl: float = 0.0

    # 多頭追蹤
    _total_buy_amount: float = 0.0
    _total_buy_cost: float = 0.0
    _average_buy_price: float = 0.0

    # 空頭追蹤
    _total_short_amount: float = 0.0
    _total_short_revenue: float = 0.0
    _average_short_price: float = 0.0

    def reset(self):
        self.current_position = 0.0
        self.realized_pnl = 0.0
        self._total_buy_amount = 0.0
        self._total_buy_cost = 0.0
        self._average_buy_price = 0.0
        self._total_short_amount = 0.0
        self._total_short_revenue = 0.0
        self._average_short_price = 0.0

    # ── 多頭均價 ──

    def record_buy(self, amount: float, cost: float):
        self._total_buy_amount += amount
        self._total_buy_cost += cost
        self._average_buy_price = (
            self._total_buy_cost / self._total_buy_amount
            if self._total_buy_amount > 0 else 0.0
        )

    def unwind_buy(self, amount: float):
        cost_removed = self._average_buy_price * amount
        self._total_buy_amount -= amount
        self._total_buy_cost -= cost_removed
        if self._total_buy_amount < 1e-9:
            self._total_buy_amount = 0.0
            self._total_buy_cost = 0.0
        self._average_buy_price = (
            self._total_buy_cost / self._total_buy_amount
            if self._total_buy_amount > 0 else 0.0
        )
        return cost_removed

    # ── 空頭均價 ──

    def record_short(self, amount: float, revenue: float):
        self._total_short_amount += amount
        self._total_short_revenue += revenue
        self._average_short_price = (
            self._total_short_revenue / self._total_short_amount
            if self._total_short_amount > 0 else 0.0
        )

    def unwind_short(self, amount: float):
        revenue_removed = self._average_short_price * amount
        self._total_short_amount -= amount
        self._total_short_revenue -= revenue_removed
        if self._total_short_amount < 1e-9:
            self._total_short_amount = 0.0
            self._total_short_revenue = 0.0
        self._average_short_price = (
            self._total_short_revenue / self._total_short_amount
            if self._total_short_amount > 0 else 0.0
        )
        return revenue_removed


# ── MarginEngine ──────────────────────────────────────────────────────────────

class MarginEngine:
    """保證金與破產判斷的靜態工具。"""

    @staticmethod
    def margin_requirement(position: float, price: float, margin_ratio: float) -> float:
        """當前持倉所需的維持保證金。"""
        if margin_ratio <= 0 or position == 0:
            return 0.0
        return abs(position * price) * margin_ratio

    @staticmethod
    def is_bankrupt(
        cash: float,
        initial_cash: float,
        realized_pnl: float,
        unrealized_pnl: float,
        position: float,
        price: float,
        margin_ratio: float,
    ) -> bool:
        """破產條件：投資組合淨值 < 維持保證金，或現金為負。"""
        if cash < 0:
            return True
        if margin_ratio > 0:
            portfolio_value = initial_cash + realized_pnl + unrealized_pnl
            required = MarginEngine.margin_requirement(position, price, margin_ratio)
            if portfolio_value < required:
                return True
        return False


# ── AccountManager ────────────────────────────────────────────────────────────

@dataclass
class AccountManager:
    """管理交易帳戶的現金、持倉和投資組合價值。

    trading_cost_rate 可在初始化時設定（不再每次傳入），
    execute_* 方法仍可傳入 trading_cost_rate 覆寫（向下相容）。
    """
    initial_cash: float
    current_cash: float = 0.0
    current_position: float = 0.0          # backward-compat alias → position.current_position
    initial_portfolio_value: float = 0.0
    realized_pnl: float = 0.0              # backward-compat alias → position.realized_pnl
    leverage: float = 1.0
    margin_ratio: float = 0.0
    trading_cost_rate: float = 0.0         # 新增：統一儲存交易成本，不再每次傳入
    verbose: bool = False

    def __post_init__(self):
        if self.initial_cash < 0:
            raise ValueError("初始現金不能為負值。")
        if self.leverage < 1.0:
            raise ValueError("槓桿倍數不能小於 1.0。")
        if not (0.0 <= self.margin_ratio <= 1.0):
            raise ValueError("保證金比率必須在 0.0 到 1.0 之間。")
        self.current_cash = self.initial_cash
        self.initial_portfolio_value = self.initial_cash
        self._pos = PositionState()

    # ── 屬性代理（確保直接存取 current_position / realized_pnl 與內部一致）──

    @property
    def _position_state(self) -> PositionState:
        return self._pos

    def reset(self):
        self.current_cash = self.initial_cash
        self.current_position = 0.0
        self.realized_pnl = 0.0
        self._pos.reset()
        if self.verbose:
            print("帳戶已重置。")

    # ── 帳戶計算 ──────────────────────────────────────────────────────────────

    def _calculate_unrealized_pnl(self, current_price: float) -> float:
        pos = self._pos
        if pos.current_position > 0 and pos._average_buy_price > 0:
            return (current_price - pos._average_buy_price) * pos.current_position
        elif pos.current_position < 0 and pos._average_short_price > 0:
            return (pos._average_short_price - current_price) * abs(pos.current_position)
        return 0.0

    def calculate_portfolio_value(self, current_price: float) -> float:
        """淨值 = 初始現金 + 已實現損益 + 未實現損益。"""
        if current_price < 0:
            raise ValueError("當前價格不能為負值。")
        return self.initial_cash + self._pos.realized_pnl + self._calculate_unrealized_pnl(current_price)

    def is_bankrupt(self, current_price: float) -> bool:
        return MarginEngine.is_bankrupt(
            cash=self.current_cash,
            initial_cash=self.initial_cash,
            realized_pnl=self._pos.realized_pnl,
            unrealized_pnl=self._calculate_unrealized_pnl(current_price),
            position=self._pos.current_position,
            price=current_price,
            margin_ratio=self.margin_ratio,
        )

    def _calculate_margin_requirements(self, current_price: float) -> float:
        return MarginEngine.margin_requirement(
            self._pos.current_position, current_price, self.margin_ratio
        )

    def _check_margin_call(self, current_price: float) -> bool:
        return self.is_bankrupt(current_price)

    def update_account(self, pnl: float):
        self.current_cash += pnl
        self._pos.realized_pnl += pnl
        self.realized_pnl = self._pos.realized_pnl

    # ── 執行方法（trading_cost_rate 可選覆寫）────────────────────────────────

    def _cost_rate(self, override) -> float:
        return self.trading_cost_rate if override is None else override

    def execute_buy_order(self, amount: float, price: float,
                          trading_cost_rate: float = None) -> bool:
        if amount <= 0 or price <= 0:
            return False
        cost_rate = self._cost_rate(trading_cost_rate)
        total_cost = amount * price
        effective_cost = total_cost / self.leverage
        cost_with_fees = effective_cost * (1 + cost_rate)

        if self.current_cash < cost_with_fees:
            if self.verbose:
                print(f"資金不足：需 {cost_with_fees:.2f}，有 {self.current_cash:.2f}")
            return False

        if self.margin_ratio > 0:
            future_pos = self._pos.current_position + amount
            required_margin = abs(future_pos * price) * self.margin_ratio
            available_margin = self.current_cash - cost_with_fees
            if available_margin < required_margin:
                if self.verbose:
                    print(f"保證金不足：需 {required_margin:.2f}，可用 {available_margin:.2f}")
                return False

        self.current_cash -= cost_with_fees
        self._pos.current_position += amount
        self._pos.record_buy(amount, total_cost)
        self.current_position = self._pos.current_position
        if self.verbose:
            print(f"買入 {amount:.4f} @ {price:.2f}，成本 {cost_with_fees:.2f}")
        return True

    def execute_sell_order(self, amount: float, price: float,
                           trading_cost_rate: float = None) -> bool:
        if amount <= 0 or price <= 0:
            return False
        if self._pos.current_position < amount:
            if self.verbose:
                print(f"持倉不足：有 {self._pos.current_position:.4f}，需 {amount:.4f}")
            return False
        if self._pos._average_buy_price == 0:
            return False
        cost_rate = self._cost_rate(trading_cost_rate)
        cost_of_assets = self._pos._average_buy_price * amount
        initial_margin = cost_of_assets / self.leverage
        revenue = amount * price
        pnl = revenue - cost_of_assets
        fee = revenue * cost_rate
        net_cash_change = initial_margin + pnl - fee

        self.current_cash += net_cash_change
        self._pos.current_position -= amount
        self._pos.unwind_buy(amount)
        self._pos.realized_pnl += pnl
        self.current_position = self._pos.current_position
        self.realized_pnl = self._pos.realized_pnl
        if self.verbose:
            print(f"賣出 {amount:.4f} @ {price:.2f}，PnL {pnl:.2f}")
        return True

    def execute_short_sell_order(self, amount: float, price: float,
                                 trading_cost_rate: float = None) -> bool:
        if amount <= 0 or price <= 0:
            return False
        cost_rate = self._cost_rate(trading_cost_rate)
        total_revenue = amount * price
        margin_required = total_revenue / self.leverage
        fee = total_revenue * cost_rate
        total_deduction = margin_required + fee

        if self.current_cash < total_deduction:
            if self.verbose:
                print(f"資金不足做空：需 {total_deduction:.2f}，有 {self.current_cash:.2f}")
            return False

        if self.margin_ratio > 0:
            future_pos = self._pos.current_position - amount
            required_margin = abs(future_pos * price) * self.margin_ratio
            available_margin = self.current_cash - total_deduction
            if available_margin < required_margin:
                return False

        self.current_cash -= total_deduction
        self._pos.current_position -= amount
        self._pos.record_short(amount, total_revenue)
        self.current_position = self._pos.current_position
        if self.verbose:
            print(f"開空 {amount:.4f} @ {price:.2f}")
        return True

    def execute_cover_short_order(self, amount: float, price: float,
                                  trading_cost_rate: float = None) -> bool:
        if amount <= 0 or price <= 0:
            return False
        if self._pos.current_position >= 0 or abs(self._pos.current_position) < amount:
            if self.verbose:
                print(f"空頭持倉不足：有 {self._pos.current_position:.4f}，需 {amount:.4f}")
            return False
        if self._pos._average_short_price == 0:
            return False
        cost_rate = self._cost_rate(trading_cost_rate)
        original_revenue = self._pos._average_short_price * amount
        initial_margin = original_revenue / self.leverage
        cover_cost = amount * price
        pnl = original_revenue - cover_cost
        fee = cover_cost * cost_rate
        net_cash_change = initial_margin + pnl - fee

        self.current_cash += net_cash_change
        self._pos.current_position += amount
        self._pos.unwind_short(amount)
        self._pos.realized_pnl += pnl
        self.current_position = self._pos.current_position
        self.realized_pnl = self._pos.realized_pnl
        if self.verbose:
            print(f"平空 {amount:.4f} @ {price:.2f}，PnL {pnl:.2f}")
        return True

    # ── 查詢 ──────────────────────────────────────────────────────────────────

    def get_current_account_state(self, current_price: float) -> dict:
        unrealized_pnl = self._calculate_unrealized_pnl(current_price)
        portfolio_value = self.calculate_portfolio_value(current_price)
        return {
            "cash": self.current_cash,
            "position": self._pos.current_position,
            "portfolio_value": portfolio_value,
            "realized_pnl": self._pos.realized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "total_pnl": self._pos.realized_pnl + unrealized_pnl,
            "leverage": self.leverage,
            "margin_ratio": self.margin_ratio,
            "required_margin": self._calculate_margin_requirements(current_price),
            "is_bankrupt": self.is_bankrupt(current_price),
        }

    # ── backward-compat 均價存取 ──────────────────────────────────────────────

    def _get_average_buy_price(self) -> float:
        return self._pos._average_buy_price

    def _get_average_short_price(self) -> float:
        return self._pos._average_short_price


if __name__ == "__main__":
    account = AccountManager(initial_cash=10000.0, verbose=True)
    account.execute_buy_order(0.5, 20000.0, 0.0005)
    print(account.get_current_account_state(21000.0))
    account.execute_sell_order(0.5, 21000.0, 0.0005)
    print(account.get_current_account_state(21000.0))
