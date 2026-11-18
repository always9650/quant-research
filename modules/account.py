from dataclasses import dataclass


# ── PositionState ─────────────────────────────────────────────────────────────

@dataclass
class PositionState:
    """純狀態容器：持倉量、加權均價、已實現損益、isolated margin。"""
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

    # Isolated margin（顯式追蹤目前鎖在 position 內的保證金）
    # 等於進場時 cost / leverage 的累加；平倉時按比例釋放。
    _current_isolated_margin: float = 0.0

    def reset(self):
        self.current_position = 0.0
        self.realized_pnl = 0.0
        self._total_buy_amount = 0.0
        self._total_buy_cost = 0.0
        self._average_buy_price = 0.0
        self._total_short_amount = 0.0
        self._total_short_revenue = 0.0
        self._average_short_price = 0.0
        self._current_isolated_margin = 0.0

    # ── 多頭均價 ──

    def record_buy(self, amount: float, cost: float, margin: float = 0.0):
        self._total_buy_amount += amount
        self._total_buy_cost += cost
        self._current_isolated_margin += margin
        self._average_buy_price = (
            self._total_buy_cost / self._total_buy_amount
            if self._total_buy_amount > 0 else 0.0
        )

    def unwind_buy(self, amount: float):
        cost_removed = self._average_buy_price * amount
        proportion = (
            amount / self._total_buy_amount if self._total_buy_amount > 0 else 0.0
        )
        margin_released = self._current_isolated_margin * proportion
        self._total_buy_amount -= amount
        self._total_buy_cost -= cost_removed
        self._current_isolated_margin -= margin_released
        if self._total_buy_amount < 1e-9:
            self._total_buy_amount = 0.0
            self._total_buy_cost = 0.0
            self._current_isolated_margin = 0.0
        self._average_buy_price = (
            self._total_buy_cost / self._total_buy_amount
            if self._total_buy_amount > 0 else 0.0
        )
        return cost_removed, margin_released

    # ── 空頭均價 ──

    def record_short(self, amount: float, revenue: float, margin: float = 0.0):
        self._total_short_amount += amount
        self._total_short_revenue += revenue
        self._current_isolated_margin += margin
        self._average_short_price = (
            self._total_short_revenue / self._total_short_amount
            if self._total_short_amount > 0 else 0.0
        )

    def unwind_short(self, amount: float):
        revenue_removed = self._average_short_price * amount
        proportion = (
            amount / self._total_short_amount if self._total_short_amount > 0 else 0.0
        )
        margin_released = self._current_isolated_margin * proportion
        self._total_short_amount -= amount
        self._total_short_revenue -= revenue_removed
        self._current_isolated_margin -= margin_released
        if self._total_short_amount < 1e-9:
            self._total_short_amount = 0.0
            self._total_short_revenue = 0.0
            self._current_isolated_margin = 0.0
        self._average_short_price = (
            self._total_short_revenue / self._total_short_amount
            if self._total_short_amount > 0 else 0.0
        )
        return revenue_removed, margin_released

    # ── 公開均價存取 ──

    @property
    def average_buy_price(self) -> float:
        return self._average_buy_price

    @property
    def average_short_price(self) -> float:
        return self._average_short_price

    @property
    def current_isolated_margin(self) -> float:
        return self._current_isolated_margin

    def add_realized_pnl(self, pnl: float):
        self.realized_pnl += pnl


# ── AccountManager ────────────────────────────────────────────────────────────

@dataclass
class AccountManager:
    """純帳務 ledger：只記錄狀態變化，所有計算由 Broker 負責。"""
    initial_cash: float
    leverage: float = 1.0
    trading_cost_rate: float = 0.0
    margin_ratio: float = 0.0
    verbose: bool = False

    def __post_init__(self):
        if self.initial_cash < 0:
            raise ValueError("初始現金不能為負值。")
        if self.leverage < 1.0:
            raise ValueError("槓桿倍數不能小於 1.0。")
        if not (0.0 <= self.margin_ratio <= 1.0):
            raise ValueError("保證金比率必須在 0.0 到 1.0 之間。")
        self.cash: float = self.initial_cash
        self._pos = PositionState()

    def reset(self):
        self.cash = self.initial_cash
        self._pos.reset()

    @property
    def position(self) -> float:
        return self._pos.current_position

    @property
    def realized_pnl(self) -> float:
        return self._pos.realized_pnl

    @property
    def average_buy_price(self) -> float:
        """多頭加權均價；無多頭時為 0。"""
        return self._pos.average_buy_price

    @property
    def average_short_price(self) -> float:
        """空頭加權均價；無空頭時為 0。"""
        return self._pos.average_short_price

    @property
    def isolated_margin(self) -> float:
        """目前鎖在倉位內的逐倉保證金（開倉 cost / leverage 的累加，平倉按比例釋放）。"""
        return self._pos.current_isolated_margin

    # ── 純記錄方法（broker 驗證後才呼叫）────────────────────────────────────

    def buy(self, amount: float, price: float) -> bool:
        """記錄買入。僅驗證 amount>0, price>0。"""
        if amount <= 0 or price <= 0:
            return False
        total_cost = amount * price
        margin = total_cost / self.leverage
        fee = total_cost * self.trading_cost_rate
        self.cash -= margin + fee
        self._pos.current_position += amount
        self._pos.record_buy(amount, total_cost, margin)
        self._pos.add_realized_pnl(-fee)
        return True

    def sell(self, amount: float, price: float) -> bool:
        """記錄賣出。僅驗證 amount>0, price>0。"""
        if amount <= 0 or price <= 0:
            return False
        cost_of_assets = self._pos.average_buy_price * amount
        revenue = amount * price
        pnl = revenue - cost_of_assets
        fee = revenue * self.trading_cost_rate
        _, margin_released = self._pos.unwind_buy(amount)
        self.cash += margin_released + pnl - fee
        self._pos.current_position -= amount
        self._pos.add_realized_pnl(pnl - fee)
        return True

    def short(self, amount: float, price: float) -> bool:
        """記錄開空。僅驗證 amount>0, price>0。"""
        if amount <= 0 or price <= 0:
            return False
        total_revenue = amount * price
        margin_required = total_revenue / self.leverage
        fee = total_revenue * self.trading_cost_rate
        self.cash -= margin_required + fee
        self._pos.current_position -= amount
        self._pos.record_short(amount, total_revenue, margin_required)
        self._pos.add_realized_pnl(-fee)
        return True

    def cover(self, amount: float, price: float) -> bool:
        """記錄平空。僅驗證 amount>0, price>0。"""
        if amount <= 0 or price <= 0:
            return False
        original_revenue = self._pos.average_short_price * amount
        cover_cost = amount * price
        pnl = original_revenue - cover_cost
        fee = cover_cost * self.trading_cost_rate
        _, margin_released = self._pos.unwind_short(amount)
        self.cash += margin_released + pnl - fee
        self._pos.current_position += amount
        self._pos.add_realized_pnl(pnl - fee)
        return True

    def charge_funding_fee(self, fee: float):
        """扣 funding rate 費用（不影響 position；扣 cash + 記 realized_pnl）。"""
        if fee <= 0:
            return
        self.cash -= fee
        self._pos.add_realized_pnl(-fee)
