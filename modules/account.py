from dataclasses import dataclass


@dataclass
class AccountManager:
    """
    管理交易帳戶的現金、持倉和投資組合價值。

    此類別提供買入、賣出和計算投資組合價值的方法，
    模擬真實交易中的帳戶狀態變化。
    """
    initial_cash: float
    current_cash: float = 0.0
    current_position: float = 0.0
    initial_portfolio_value: float = 0.0 # 新增初始投資組合價值
    realized_pnl: float = 0.0 # 新增已實現損益
    leverage: float = 1.0
    margin_ratio: float = 0.0
    verbose: bool = False

    # 新增追蹤平均買入/做空價格的屬性
    _total_buy_amount: float = 0.0
    _total_buy_cost: float = 0.0
    _total_short_amount: float = 0.0
    _total_short_revenue: float = 0.0

    # 新增快取屬性以儲存計算好的平均價格
    _average_buy_price: float = 0.0
    _average_short_price: float = 0.0

    def __post_init__(self):
        if self.initial_cash < 0:
            raise ValueError("初始現金不能為負值。")
        if self.leverage < 1.0:
            raise ValueError("槓桿倍數不能小於 1.0。")
        if not (0.0 <= self.margin_ratio <= 1.0):
            raise ValueError("保證金比率必須在 0.0 到 1.0 之間。")
        self.current_cash = self.initial_cash
        self.initial_portfolio_value = self.initial_cash # 初始化時設定
        self._total_buy_amount = 0.0 # 初始化追蹤屬性
        self._total_buy_cost = 0.0
        self._total_short_amount = 0.0
        self._total_short_revenue = 0.0
        self._average_buy_price = 0.0  # 初始化快取
        self._average_short_price = 0.0  # 初始化快取

    def reset(self):
        """
        重置帳戶狀態到初始值。
        """
        self.current_cash = self.initial_cash
        self.current_position = 0.0
        self.realized_pnl = 0.0
        self._total_buy_amount = 0.0 # 重置追蹤屬性
        self._total_buy_cost = 0.0
        self._total_short_amount = 0.0
        self._total_short_revenue = 0.0
        self._average_buy_price = 0.0  # 重置快取
        self._average_short_price = 0.0  # 重置快取
        if self.verbose:
            print("帳戶已重置。")

    def update_account(self, pnl: float):
        """
        根據損益更新帳戶現金。
        """
        self.current_cash += pnl
        self.realized_pnl += pnl
        if self.verbose:
            print(f"帳戶更新：損益 {pnl:.2f}，當前現金 {self.current_cash:.2f}")

    def is_bankrupt(self, current_price: float) -> bool:
        """
        檢查帳戶是否破產。
        破產條件：投資組合總價值低於維持保證金要求，或現金為負。
        """
        if self.margin_ratio > 0:
            current_portfolio_value = self.calculate_portfolio_value(current_price)
            required_margin = self._calculate_margin_requirements(current_price)
            if current_portfolio_value < required_margin:
                if self.verbose:
                    print(f"帳戶破產！投資組合價值 ({current_portfolio_value:.2f}) 低於所需保證金 ({required_margin:.2f})。")
                return True
        
        if self.current_cash < 0:
            if self.verbose:
                print(f"帳戶破產！現金為負 ({self.current_cash:.2f})。")
            return True
        return False

    def _calculate_margin_requirements(self, current_price: float) -> float:
        """
        計算當前持倉所需的保證金。
        """
        if self.margin_ratio > 0 and self.current_position != 0:
            return abs(self.current_position * current_price) * self.margin_ratio
        return 0.0

    def _check_margin_call(self, current_price: float) -> bool:
        """
        檢查是否達到強制平倉條件。
        """
        if self.margin_ratio > 0 and self.current_position != 0:
            current_portfolio_value = self.calculate_portfolio_value(current_price)
            required_margin = self._calculate_margin_requirements(current_price)
            
            if current_portfolio_value < required_margin:
                if self.verbose:
                    print(f"觸發強制平倉！投資組合價值: {current_portfolio_value:.2f}，所需保證金: {required_margin:.2f}")
                return True
        return False

    def execute_buy_order(self, amount: float, price: float, trading_cost_rate: float = 0.0) -> bool:
        """
        執行買入操作。
        """
        if amount <= 0 or price <= 0:
            if self.verbose:
                print("買入數量和價格必須為正值。")
            return False

        total_cost = amount * price
        cost_with_fees = total_cost * (1 + trading_cost_rate)

        effective_cost = total_cost / self.leverage
        cost_with_fees_and_leverage = effective_cost * (1 + trading_cost_rate)

        if self.current_cash >= cost_with_fees_and_leverage:
            if self.margin_ratio > 0:
                future_position = self.current_position + amount
                required_margin = abs(future_position * price) * self.margin_ratio
                available_margin = self.current_cash - cost_with_fees_and_leverage

                if available_margin < required_margin:
                    if self.verbose:
                        print(f"保證金不足，無法買入 {amount} 單位。所需保證金: {required_margin:.2f}，可用保證金: {available_margin:.2f}")
                    return False

            self.current_cash -= cost_with_fees_and_leverage
            self.current_position += amount
            self._total_buy_amount += amount # 新增
            self._total_buy_cost += total_cost # 新增
            self._update_average_buy_price()  # 更新快取
            if self.verbose:
                print(f"成功買入 {amount} 單位 {price}，總成本 (含費用): {cost_with_fees_and_leverage:.2f}")
            return True
        else:
            if self.verbose:
                print(f"資金不足，無法買入 {amount} 單位。所需資金: {cost_with_fees_and_leverage:.2f}，可用資金: {self.current_cash:.2f}")
            return False

    def execute_sell_order(self, amount: float, price: float, trading_cost_rate: float = 0.0) -> bool:
        """
        執行賣出操作（平多倉）。
        """
        if amount <= 0 or price <= 0:
            if self.verbose:
                print("賣出數量和價格必須為正值。")
            return False

        if self.current_position >= amount:
            # 1. 計算賣出資產的原始成本
            avg_buy_price = self._get_average_buy_price()
            if avg_buy_price == 0:
                if self.verbose:
                    print("錯誤：找不到平均買入價格，無法計算損益。")
                return False
            cost_of_assets_sold = avg_buy_price * amount

            # 2. 計算這部分資產的初始保證金
            initial_margin_for_sold_assets = cost_of_assets_sold / self.leverage

            # 3. 計算已實現損益 (Realized PnL)
            revenue = amount * price
            pnl = revenue - cost_of_assets_sold
            self.realized_pnl += pnl

            # 4. 計算總的現金變動 (返還的保證金 + 已實現損益 - 交易費用)
            sell_fee = revenue * trading_cost_rate
            net_cash_change = initial_margin_for_sold_assets + pnl - sell_fee
            self.current_cash += net_cash_change
            
            # 5. 更新持倉和平均成本
            self.current_position -= amount
            self._total_buy_cost -= cost_of_assets_sold
            self._total_buy_amount -= amount
            if self._total_buy_amount < 1e-9:
                self._total_buy_amount = 0.0
                self._total_buy_cost = 0.0
            self._update_average_buy_price()  # 更新快取

            if self.verbose:
                print(f"成功平倉 {amount} 單位 {price}，實現損益: {pnl:.2f}，現金變動: {net_cash_change:.2f}")
            return True
        else:
            if self.verbose:
                print(f"持倉不足，無法賣出 {amount} 單位。當前持倉: {self.current_position:.2f}")
            return False

    def execute_short_sell_order(self, amount: float, price: float, trading_cost_rate: float = 0.0) -> bool:
        """
        執行做空操作（開空倉）。
        """
        if amount <= 0 or price <= 0:
            if self.verbose:
                print("做空數量和價格必須為正值。")
            return False

        total_revenue = amount * price
        margin_required = total_revenue / self.leverage
        fee = total_revenue * trading_cost_rate
        total_cash_deduction = margin_required + fee

        if self.current_cash >= total_cash_deduction:
            if self.margin_ratio > 0:
                future_position = self.current_position - amount
                required_margin_for_position = abs(future_position * price) * self.margin_ratio
                available_margin = self.current_cash - total_cash_deduction
                if available_margin < required_margin_for_position:
                    if self.verbose:
                        print(f"保證金不足，無法做空 {amount} 單位。所需保證金: {required_margin_for_position:.2f}，可用保證金: {available_margin:.2f}")
                    return False
            
            self.current_cash -= total_cash_deduction
            self.current_position -= amount
            self._total_short_amount += amount
            self._total_short_revenue += total_revenue
            self._update_average_short_price()  # 更新快取
            if self.verbose:
                print(f"成功開空倉 {amount} 單位 {price}，支付保證金及費用: {total_cash_deduction:.2f}")
            return True
        else:
            if self.verbose:
                print(f"資金不足，無法做空 {amount} 單位。所需資金: {total_cash_deduction:.2f}，可用資金: {self.current_cash:.2f}")
            return False

    def _calculate_unrealized_pnl(self, current_price: float) -> float:
        """
        計算當前持倉的未實現損益。
        """
        if self.current_position > 0:
            avg_buy_price = self._get_average_buy_price()
            if avg_buy_price > 0:
                return (current_price - avg_buy_price) * self.current_position
        elif self.current_position < 0:
            avg_short_price = self._get_average_short_price()
            if avg_short_price > 0:
                return (avg_short_price - current_price) * abs(self.current_position)
        return 0.0

    def execute_cover_short_order(self, amount: float, price: float, trading_cost_rate: float = 0.0) -> bool:
        """
        執行回補空頭操作（平空倉）。
        """
        if amount <= 0 or price <= 0:
            if self.verbose:
                print("回補數量和價格必須為正值。")
            return False

        if self.current_position < 0 and abs(self.current_position) >= amount:
            # 1. 計算原始賣出收入
            avg_short_price = self._get_average_short_price()
            if avg_short_price == 0:
                if self.verbose:
                    print("錯誤：找不到平均做空價格，無法計算損益。")
                return False
            original_revenue = avg_short_price * amount

            # 2. 計算初始保證金
            initial_margin_for_covered_short = original_revenue / self.leverage

            # 3. 計算已實現損益 (Realized PnL)
            cover_cost = amount * price
            pnl = original_revenue - cover_cost
            self.realized_pnl += pnl

            # 4. 計算總的現金變動 (返還的保證金 + 已實現損益 - 交易費用)
            cover_fee = cover_cost * trading_cost_rate
            net_cash_change = initial_margin_for_covered_short + pnl - cover_fee
            self.current_cash += net_cash_change

            # 5. 更新持倉和平均成本
            self.current_position += amount
            self._total_short_revenue -= original_revenue
            self._total_short_amount -= amount
            if self._total_short_amount < 1e-9:
                self._total_short_amount = 0.0
                self._total_short_revenue = 0.0
            self._update_average_short_price()  # 更新快取

            if self.verbose:
                print(f"成功平空倉 {amount} 單位 {price}，實現損益: {pnl:.2f}，現金變動: {net_cash_change:.2f}")
            return True
        else:
            if self.verbose:
                print(f"空頭持倉不足，無法回補 {amount} 單位。當前空頭持倉: {self.current_position:.2f}")
            return False

    def calculate_portfolio_value(self, current_price: float) -> float:
        """
        計算當前投資組合的總價值（即淨值 Equity）。
        對於槓桿交易，淨值 = 初始現金 + 已實現損益 + 未實現損益。
        """
        if current_price < 0:
            raise ValueError("當前價格不能為負值。")
        
        unrealized_pnl = self._calculate_unrealized_pnl(current_price)
        return self.initial_cash + self.realized_pnl + unrealized_pnl

    def get_current_account_state(self, current_price: float) -> dict:
        """
        獲取當前帳戶狀態。
        """
        unrealized_pnl = self._calculate_unrealized_pnl(current_price)
        current_portfolio_value = self.calculate_portfolio_value(current_price)
        
        return {
            "cash": self.current_cash,
            "position": self.current_position,
            "portfolio_value": current_portfolio_value,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "total_pnl": self.realized_pnl + unrealized_pnl,
            "leverage": self.leverage,
            "margin_ratio": self.margin_ratio,
            "required_margin": self._calculate_margin_requirements(current_price),
            "is_bankrupt": self.is_bankrupt(current_price)
        }

    def _get_average_buy_price(self) -> float:
        """
        從快取獲取平均買入價格。
        """
        return self._average_buy_price

    def _get_average_short_price(self) -> float:
        """
        從快取獲取平均做空價格。
        """
        return self._average_short_price

    def _update_average_buy_price(self):
        """
        計算並更新平均買入價格的快取。
        """
        if self._total_buy_amount > 0:
            self._average_buy_price = self._total_buy_cost / self._total_buy_amount
        else:
            self._average_buy_price = 0.0

    def _update_average_short_price(self):
        """
        計算並更新平均做空價格的快取。
        """
        if self._total_short_amount > 0:
            self._average_short_price = self._total_short_revenue / self._total_short_amount
        else:
            self._average_short_price = 0.0

# 範例使用
if __name__ == "__main__":
    print("--- 無槓桿帳戶範例 ---")
    account = AccountManager(initial_cash=10000.0, verbose=True)
    print(f"初始帳戶狀態: {account.get_current_account_state(current_price=0)}")
    print(f"初始投資組合價值: {account.calculate_portfolio_value(current_price=0)}")

    # 買入操作
    account.execute_buy_order(amount=0.5, price=20000.0, trading_cost_rate=0.0005)
    print(f"買入後帳戶狀態: {account.get_current_account_state(current_price=20000.0)}")
    print(f"買入後投資組合價值: {account.calculate_portfolio_value(current_price=20000.0)}")

    # 嘗試資金不足的買入
    account.execute_buy_order(amount=1.0, price=30000.0, trading_cost_rate=0.0005)
    print(f"嘗試資金不足買入後帳戶狀態: {account.get_current_account_state(current_price=30000.0)}")

    # 賣出操作
    account.execute_sell_order(amount=0.2, price=21000.0, trading_cost_rate=0.0005)
    print(f"賣出後帳戶狀態: {account.get_current_account_state(current_price=21000.0)}")
    print(f"賣出後投資組合價值: {account.calculate_portfolio_value(current_price=21000.0)}")

    # 嘗試持倉不足的賣出
    account.execute_sell_order(amount=1.0, price=22000.0, trading_cost_rate=0.0005)
    print(f"嘗試持倉不足賣出後帳戶狀態: {account.get_current_account_state(current_price=22000.0)}")

    # 做空操作
    account.execute_short_sell_order(amount=0.3, price=19000.0, trading_cost_rate=0.0005)
    print(f"做空後帳戶狀態: {account.get_current_account_state(current_price=19000.0)}")
    print(f"做空後投資組合價值: {account.calculate_portfolio_value(current_price=19000.0)}")

    # 嘗試做空數量或價格無效
    account.execute_short_sell_order(amount=-0.1, price=19000.0, trading_cost_rate=0.0005)
    print(f"嘗試無效做空後帳戶狀態: {account.get_current_account_state(current_price=19000.0)}")

    # 回補空頭操作
    account.execute_cover_short_order(amount=0.1, price=18500.0, trading_cost_rate=0.0005)
    print(f"回補空頭後帳戶狀態: {account.get_current_account_state(current_price=18500.0)}")
    print(f"回補空頭後投資組合價值: {account.calculate_portfolio_value(current_price=18500.0)}")

    # 嘗試資金不足的回補
    account.execute_cover_short_order(amount=0.5, price=100000.0, trading_cost_rate=0.0005)
    print(f"嘗試資金不足回補後帳戶狀態: {account.get_current_account_state(current_price=100000.0)}")

    # 嘗試空頭持倉不足的回補
    account.execute_cover_short_order(amount=0.5, price=18000.0, trading_cost_rate=0.0005)
    print(f"嘗試空頭持倉不足回補後帳戶狀態: {account.get_current_account_state(current_price=18000.0)}")

    print("\n--- 槓桿帳戶範例 (2倍槓桿, 10% 保證金) ---")
    leveraged_account = AccountManager(initial_cash=10000.0, leverage=2.0, margin_ratio=0.1, verbose=True)
    print(f"初始槓桿帳戶狀態: {leveraged_account.get_current_account_state(current_price=0)}")
    print(f"初始槓桿投資組合價值: {leveraged_account.calculate_portfolio_value(current_price=0)}")

    # 槓桿買入操作
    leveraged_account.execute_buy_order(amount=1.0, price=10000.0, trading_cost_rate=0.0005) # 實際價值 10000, 槓桿後成本 5000
    print(f"槓桿買入後帳戶狀態: {leveraged_account.get_current_account_state(current_price=10000.0)}")
    print(f"槓桿買入後投資組合價值: {leveraged_account.calculate_portfolio_value(current_price=10000.0)}")
    print(f"所需保證金: {leveraged_account._calculate_margin_requirements(current_price=10000.0):.2f}")
    leveraged_account._check_margin_call(current_price=10000.0)

    # 嘗試觸發保證金不足的買入
    leveraged_account.execute_buy_order(amount=1.0, price=10000.0, trading_cost_rate=0.0005)
    print(f"嘗試保證金不足買入後帳戶狀態: {leveraged_account.get_current_account_state(current_price=10000.0)}")

    # 槓桿做空操作
    leveraged_account.execute_short_sell_order(amount=0.5, price=12000.0, trading_cost_rate=0.0005)
    print(f"槓桿做空後帳戶狀態: {leveraged_account.get_current_account_state(current_price=12000.0)}")
    print(f"槓桿做空後投資組合價值: {leveraged_account.calculate_portfolio_value(current_price=12000.0)}")
    print(f"所需保證金: {leveraged_account._calculate_margin_requirements(current_price=12000.0):.2f}")
    leveraged_account._check_margin_call(current_price=12000.0)

    # 槓桿回補空頭操作
    leveraged_account.execute_cover_short_order(amount=0.2, price=11000.0, trading_cost_rate=0.0005)
    print(f"槓桿回補空頭後帳戶狀態: {leveraged_account.get_current_account_state(current_price=11000.0)}")
    print(f"槓桿回補空頭後投資組合價值: {leveraged_account.calculate_portfolio_value(current_price=11000.0)}")
    print(f"所需保證金: {leveraged_account._calculate_margin_requirements(current_price=11000.0):.2f}")
    leveraged_account._check_margin_call(current_price=11000.0)
