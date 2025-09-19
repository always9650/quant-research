from dataclasses import dataclass
from typing import Union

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
    leverage: float = 1.0 # 新增槓桿參數
    margin_ratio: float = 0.0 # 新增保證金比率參數 (0.0 表示不啟用保證金)
    verbose: bool = False # 新增 verbose 參數

    def __post_init__(self):
        """
        初始化後設定初始現金。
        """
        if self.initial_cash < 0:
            raise ValueError("初始現金不能為負值。")
        if self.leverage < 1.0:
            raise ValueError("槓桿倍數不能小於 1.0。")
        if not (0.0 <= self.margin_ratio <= 1.0):
            raise ValueError("保證金比率必須在 0.0 到 1.0 之間。")
        self.current_cash = self.initial_cash

    def _calculate_margin_requirements(self, current_price: float) -> float:
        """
        計算當前持倉所需的保證金。
        """
        if self.margin_ratio > 0 and self.current_position != 0:
            # 假設保證金是基於當前持倉的市值計算
            return abs(self.current_position * current_price) * self.margin_ratio
        return 0.0

    def _check_margin_call(self, current_price: float) -> bool:
        """
        檢查是否達到強制平倉條件。
        """
        if self.margin_ratio > 0 and self.current_position != 0:
            current_portfolio_value = self.calculate_portfolio_value(current_price)
            required_margin = self._calculate_margin_requirements(current_price)
            
            # 如果投資組合價值低於所需保證金，則觸發強制平倉
            if current_portfolio_value < required_margin:
                if self.verbose:
                    print(f"觸發強制平倉！投資組合價值: {current_portfolio_value:.2f}，所需保證金: {required_margin:.2f}")
                return True
        return False

    def execute_buy_order(self, amount: float, price: float, trading_cost_rate: float = 0.0) -> bool:
        """
        執行買入操作。

        Args:
            amount (float): 買入的數量。
            price (float): 買入的價格。
            trading_cost_rate (float): 交易成本率，例如佣金。

        Returns:
            bool: 如果買入成功則返回 True，否則返回 False (資金不足)。
        """
        if amount <= 0 or price <= 0:
            if self.verbose:
                print("買入數量和價格必須為正值。")
            return False

        total_cost = amount * price
        cost_with_fees = total_cost * (1 + trading_cost_rate)

        # 考慮槓桿
        effective_cost = total_cost / self.leverage
        cost_with_fees_and_leverage = effective_cost * (1 + trading_cost_rate)

        if self.current_cash >= cost_with_fees_and_leverage:
            # 檢查保證金要求
            if self.margin_ratio > 0:
                # 模擬買入後的持倉
                future_position = self.current_position + amount
                # 計算買入後的保證金需求
                required_margin = abs(future_position * price) * self.margin_ratio
                # 可用保證金 = 當前現金 - 買入成本 (含費用)
                available_margin = self.current_cash - cost_with_fees_and_leverage

                if available_margin < required_margin:
                    if self.verbose:
                        print(f"保證金不足，無法買入 {amount} 單位。所需保證金: {required_margin:.2f}，可用保證金: {available_margin:.2f}")
                    return False

            self.current_cash -= cost_with_fees_and_leverage
            self.current_position += amount
            if self.verbose:
                print(f"成功買入 {amount} 單位 {price}，總成本 (含費用): {cost_with_fees_and_leverage:.2f}")
            return True
        else:
            if self.verbose:
                print(f"資金不足，無法買入 {amount} 單位。所需資金: {cost_with_fees_and_leverage:.2f}，可用資金: {self.current_cash:.2f}")
            return False

    def execute_sell_order(self, amount: float, price: float, trading_cost_rate: float = 0.0) -> bool:
        """
        執行賣出操作。

        Args:
            amount (float): 賣出的數量。
            price (float): 賣出的價格。
            trading_cost_rate (float): 交易成本率，例如佣金。

        Returns:
            bool: 如果賣出成功則返回 True，否則返回 False (持倉不足)。
        """
        if amount <= 0 or price <= 0:
            if self.verbose:
                print("賣出數量和價格必須為正值。")
            return False

        if self.current_position >= amount:
            total_revenue = amount * price
            revenue_after_fees = total_revenue * (1 - trading_cost_rate)
            self.current_cash += revenue_after_fees
            self.current_position -= amount
            if self.verbose:
                print(f"成功賣出 {amount} 單位 {price}，總收益 (扣除費用): {revenue_after_fees:.2f}")
            return True
        else:
            if self.verbose:
                print(f"持倉不足，無法賣出 {amount} 單位。當前持倉: {self.current_position:.2f}")
            return False

    def execute_short_sell_order(self, amount: float, price: float, trading_cost_rate: float = 0.0) -> bool:
        """
        執行做空操作。

        Args:
            amount (float): 做空的數量。
            price (float): 做空的價格。
            trading_cost_rate (float): 交易成本率，例如佣金。

        Returns:
            bool: 如果做空成功則返回 True，否則返回 False (數量或價格無效)。
        """
        if amount <= 0 or price <= 0:
            if self.verbose:
                print("做空數量和價格必須為正值。")
            return False

        # 做空會增加現金，並使持倉變為負值
        total_revenue = amount * price
        revenue_after_fees = total_revenue * (1 - trading_cost_rate) # 做空收益應扣除費用

        # 考慮槓桿
        effective_revenue = total_revenue / self.leverage
        revenue_after_fees_and_leverage = effective_revenue * (1 - trading_cost_rate)

        # 檢查保證金要求
        if self.margin_ratio > 0:
            # 模擬做空後的持倉
            future_position = self.current_position - amount
            # 計算做空後的保證金需求
            required_margin = abs(future_position * price) * self.margin_ratio
            # 可用保證金 = 當前現金 + 做空收益 (扣除費用)
            available_margin = self.current_cash + revenue_after_fees_and_leverage

            if available_margin < required_margin:
                if self.verbose:
                    print(f"保證金不足，無法做空 {amount} 單位。所需保證金: {required_margin:.2f}，可用保證金: {available_margin:.2f}")
                return False

        self.current_cash += revenue_after_fees_and_leverage
        self.current_position -= amount # 持倉變為負值 (負數表示空頭)
        if self.verbose:
            print(f"成功做空 {amount} 單位 {price}，總收益 (扣除費用): {revenue_after_fees_and_leverage:.2f}")
        return True

    def execute_cover_short_order(self, amount: float, price: float, trading_cost_rate: float = 0.0) -> bool:
        """
        執行回補空頭操作。

        Args:
            amount (float): 回補的數量。
            price (float): 回補的價格。
            trading_cost_rate (float): 交易成本率，例如佣金。

        Returns:
            bool: 如果回補成功則返回 True，否則返回 False (資金不足或空頭持倉不足)。
        """
        if amount <= 0 or price <= 0:
            if self.verbose:
                print("回補數量和價格必須為正值。")
            return False

        # 確保有足夠的空頭持倉來回補
        if self.current_position < 0 and abs(self.current_position) >= amount:
            total_cost = amount * price
            cost_with_fees = total_cost * (1 + trading_cost_rate) # 回補成本應增加費用
            
            if self.current_cash >= cost_with_fees: # 確保有足夠現金回補
                self.current_cash -= cost_with_fees
                self.current_position += amount # 負值持倉減少，趨近於零或變為正值
                if self.verbose:
                    print(f"成功回補空頭 {amount} 單位 {price}，總成本 (含費用): {cost_with_fees:.2f}")
                return True
            else:
                if self.verbose:
                    print(f"資金不足，無法回補空頭 {amount} 單位。所需資金: {cost_with_fees:.2f}，可用資金: {self.current_cash:.2f}")
                return False
        
        else:
            if self.verbose:
                print(f"空頭持倉不足，無法回補 {amount} 單位。當前空頭持倉: {self.current_position:.2f}")
            return False

    def calculate_portfolio_value(self, current_price: float) -> float:
        """
        計算當前投資組合的總價值。

        Args:
            current_price (float): 當前資產的市場價格。

        Returns:
            float: 投資組合的總價值 (現金 + 持倉價值)。
        """
        if current_price < 0:
            raise ValueError("當前價格不能為負值。")
        
        # 槓桿交易下，投資組合價值應考慮持倉的實際價值，而非僅現金加持倉價值
        # 這裡假設 current_position * current_price 是持倉的市值
        # 總價值 = 現金 + 持倉市值
        return self.current_cash + (self.current_position * current_price)

    def get_current_account_state(self) -> dict:
        """
        獲取當前帳戶狀態。

        Returns:
            dict: 包含現金、持倉和標的符號的字典。
        """
        return {
            "cash": self.current_cash,
            "position": self.current_position,
        }

# 範例使用
if __name__ == "__main__":
    print("--- 無槓桿帳戶範例 ---")
    account = AccountManager(initial_cash=10000.0, verbose=True)
    print(f"初始帳戶狀態: {account.get_current_account_state()}")
    print(f"初始投資組合價值: {account.calculate_portfolio_value(current_price=0)}")

    # 買入操作
    account.execute_buy_order(amount=0.5, price=20000.0, trading_cost_rate=0.0005)
    print(f"買入後帳戶狀態: {account.get_current_account_state()}")
    print(f"買入後投資組合價值: {account.calculate_portfolio_value(current_price=20000.0)}")

    # 嘗試資金不足的買入
    account.execute_buy_order(amount=1.0, price=30000.0, trading_cost_rate=0.0005)
    print(f"嘗試資金不足買入後帳戶狀態: {account.get_current_account_state()}")

    # 賣出操作
    account.execute_sell_order(amount=0.2, price=21000.0, trading_cost_rate=0.0005)
    print(f"賣出後帳戶狀態: {account.get_current_account_state()}")
    print(f"賣出後投資組合價值: {account.calculate_portfolio_value(current_price=21000.0)}")

    # 嘗試持倉不足的賣出
    account.execute_sell_order(amount=1.0, price=22000.0, trading_cost_rate=0.0005)
    print(f"嘗試持倉不足賣出後帳戶狀態: {account.get_current_account_state()}")

    # 做空操作
    account.execute_short_sell_order(amount=0.3, price=19000.0, trading_cost_rate=0.0005)
    print(f"做空後帳戶狀態: {account.get_current_account_state()}")
    print(f"做空後投資組合價值: {account.calculate_portfolio_value(current_price=19000.0)}")

    # 嘗試做空數量或價格無效
    account.execute_short_sell_order(amount=-0.1, price=19000.0, trading_cost_rate=0.0005)
    print(f"嘗試無效做空後帳戶狀態: {account.get_current_account_state()}")

    # 回補空頭操作
    account.execute_cover_short_order(amount=0.1, price=18500.0, trading_cost_rate=0.0005)
    print(f"回補空頭後帳戶狀態: {account.get_current_account_state()}")
    print(f"回補空頭後投資組合價值: {account.calculate_portfolio_value(current_price=18500.0)}")

    # 嘗試資金不足的回補
    account.execute_cover_short_order(amount=0.5, price=100000.0, trading_cost_rate=0.0005)
    print(f"嘗試資金不足回補後帳戶狀態: {account.get_current_account_state()}")

    # 嘗試空頭持倉不足的回補
    account.execute_cover_short_order(amount=0.5, price=18000.0, trading_cost_rate=0.0005)
    print(f"嘗試空頭持倉不足回補後帳戶狀態: {account.get_current_account_state()}")

    print("\n--- 槓桿帳戶範例 (2倍槓桿, 10% 保證金) ---")
    leveraged_account = AccountManager(initial_cash=10000.0, leverage=2.0, margin_ratio=0.1, verbose=True)
    print(f"初始槓桿帳戶狀態: {leveraged_account.get_current_account_state()}")
    print(f"初始槓桿投資組合價值: {leveraged_account.calculate_portfolio_value(current_price=0)}")

    # 槓桿買入操作
    leveraged_account.execute_buy_order(amount=1.0, price=10000.0, trading_cost_rate=0.0005) # 實際價值 10000, 槓桿後成本 5000
    print(f"槓桿買入後帳戶狀態: {leveraged_account.get_current_account_state()}")
    print(f"槓桿買入後投資組合價值: {leveraged_account.calculate_portfolio_value(current_price=10000.0)}")
    print(f"所需保證金: {leveraged_account._calculate_margin_requirements(current_price=10000.0):.2f}")
    leveraged_account._check_margin_call(current_price=10000.0)

    # 嘗試觸發保證金不足的買入
    leveraged_account.execute_buy_order(amount=1.0, price=10000.0, trading_cost_rate=0.0005)
    print(f"嘗試保證金不足買入後帳戶狀態: {leveraged_account.get_current_account_state()}")

    # 槓桿做空操作
    leveraged_account.execute_short_sell_order(amount=0.5, price=12000.0, trading_cost_rate=0.0005)
    print(f"槓桿做空後帳戶狀態: {leveraged_account.get_current_account_state()}")
    print(f"槓桿做空後投資組合價值: {leveraged_account.calculate_portfolio_value(current_price=12000.0)}")
    print(f"所需保證金: {leveraged_account._calculate_margin_requirements(current_price=12000.0):.2f}")
    leveraged_account._check_margin_call(current_price=12000.0)

    # 槓桿回補空頭操作
    leveraged_account.execute_cover_short_order(amount=0.2, price=11000.0, trading_cost_rate=0.0005)
    print(f"槓桿回補空頭後帳戶狀態: {leveraged_account.get_current_account_state()}")
    print(f"槓桿回補空頭後投資組合價值: {leveraged_account.calculate_portfolio_value(current_price=11000.0)}")
    print(f"所需保證金: {leveraged_account._calculate_margin_requirements(current_price=11000.0):.2f}")
    leveraged_account._check_margin_call(current_price=11000.0)
