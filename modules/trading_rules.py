from dataclasses import dataclass
from datetime import datetime, time
from typing import Optional, List

@dataclass
class TradingRules:
    """
    定義並管理量化交易系統的各種交易限制規則。

    此類別包含判斷交易是否符合當日沖銷、隔日沖銷、資金費率管理等規則的方法。
    """
    allow_day_trading: bool = True
    allow_swing_trading: bool = True
    manage_funding_rate: bool = False
    funding_rate_settlement_times: Optional[List[time]] = None # 例如 [time(8, 0), time(16, 0)] 表示多個結算時間

    def __post_init__(self):
        """
        初始化後驗證資金費率管理配置。
        """
        if self.manage_funding_rate and (self.funding_rate_settlement_times is None or not self.funding_rate_settlement_times):
            raise ValueError("如果啟用資金費率管理，必須指定資金費率結算時間列表。")

    def is_day_trading_allowed(self) -> bool:
        """
        檢查是否允許當日沖銷。

        Returns:
            bool: 如果允許當日沖銷則返回 True，否則返回 False。
        """
        return self.allow_day_trading

    def is_swing_trading_allowed(self) -> bool:
        """
        檢查是否允許隔日沖銷。

        Returns:
            bool: 如果允許隔日沖銷則返回 True，否則返回 False。
        """
        return self.allow_swing_trading

    def should_reduce_position_for_funding_rate(self, current_datetime: datetime) -> bool:
        """
        判斷是否應為資金費率管理而降低持倉量。

        Args:
            current_datetime (datetime): 當前時間。

        Returns:
            bool: 如果應降低持倉則返回 True，否則返回 False。
        """
        if not self.manage_funding_rate or not self.funding_rate_settlement_times:
            return False

        for settlement_time in self.funding_rate_settlement_times:
            # 創建一個當天的結算時間點
            settlement_dt = current_datetime.replace(hour=settlement_time.hour, minute=settlement_time.minute, second=0, microsecond=0)

            # 如果當前時間在結算時間前一小時內，則建議降低持倉
            time_to_settlement = settlement_dt - current_datetime
            if time_to_settlement.total_seconds() > 0 and time_to_settlement.total_seconds() <= 3600: # 1小時
                print(f"接近資金費率結算時間 ({settlement_time})，建議降低持倉。")
                return True
        return False

    def is_trade_allowed(self, trade_type: str, current_datetime: datetime, entry_datetime: Optional[datetime] = None) -> bool:
        """
        判斷特定交易類型在當前時間是否被允許。

        Args:
            trade_type (str): 交易類型 ('buy', 'sell', 'long', 'short', 'day_trade', 'swing_trade')。
            current_datetime (datetime): 當前交易時間。
            entry_datetime (Optional[datetime]): 如果是平倉操作，則為開倉時間。

        Returns:
            bool: 如果交易被允許則返回 True，否則返回 False。
        """
        if trade_type == 'day_trade':
            if not self.allow_day_trading:
                print("不允許當日沖銷。")
                return False
            if entry_datetime and current_datetime.date() != entry_datetime.date():
                print("當日沖銷必須在同一交易日內平倉。")
                return False
        elif trade_type == 'swing_trade':
            if not self.allow_swing_trading:
                print("不允許隔日沖銷。")
                return False
            # 隔日沖銷允許跨日持倉，無需額外檢查
        
        # 資金費率管理檢查 (僅在接近結算時間時影響開倉)
        if self.manage_funding_rate and self.should_reduce_position_for_funding_rate(current_datetime):
            # 在接近資金費率結算時，可以限制新的開倉操作
            if trade_type in ['buy', 'long', 'short']: # 假設買入/做多/做空都是開倉
                print(f"接近資金費率結算時間，限制新的開倉操作 ({trade_type})。")
                return False

        return True

# 範例使用
if __name__ == "__main__":
    # 測試當日沖銷規則
    print("--- 測試當日沖銷規則 ---")
    day_trading_rules = TradingRules(allow_day_trading=True, allow_swing_trading=False)
    print(f"允許當日沖銷: {day_trading_rules.is_day_trading_allowed()}")
    print(f"允許隔日沖銷: {day_trading_rules.is_swing_trading_allowed()}")

    current_time_dt = datetime(2023, 1, 10, 10, 0, 0)
    entry_time_dt = datetime(2023, 1, 10, 9, 0, 0)
    print(f"當日沖銷 (同日): {day_trading_rules.is_trade_allowed('day_trade', current_time_dt, entry_time_dt)}")

    next_day_time_dt = datetime(2023, 1, 11, 9, 0, 0)
    print(f"當日沖銷 (隔日): {day_trading_rules.is_trade_allowed('day_trade', next_day_time_dt, entry_time_dt)}")

    # 測試資金費率管理
    print("\n--- 測試資金費率管理 ---")
    # 假設資金費率結算時間為每天 16:00 和 00:00
    funding_rules = TradingRules(manage_funding_rate=True, funding_rate_settlement_times=[time(16, 0), time(0, 0)])

    # 正常時間
    current_time_normal = datetime(2023, 1, 10, 14, 0, 0)
    print(f"正常時間是否應降低持倉: {funding_rules.should_reduce_position_for_funding_rate(current_time_normal)}")
    print(f"正常時間是否允許買入: {funding_rules.is_trade_allowed('buy', current_time_normal)}")

    # 接近結算時間 (15:30)
    current_time_near_settlement = datetime(2023, 1, 10, 15, 30, 0)
    print(f"接近結算時間是否應降低持倉: {funding_rules.should_reduce_position_for_funding_rate(current_time_near_settlement)}")
    print(f"接近結算時間是否允許買入: {funding_rules.is_trade_allowed('buy', current_time_near_settlement)}")

    # 結算時間之後
    current_time_after_settlement = datetime(2023, 1, 10, 16, 30, 0)
    print(f"結算時間後是否應降低持倉: {funding_rules.should_reduce_position_for_funding_rate(current_time_after_settlement)}")
    print(f"結算時間後是否允許買入: {funding_rules.is_trade_allowed('buy', current_time_after_settlement)}")

    # 接近午夜結算時間 (23:30)
    current_time_near_midnight_settlement = datetime(2023, 1, 10, 23, 30, 0)
    print(f"接近午夜結算時間是否應降低持倉: {funding_rules.should_reduce_position_for_funding_rate(current_time_near_midnight_settlement)}")
    print(f"接近午夜結算時間是否允許買入: {funding_rules.is_trade_allowed('buy', current_time_near_midnight_settlement)}")

    # 測試隔日沖銷
    print("\n--- 測試隔日沖銷 ---")
    swing_trading_rules = TradingRules(allow_day_trading=False, allow_swing_trading=True)
    print(f"允許隔日沖銷: {swing_trading_rules.is_swing_trading_allowed()}")
    print(f"隔日沖銷 (隔日): {swing_trading_rules.is_trade_allowed('swing_trade', next_day_time_dt, entry_time_dt)}")
