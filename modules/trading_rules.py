from datetime import datetime
from typing import Optional
from modules.params import Hyperparameters


class TradingRules:
    def __init__(self, hyperparameters: Hyperparameters):
        self.hyperparameters = hyperparameters
        self.allow_day_trading = hyperparameters.allow_day_trading
        self.funding_rate_window_minutes = hyperparameters.funding_rate_window_minutes

        if hyperparameters.settlement_times:
            self.funding_rate_settlement_times = [
                datetime.strptime(t, "%H:%M").time()
                for t in hyperparameters.settlement_times
            ]
        else:
            self.funding_rate_settlement_times = None

    def is_day_trading_allowed(self) -> bool:
        return self.allow_day_trading

    def should_terminate_episode(self, broker, current_price: float) -> bool:
        """劇集終止條件：帳戶破產。"""
        return broker.is_bankrupt(current_price)

    def is_trade_allowed(
        self,
        trade_type: str,
        _current_datetime: datetime,
        _entry_datetime: Optional[datetime] = None,
    ) -> bool:
        """第二道防線：執行層守衛，返回 False 代表程式碼有 bug。

        trade_type: 'buy' | 'sell' | 'day_trade' | 'overnight_trade'
        """
        if trade_type == 'overnight_trade':
            # 單節收盤市場（台股）+ 當沖模式 → 隔夜持倉不可能發生，視為 bug
            is_single_session_daytrading = (
                self.allow_day_trading
                and self.funding_rate_settlement_times
                and len(self.funding_rate_settlement_times) == 1
            )
            if is_single_session_daytrading:
                return False

        return True


# 範例使用
if __name__ == "__main__":
    from modules.params import Hyperparameters

    hp_daytrading = Hyperparameters(allow_day_trading=True, settlement_times=["13:30"])
    hp_swing = Hyperparameters(allow_day_trading=False, settlement_times=["13:30"])
    hp_longterm = Hyperparameters(allow_day_trading=False, settlement_times=[])
    hp_btcusdt = Hyperparameters(allow_day_trading=True, settlement_times=["00:00", "08:00", "16:00"])

    profiles = [
        ("tw_stock_daytrading", hp_daytrading),
        ("tw_stock_swing",      hp_swing),
        ("tw_stock",            hp_longterm),
        ("btcusdt",             hp_btcusdt),
    ]

    current_dt = datetime(2024, 1, 11, 9, 0, 0)
    entry_dt   = datetime(2024, 1, 10, 10, 0, 0)

    print("--- overnight_trade 允許性驗證 ---")
    for name, hp in profiles:
        rules = TradingRules(hp)
        allowed = rules.is_trade_allowed("overnight_trade", current_dt, entry_dt)
        print(f"  {name:<25} overnight allowed = {allowed}")

    # 預期：
    #   tw_stock_daytrading  → False（單節當沖，隔夜 = bug）
    #   tw_stock_swing       → True（允許過夜，Rule C 由 action_masks 處理）
    #   tw_stock             → True（長線，無限制）
    #   btcusdt              → True（3 節，24/7 市場）
