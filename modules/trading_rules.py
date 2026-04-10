from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional
from modules.params import Hyperparameters
from modules.account import AccountManager

class TradingRules:
    def __init__(self, hyperparameters: Hyperparameters):
        self.hyperparameters = hyperparameters
        self.allow_day_trading = hyperparameters.allow_day_trading
        self.allow_overnight_trading = hyperparameters.allow_overnight_trading
        self.manage_funding_rate = hyperparameters.allow_funding_rate
        self.funding_rate_window_minutes = hyperparameters.funding_rate_window_minutes

        if hyperparameters.settlement_times:
            self.funding_rate_settlement_times = [datetime.strptime(t, "%H:%M").time() for t in hyperparameters.settlement_times]
        else:
            self.funding_rate_settlement_times = None

        self.__post_init__()

    def __post_init__(self):
        if self.manage_funding_rate and (self.funding_rate_settlement_times is None or not self.funding_rate_settlement_times):
            raise ValueError("如果啟用資金費率管理，必須指定資金費率結算時間列表。")

    def is_day_trading_allowed(self) -> bool:
        return self.allow_day_trading

    def is_overnight_trading_allowed(self) -> bool:
        return self.allow_overnight_trading

    def should_reduce_position_for_funding_rate(self, current_datetime: datetime) -> bool:
        if not self.manage_funding_rate or not self.funding_rate_settlement_times:
            return False

        window_seconds = self.funding_rate_window_minutes * 60
        for settlement_time in self.funding_rate_settlement_times:
            settlement_dt = current_datetime.replace(hour=settlement_time.hour, minute=settlement_time.minute, second=0, microsecond=0)
            if settlement_dt <= current_datetime:
                settlement_dt += timedelta(days=1)
            time_to_settlement = settlement_dt - current_datetime
            if 0 < time_to_settlement.total_seconds() <= window_seconds:
                print(f"接近資金費率結算時間 ({settlement_time})，建議降低持倉。")
                return True
        return False

    def should_terminate_episode(self, broker, current_price: float) -> bool:
        """劇集終止條件：帳戶破產。"""
        return broker.is_bankrupt(current_price)

    def get_forbidden_actions(
        self,
        current_dt: datetime,
        entry_dt: Optional[datetime],
        position: float,
        buy_idx: int,
        sell_idx: int,
        hold_idx: int,
        trading_direction: str,
    ) -> set:
        """回傳當前 step 下應被 mask 的 action indices。

        三條規則（優先順序：A > B > C）：
          A. 接近結算/收盤視窗 — 日線不觸發，分鐘線觸發
          B. 禁止當沖          — 同日平倉被封鎖（日線幾乎不觸發）
          C. 禁止隔夜          — 跨日後 mask hold，強迫模型選平倉（日線主力規則）
        """
        near_settlement = (
            self.manage_funding_rate
            and self.should_reduce_position_for_funding_rate(current_dt)
        )
        has_position        = position != 0
        same_day            = entry_dt is not None and current_dt.date() == entry_dt.date()
        different_day       = entry_dt is not None and current_dt.date() != entry_dt.date()
        closing_action      = (sell_idx if position > 0 else buy_idx) if has_position else None
        same_direction_open = (buy_idx if position > 0 else sell_idx) if has_position else None

        # ── 規則 A：接近結算/收盤視窗（最高優先，提前 return）───────
        # 日線：current_dt ≈ 00:00，距 settlement >> window → 不觸發
        # 分鐘線：接近 settlement_times 時觸發
        if near_settlement:
            if not has_position:
                # 無倉 → 禁止所有開倉方向（防止來不及在結算前平倉）
                no_new_open = {buy_idx}
                if trading_direction == 'long_short':
                    no_new_open.add(sell_idx)
                return no_new_open
            if self.allow_overnight_trading:
                # 有倉 + 允許隔夜 → 禁止同方向加碼即可
                return {same_direction_open}
            # 有倉 + 禁止隔夜 → 強制平倉（mask hold + mask 同方向加碼）
            must_close = {hold_idx}
            if trading_direction == 'long_short':
                must_close.add(same_direction_open)
            return must_close

        forbidden = set()

        # ── 規則 B：禁止當沖 → 同日平倉被 mask ──────────────────────
        # 日線：每 step 換日，same_day 幾乎不觸發
        # 分鐘線：同一天內開倉後，平倉動作被封鎖
        if not self.allow_day_trading and has_position and same_day:
            forbidden.add(closing_action)

        # ── 規則 C：禁止隔夜 → 跨日後 mask hold 強制平倉 ────────────
        # 日線：每 step 換日 → different_day=True → 次 step 強制平倉
        # 分鐘線：跨日後補充保護
        if not self.allow_overnight_trading and has_position and different_day:
            forbidden.add(hold_idx)
            if trading_direction == 'long_short':
                forbidden.add(same_direction_open)

        return forbidden

    def is_trade_allowed(self, trade_type: str, current_datetime: datetime, entry_datetime: Optional[datetime] = None) -> bool:
        if trade_type == 'day_trade':
            if not self.allow_day_trading:
                print("不允許當日沖銷。")
                return False
            if entry_datetime and current_datetime.date() != entry_datetime.date():
                print("當日沖銷必須在同一交易日內平倉。")
                return False
        elif trade_type == 'overnight_trade':
            if not self.allow_overnight_trading:
                print("不允許隔日沖銷。")
                return False
        
        if self.manage_funding_rate and self.should_reduce_position_for_funding_rate(current_datetime):
            if trade_type in ['buy', 'sell']:
                print(f"接近資金費率結算時間，限制新的開倉操作 ({trade_type})。")
                return False

        return True

# 範例使用
if __name__ == "__main__":
    from modules.params import Hyperparameters
    from modules.account import AccountManager
    from modules.broker import Broker
    import pandas as pd

    hp_day_trading = Hyperparameters(allow_day_trading=True, allow_overnight_trading=False)
    hp_funding = Hyperparameters(allow_funding_rate=True, settlement_times=['16:00', '00:00'])
    hp_swing_trading = Hyperparameters(allow_day_trading=False, allow_overnight_trading=True)

    print("--- 測試當日沖銷規則 ---")
    day_trading_rules = TradingRules(hyperparameters=hp_day_trading)
    print(f"允許當日沖銷: {day_trading_rules.is_day_trading_allowed()}")
    print(f"允許隔日沖銷: {day_trading_rules.is_overnight_trading_allowed()}")

    current_time_dt = datetime(2023, 1, 10, 10, 0, 0)
    entry_time_dt = datetime(2023, 1, 10, 9, 0, 0)
    print(f"當日沖銷 (同日): {day_trading_rules.is_trade_allowed('day_trade', current_time_dt, entry_time_dt)}")

    next_day_time_dt = datetime(2023, 1, 11, 9, 0, 0)
    print(f"當日沖銷 (隔日): {day_trading_rules.is_trade_allowed('day_trade', next_day_time_dt, entry_time_dt)}")

    print("\n--- 測試資金費率管理 ---")
    funding_rules = TradingRules(hyperparameters=hp_funding)

    current_time_normal = datetime(2023, 1, 10, 14, 0, 0)
    print(f"正常時間是否應降低持倉: {funding_rules.should_reduce_position_for_funding_rate(current_time_normal)}")
    print(f"正常時間是否允許買入: {funding_rules.is_trade_allowed('buy', current_time_normal)}")

    current_time_near_settlement = datetime(2023, 1, 10, 15, 30, 0)
    print(f"接近結算時間是否應降低持倉: {funding_rules.should_reduce_position_for_funding_rate(current_time_near_settlement)}")
    print(f"接近結算時間是否允許買入: {funding_rules.is_trade_allowed('buy', current_time_near_settlement)}")

    current_time_after_settlement = datetime(2023, 1, 10, 16, 30, 0)
    print(f"結算時間後是否應降低持倉: {funding_rules.should_reduce_position_for_funding_rate(current_time_after_settlement)}")
    print(f"結算時間後是否允許買入: {funding_rules.is_trade_allowed('buy', current_time_after_settlement)}")

    current_time_near_midnight_settlement = datetime(2023, 1, 10, 23, 30, 0)
    print(f"接近午夜結算時間是否應降低持倉: {funding_rules.should_reduce_position_for_funding_rate(current_time_near_midnight_settlement)}")
    print(f"接近午夜結算時間是否允許買入: {funding_rules.is_trade_allowed('buy', current_time_near_midnight_settlement)}")

    print("\n--- 測試隔日沖銷 ---")
    swing_trading_rules = TradingRules(hyperparameters=hp_swing_trading)
    print(f"允許隔日沖銷: {swing_trading_rules.is_overnight_trading_allowed()}")
    print(f"隔日沖銷 (隔日): {swing_trading_rules.is_trade_allowed('overnight_trade', next_day_time_dt, entry_time_dt)}")

    print("\n--- 測試終止劇集 ---")
    mock_account = AccountManager(initial_cash=10000, leverage=1, margin_ratio=0.1)
    mock_broker = Broker(
        account=mock_account,
        trading_rules=swing_trading_rules,
        hyperparameters=hp_swing_trading,
        datetime_series=pd.Series([], dtype='datetime64[ns]'),
        Sell=0, Buy=1, Hold=2, Fail=0, Success=1,
    )
    mock_price = 100.0
    print(f"帳戶是否破產 (初始): {mock_broker.is_bankrupt(mock_price)}")
    print(f"是否應終止劇集 (初始): {swing_trading_rules.should_terminate_episode(mock_broker, mock_price)}")

    # 模擬帳戶破產
    mock_account.cash = -100.0
    print(f"帳戶是否破產 (現金為負): {mock_broker.is_bankrupt(mock_price)}")
    print(f"是否應終止劇集 (現金為負): {swing_trading_rules.should_terminate_episode(mock_broker, mock_price)}")
