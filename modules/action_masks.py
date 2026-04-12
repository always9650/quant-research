"""action_masks.py

ActionMasks class：封裝固定設定，每 step 只需傳入動態參數。
零依賴：僅使用 Python 標準庫（datetime, timedelta, typing）。

三條規則（優先順序：A > B > C）：
  A. 接近資金費率結算視窗 — 靜默遮蔽，不觸發任何 print
  B. 禁止當沖              — 同日平倉被封鎖
  C. 禁止隔夜              — 跨日後 mask hold，強迫模型選平倉
"""

from datetime import datetime, timedelta
from typing import List, Optional, Set


def _is_near_settlement(
    current_dt: datetime,
    settlement_times: List,
    window_minutes: int,
) -> bool:
    """判斷 current_dt 是否落在任一結算時間的 window_minutes 分鐘緩衝期內。"""
    window_seconds = window_minutes * 60
    for settlement_time in settlement_times:
        settlement_dt = current_dt.replace(
            hour=settlement_time.hour,
            minute=settlement_time.minute,
            second=0,
            microsecond=0,
        )
        if settlement_dt <= current_dt:
            settlement_dt += timedelta(days=1)
        time_to_settlement = (settlement_dt - current_dt).total_seconds()
        if 0 < time_to_settlement <= window_seconds:
            return True
    return False


def _is_one_minute_before_settlement(
    current_dt: datetime,
    settlement_times: List,
) -> bool:
    """判斷 current_dt 是否落在任一結算時間的最後 1 分鐘內（T-1min）。"""
    return _is_near_settlement(current_dt, settlement_times, window_minutes=1)


class ActionMasks:
    """封裝 action masking 邏輯，固定參數於 __init__ 儲存，避免每 step 重複傳入。

    固定參數（env / rules 設定，不隨 step 變動）：
        buy_idx, sell_idx, hold_idx, trading_direction
        manage_funding_rate, funding_rate_settlement_times,
        funding_rate_window_minutes, allow_day_trading, allow_overnight_trading

    動態參數（每 step 傳入 get_forbidden_actions）：
        current_dt, entry_dt, position
    """

    def __init__(
        self,
        buy_idx: int,
        sell_idx: int,
        hold_idx: int,
        trading_direction: str,
        manage_funding_rate: bool = False,
        funding_rate_settlement_times: Optional[List] = None,
        funding_rate_window_minutes: int = 15,
        allow_day_trading: bool = True,
        allow_overnight_trading: bool = True,
    ):
        self.buy_idx = buy_idx
        self.sell_idx = sell_idx
        self.hold_idx = hold_idx
        self.trading_direction = trading_direction
        self.manage_funding_rate = manage_funding_rate
        self.funding_rate_settlement_times = funding_rate_settlement_times
        self.funding_rate_window_minutes = funding_rate_window_minutes
        self.allow_day_trading = allow_day_trading
        self.allow_overnight_trading = allow_overnight_trading

    def get_forbidden_actions(
        self,
        current_dt: datetime,
        entry_dt: Optional[datetime],
        position: float,
    ) -> Set[int]:
        """回傳當前 step 下應被 mask 的 action indices（Set[int]）。

        純計算，無任何 print 或副作用。
        """
        has_position = position != 0
        same_day = entry_dt is not None and current_dt.date() == entry_dt.date()
        different_day = entry_dt is not None and current_dt.date() != entry_dt.date()
        closing_action = (self.sell_idx if position > 0 else self.buy_idx) if has_position else None
        same_direction_open = (self.buy_idx if position > 0 else self.sell_idx) if has_position else None
        is_long_short = self.trading_direction == "long_short"

        # ── Rule A：接近結算視窗（最高優先，提前 return）──────────────────────
        if self.manage_funding_rate and self.funding_rate_settlement_times:
            near_settlement = _is_near_settlement(
                current_dt,
                self.funding_rate_settlement_times,
                self.funding_rate_window_minutes,
            )
            if near_settlement:
                if not has_position:
                    # 無倉 → 禁止所有開倉（防止來不及在結算前平倉）
                    no_new_open = {self.buy_idx}
                    if is_long_short:
                        no_new_open.add(self.sell_idx)
                    return no_new_open

                at_last_minute = _is_one_minute_before_settlement(
                    current_dt, self.funding_rate_settlement_times
                )
                if at_last_minute:
                    # T-1min 有倉 → 強制平倉（mask hold + mask 同方向加碼）
                    return {self.hold_idx, same_direction_open}
                else:
                    # Window 期間（T-Nmin 到 T-2min）有倉 → 禁止加碼，允許 hold + 平倉
                    return {same_direction_open}

        forbidden: Set[int] = set()

        # ── Rule B：禁止當沖 → 同日平倉被 mask ───────────────────────────────
        if not self.allow_day_trading and has_position and same_day:
            forbidden.add(closing_action)

        # ── Rule C：禁止隔夜 → 跨日後 mask hold 強制平倉 ─────────────────────
        if not self.allow_overnight_trading and has_position and different_day:
            forbidden.add(self.hold_idx)
            if is_long_short:
                forbidden.add(same_direction_open)

        return forbidden


# ── 單元測試（執行：uv run python modules/action_masks.py）────────────────────
if __name__ == "__main__":
    from datetime import time as dtime

    settlement_times = [dtime(16, 0), dtime(0, 0)]
    BUY, SELL, HOLD = 1, 0, 2

    def make_masks(**kwargs) -> ActionMasks:
        defaults = dict(
            buy_idx=BUY, sell_idx=SELL, hold_idx=HOLD,
            trading_direction="long_short",
            manage_funding_rate=True,
            funding_rate_settlement_times=settlement_times,
            funding_rate_window_minutes=15,
            allow_day_trading=True,
            allow_overnight_trading=True,
        )
        defaults.update(kwargs)
        return ActionMasks(**defaults)

    def run_test(label: str, masks: ActionMasks, expected: Set[int], **call_kwargs) -> None:
        result = masks.get_forbidden_actions(**call_kwargs)
        status = "PASS" if result == expected else "FAIL"
        print(f"[{status}] {label}")
        if result != expected:
            print(f"       expected={expected}, got={result}")

    m = make_masks()

    # T-1min，有多倉 → forbidden = {hold, buy}
    run_test(
        "T-1min, long position → force close (hold+buy masked)",
        m, expected={HOLD, BUY},
        current_dt=datetime(2024, 1, 10, 15, 59, 30),
        entry_dt=datetime(2024, 1, 10, 10, 0),
        position=1.0,
    )

    # T-1min，無倉 → forbidden = {buy, sell}
    run_test(
        "T-1min, no position → no open (buy+sell masked)",
        m, expected={BUY, SELL},
        current_dt=datetime(2024, 1, 10, 15, 59, 30),
        entry_dt=None,
        position=0.0,
    )

    # Window 期間（T-15min），有多倉 → forbidden = {buy} only
    run_test(
        "Window (T-15min), long position → no add (buy masked)",
        m, expected={BUY},
        current_dt=datetime(2024, 1, 10, 15, 45, 30),
        entry_dt=datetime(2024, 1, 10, 10, 0),
        position=1.0,
    )

    # Window 期間（T-15min），有空倉 → forbidden = {sell} only
    run_test(
        "Window (T-15min), short position → no add (sell masked)",
        m, expected={SELL},
        current_dt=datetime(2024, 1, 10, 15, 45, 30),
        entry_dt=datetime(2024, 1, 10, 10, 0),
        position=-1.0,
    )

    # 正常時間，有倉 → forbidden = {}
    run_test(
        "Normal time, long position → no mask",
        m, expected=set(),
        current_dt=datetime(2024, 1, 10, 14, 0, 0),
        entry_dt=datetime(2024, 1, 10, 10, 0),
        position=1.0,
    )

    print("\nAll tests done.")
