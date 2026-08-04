"""action_masks.py

ActionMasks class：封裝固定設定，每 step 只需傳入動態參數。
零依賴：僅使用 Python 標準庫（datetime, timedelta, typing）。

兩條規則（優先順序：A > C）：
  A. 接近結算視窗（settlement_times 非空 AND allow_day_trading=True）
     — 無倉禁開；有倉禁加碼；T-1min 強制平倉
  C. 跨日強制平倉（settlement_times 非空 AND allow_day_trading=False AND 跨日有倉）
     — mask hold + 同方向加碼，迫使模型選平倉
"""

from datetime import datetime, timedelta
from typing import List, Optional, Set

# ── target-state 語義的 target indices（與 dp_solver {0,1,2} 編碼一致）──────────
TARGET_SHORT = 0
TARGET_FLAT = 1
TARGET_LONG = 2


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


def _is_before_settlement_close(
    current_dt: datetime,
    settlement_times: List,
    window_minutes: int = 1,
) -> bool:
    """判斷 current_dt 是否落在任一結算時間的最後 window_minutes 分鐘內（強制平倉視窗，預設 T-1min）。"""
    return _is_near_settlement(current_dt, settlement_times, window_minutes=window_minutes)


class ActionMasks:
    """封裝 action masking 邏輯，固定參數於 __init__ 儲存，避免每 step 重複傳入。

    固定參數（env / rules 設定，不隨 step 變動）：
        buy_idx, sell_idx, hold_idx, trading_direction
        funding_rate_settlement_times, funding_rate_window_minutes, allow_day_trading

    動態參數（每 step 傳入 get_forbidden_actions）：
        current_dt, entry_dt, position

    規則觸發邏輯（以 settlement_times + allow_day_trading 組合判斷）：
        settlement_times 空     → 無規則（tw_stock 長線）
        settlement_times 非空 AND allow_day_trading=True  → Rule A（當沖/crypto）
        settlement_times 非空 AND allow_day_trading=False → Rule C（波段，跨日後觸發）
    """

    def __init__(
        self,
        buy_idx: int,
        sell_idx: int,
        hold_idx: int,
        trading_direction: str,
        funding_rate_settlement_times: Optional[List] = None,
        funding_rate_window_minutes: int = 15,
        allow_day_trading: bool = True,
        min_holding_period: int = 0,
        force_close_window_minutes: int = 1,
    ):
        self.buy_idx = buy_idx
        self.sell_idx = sell_idx
        self.hold_idx = hold_idx
        self.trading_direction = trading_direction
        self.funding_rate_settlement_times = funding_rate_settlement_times
        self.funding_rate_window_minutes = funding_rate_window_minutes
        self.allow_day_trading = allow_day_trading
        self.min_holding_period = min_holding_period
        self.force_close_window_minutes = force_close_window_minutes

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

        # ── Rule A：接近結算視窗（當沖/crypto，最高優先，提前 return）────────────
        if self.funding_rate_settlement_times and self.allow_day_trading:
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

                at_last_minute = _is_before_settlement_close(
                    current_dt, self.funding_rate_settlement_times,
                    window_minutes=self.force_close_window_minutes,
                )
                if at_last_minute:
                    # T-1min 有倉 → 強制平倉（mask hold + mask 同方向加碼）
                    return {self.hold_idx, same_direction_open}
                else:
                    # Window 期間（T-Nmin 到 T-2min）有倉 → 禁止加碼，允許 hold + 平倉
                    return {same_direction_open}

        forbidden: Set[int] = set()

        # ── Rule C：跨日強制平倉（波段，跨日後第一個 step）──────────────────────
        if self.funding_rate_settlement_times and not self.allow_day_trading and has_position and different_day:
            forbidden.add(self.hold_idx)
            if is_long_short:
                forbidden.add(same_direction_open)

        # ── Rule D：min_holding_period cooldown（bug_001 T08 / H-B3）─────────
        # 開倉後 N 步內 mask 平倉動作。1MIN k線下 N 等於分鐘數。
        # 預設 min_holding_period=0 不觸發。
        if self.min_holding_period > 0 and has_position and entry_dt is not None and closing_action is not None:
            held_minutes = (current_dt - entry_dt).total_seconds() / 60.0
            if held_minutes < self.min_holding_period:
                forbidden.add(closing_action)

        return forbidden

    # ── target-state 語義（reward_dist v2；hp.network.target_state_actions=True 時使用）──
    #
    # 倉位類 mask（「不可連續 buy」等）整組消失：重複選同 target = 合法且零成本 hold。
    # 僅剩結算窗規則（Rule A 語境）與 Rule C 跨日強平的 target 版：
    #   平時                       → 三個 target 全開
    #   結算窗內、position == 0    → 禁開倉：只留 TARGET_FLAT
    #   結算窗內、position != 0    → 禁翻倉/反向：只留 {當前 target, TARGET_FLAT}
    #   T-1min                     → 強制平倉：只留 TARGET_FLAT
    #   Rule C 跨日有倉            → 強制平倉：只留 TARGET_FLAT
    # trading_direction='long' → 永久 mask TARGET_SHORT（供 tw 系列 / long-only 對照）。

    def get_forbidden_targets(
        self,
        current_dt: datetime,
        entry_dt: Optional[datetime],
        position: float,
    ) -> Set[int]:
        """target-state 語義下應被 mask 的 target indices（{0:SHORT,1:FLAT,2:LONG}）。"""
        forbidden: Set[int] = set()
        if self.trading_direction != "long_short":
            forbidden.add(TARGET_SHORT)

        has_position = position != 0
        current_target = TARGET_LONG if position > 0 else TARGET_SHORT
        different_day = entry_dt is not None and current_dt.date() != entry_dt.date()

        # ── Rule A（target 版）：接近結算視窗 ─────────────────────────────────
        if self.funding_rate_settlement_times and self.allow_day_trading:
            near_settlement = _is_near_settlement(
                current_dt,
                self.funding_rate_settlement_times,
                self.funding_rate_window_minutes,
            )
            if near_settlement:
                if not has_position:
                    # 無倉 → 禁開倉：只留 FLAT
                    forbidden |= {TARGET_SHORT, TARGET_LONG}
                else:
                    at_last_minute = _is_before_settlement_close(
                        current_dt, self.funding_rate_settlement_times,
                        window_minutes=self.force_close_window_minutes,
                    )
                    if at_last_minute:
                        # T-1min 有倉 → 強制平倉：只留 FLAT
                        forbidden |= {TARGET_SHORT, TARGET_LONG}
                    else:
                        # Window 期間有倉 → 只留 {當前 target, FLAT}（可續持或平倉）
                        opposite = TARGET_SHORT if position > 0 else TARGET_LONG
                        forbidden.add(opposite)
                return forbidden

        # ── Rule C（target 版）：跨日有倉 → 強制平倉：只留 FLAT ────────────────
        force_flat = (self.funding_rate_settlement_times and not self.allow_day_trading
                      and has_position and different_day)
        if force_flat:
            forbidden |= {TARGET_SHORT, TARGET_LONG}
            return forbidden

        # ── Rule D（target 版）：min_holding_period cooldown，N 步內鎖定當前 target ──
        if self.min_holding_period > 0 and has_position and entry_dt is not None:
            held_minutes = (current_dt - entry_dt).total_seconds() / 60.0
            if held_minutes < self.min_holding_period:
                forbidden |= {TARGET_SHORT, TARGET_FLAT, TARGET_LONG} - {current_target}

        return forbidden


# ── 單元測試（執行：uv run python modules/action_masks.py）────────────────────
if __name__ == "__main__":
    from datetime import time as dtime

    BUY, SELL, HOLD = 1, 0, 2

    def make_masks(**kwargs) -> ActionMasks:
        defaults = dict(
            buy_idx=BUY, sell_idx=SELL, hold_idx=HOLD,
            trading_direction="long_short",
            funding_rate_settlement_times=[dtime(16, 0), dtime(0, 0)],
            funding_rate_window_minutes=15,
            allow_day_trading=True,
        )
        defaults.update(kwargs)
        return ActionMasks(**defaults)

    def run_test(label: str, masks: ActionMasks, expected: Set[int], **call_kwargs) -> None:
        result = masks.get_forbidden_actions(**call_kwargs)
        status = "PASS" if result == expected else "FAIL"
        print(f"[{status}] {label}")
        if result != expected:
            print(f"       expected={expected}, got={result}")

    # ── Rule A 測試（allow_day_trading=True, settlement_times 非空）──────────
    m_daytrading = make_masks()

    run_test(
        "Rule A | T-1min, long position → force close (hold+buy masked)",
        m_daytrading, expected={HOLD, BUY},
        current_dt=datetime(2024, 1, 10, 15, 59, 30),
        entry_dt=datetime(2024, 1, 10, 10, 0),
        position=1.0,
    )

    run_test(
        "Rule A | T-1min, no position → no open (buy+sell masked)",
        m_daytrading, expected={BUY, SELL},
        current_dt=datetime(2024, 1, 10, 15, 59, 30),
        entry_dt=None,
        position=0.0,
    )

    run_test(
        "Rule A | Window (T-15min), long position → no add (buy masked)",
        m_daytrading, expected={BUY},
        current_dt=datetime(2024, 1, 10, 15, 45, 30),
        entry_dt=datetime(2024, 1, 10, 10, 0),
        position=1.0,
    )

    run_test(
        "Rule A | Window (T-15min), short position → no add (sell masked)",
        m_daytrading, expected={SELL},
        current_dt=datetime(2024, 1, 10, 15, 45, 30),
        entry_dt=datetime(2024, 1, 10, 10, 0),
        position=-1.0,
    )

    run_test(
        "Rule A | Normal time, long position → no mask",
        m_daytrading, expected=set(),
        current_dt=datetime(2024, 1, 10, 14, 0, 0),
        entry_dt=datetime(2024, 1, 10, 10, 0),
        position=1.0,
    )

    # ── Rule C 測試（allow_day_trading=False, settlement_times 非空）──────────
    m_swing = make_masks(
        allow_day_trading=False,
        funding_rate_settlement_times=[dtime(13, 30)],
    )

    run_test(
        "Rule C | Different day, long position → force close (hold+buy masked)",
        m_swing, expected={HOLD, BUY},
        current_dt=datetime(2024, 1, 11, 9, 0, 0),
        entry_dt=datetime(2024, 1, 10, 10, 0),
        position=1.0,
    )

    run_test(
        "Rule C | Same day, long position → no mask",
        m_swing, expected=set(),
        current_dt=datetime(2024, 1, 10, 11, 0, 0),
        entry_dt=datetime(2024, 1, 10, 9, 0),
        position=1.0,
    )

    run_test(
        "Rule C | Different day, no position → no mask",
        m_swing, expected=set(),
        current_dt=datetime(2024, 1, 11, 9, 0, 0),
        entry_dt=None,
        position=0.0,
    )

    # ── 無規則測試（settlement_times 空）─────────────────────────────────────
    m_longterm = make_masks(
        allow_day_trading=False,
        funding_rate_settlement_times=[],
    )

    run_test(
        "No rule | settlement_times=[], different day, long position → no mask",
        m_longterm, expected=set(),
        current_dt=datetime(2024, 1, 11, 9, 0, 0),
        entry_dt=datetime(2024, 1, 10, 10, 0),
        position=1.0,
    )

    # ══ target-state 語義測試（reward_dist v2 §3.2 全情境）═══════════════════
    def run_target_test(label: str, masks: ActionMasks, expected: Set[int], **call_kwargs) -> None:
        result = masks.get_forbidden_targets(**call_kwargs)
        status = "PASS" if result == expected else "FAIL"
        print(f"[{status}] {label}")
        if result != expected:
            print(f"       expected={expected}, got={result}")

    # btcusdt 語境：Rule A（settlement 00:00/08:00/16:00，window 15min，T-1min 強平）
    m_ts = make_masks(
        funding_rate_settlement_times=[dtime(0, 0), dtime(8, 0), dtime(16, 0)],
    )

    run_target_test(
        "TS Rule A | 平時, 無倉 → 全開",
        m_ts, expected=set(),
        current_dt=datetime(2024, 1, 10, 14, 0, 0), entry_dt=None, position=0.0,
    )
    run_target_test(
        "TS Rule A | 平時, 多倉 → 全開（重複 LONG=hold, FLAT=平, SHORT=翻轉皆合法）",
        m_ts, expected=set(),
        current_dt=datetime(2024, 1, 10, 14, 0, 0),
        entry_dt=datetime(2024, 1, 10, 10, 0), position=1.0,
    )
    run_target_test(
        "TS Rule A | 結算窗內(T-10min), 無倉 → 禁開倉（只留 FLAT）",
        m_ts, expected={TARGET_SHORT, TARGET_LONG},
        current_dt=datetime(2024, 1, 10, 15, 50, 0), entry_dt=None, position=0.0,
    )
    run_target_test(
        "TS Rule A | 結算窗內(T-10min), 多倉 → 禁翻倉（留 {LONG, FLAT}）",
        m_ts, expected={TARGET_SHORT},
        current_dt=datetime(2024, 1, 10, 15, 50, 0),
        entry_dt=datetime(2024, 1, 10, 10, 0), position=1.0,
    )
    run_target_test(
        "TS Rule A | 結算窗內(T-10min), 空倉 → 禁翻倉（留 {SHORT, FLAT}）",
        m_ts, expected={TARGET_LONG},
        current_dt=datetime(2024, 1, 10, 15, 50, 0),
        entry_dt=datetime(2024, 1, 10, 10, 0), position=-1.0,
    )
    run_target_test(
        "TS Rule A | T-1min, 多倉 → 強制平倉（只留 FLAT）",
        m_ts, expected={TARGET_SHORT, TARGET_LONG},
        current_dt=datetime(2024, 1, 10, 15, 59, 30),
        entry_dt=datetime(2024, 1, 10, 10, 0), position=1.0,
    )
    run_target_test(
        "TS Rule A | T-1min, 空倉 → 強制平倉（只留 FLAT）",
        m_ts, expected={TARGET_SHORT, TARGET_LONG},
        current_dt=datetime(2024, 1, 10, 15, 59, 30),
        entry_dt=datetime(2024, 1, 10, 10, 0), position=-1.0,
    )
    run_target_test(
        "TS Rule A | T-1min, 無倉 → 禁開倉（只留 FLAT）",
        m_ts, expected={TARGET_SHORT, TARGET_LONG},
        current_dt=datetime(2024, 1, 10, 15, 59, 30), entry_dt=None, position=0.0,
    )
    run_target_test(
        "TS Rule A | 跨午夜結算窗(23:50), 多倉 → 禁翻倉",
        m_ts, expected={TARGET_SHORT},
        current_dt=datetime(2024, 1, 10, 23, 50, 0),
        entry_dt=datetime(2024, 1, 10, 20, 0), position=1.0,
    )

    # long-only 分支（tw 系列 / (b′-LO) 對照）：SHORT 永久 mask
    m_ts_lo = make_masks(
        trading_direction="long",
        funding_rate_settlement_times=[dtime(0, 0), dtime(8, 0), dtime(16, 0)],
    )
    run_target_test(
        "TS long-only | 平時, 無倉 → SHORT 永久 mask",
        m_ts_lo, expected={TARGET_SHORT},
        current_dt=datetime(2024, 1, 10, 14, 0, 0), entry_dt=None, position=0.0,
    )
    run_target_test(
        "TS long-only | T-1min, 多倉 → 只留 FLAT",
        m_ts_lo, expected={TARGET_SHORT, TARGET_LONG},
        current_dt=datetime(2024, 1, 10, 15, 59, 30),
        entry_dt=datetime(2024, 1, 10, 10, 0), position=1.0,
    )

    # Rule C target 版（波段：跨日有倉 → 強制平倉）
    m_ts_swing = make_masks(
        allow_day_trading=False,
        funding_rate_settlement_times=[dtime(13, 30)],
    )
    run_target_test(
        "TS Rule C | 跨日, 多倉 → 強制平倉（只留 FLAT）",
        m_ts_swing, expected={TARGET_SHORT, TARGET_LONG},
        current_dt=datetime(2024, 1, 11, 9, 0, 0),
        entry_dt=datetime(2024, 1, 10, 10, 0), position=1.0,
    )
    run_target_test(
        "TS Rule C | 同日, 多倉 → 全開",
        m_ts_swing, expected=set(),
        current_dt=datetime(2024, 1, 10, 11, 0, 0),
        entry_dt=datetime(2024, 1, 10, 9, 0), position=1.0,
    )
    run_target_test(
        "TS Rule C | 跨日, 無倉 → 全開",
        m_ts_swing, expected=set(),
        current_dt=datetime(2024, 1, 11, 9, 0, 0), entry_dt=None, position=0.0,
    )

    # 無規則（tw_stock 長線語境）
    m_ts_none = make_masks(
        allow_day_trading=False,
        funding_rate_settlement_times=[],
    )
    run_target_test(
        "TS no rule | settlement_times=[] → 全開",
        m_ts_none, expected=set(),
        current_dt=datetime(2024, 1, 11, 9, 0, 0),
        entry_dt=datetime(2024, 1, 10, 10, 0), position=1.0,
    )

    print("\nAll tests done.")
