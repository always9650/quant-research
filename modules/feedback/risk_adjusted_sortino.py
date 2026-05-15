"""risk_adjusted_sortino.py

Sortino Ratio 版的風險調整 reward shaping。

繼承 _BaseRiskAdjusted 並僅 override 差異點：
  - _metric()            → mean / downside_std（取代 Sharpe 的 mean / std）
  - _load_weights()      → 讀取 hp.risk_*_sortino_weight 系列（與 sharpe 系列獨立）
  - _compute_ret_reward()→ 注入 hold-streak EMA + lock-in bonus（見下）
  - _extra_detail()      → 額外輸出 lock_in / complete_trade 計數器

portfolio history、period boundary、drawdown、reward/detail 組裝等 90% 共用
邏輯全部沿用 base.calculate_reward()，本檔不再重寫該方法。

設計動機：
  Sharpe 用整體 std 懲罰所有波動，包含上行；Sortino 僅對下行波動敏感，
  在策略已有 stop-loss / drawdown_penalty 機制時能更精準地獎勵「穩健獲利」。

hold-streak EMA（_compute_ret_reward override）：
  base 的 ret_reward = tanh((PV[t]-PV[t-1])/PV[t-1]/scale) 只看相鄰兩步，
  hold vs sell 在 mark-to-market 下 reward 幾乎相同，policy 無法分辨鎖利與續抱。
  改為對「持倉中且非開倉、非平倉」的 step：
    un_norman(t) = r1·un_norman(t-1) + (1-r1)·per_step_return_norm(t)
    ret_reward   = tanh(un_norman(t))
  進場時重置 un_norman=0；平倉時亦重置，sell-step 仍走原 per-step path 以保留鑑別度。
"""

from typing import Any, Dict, List

import numpy as np

from modules.params import Hyperparameters
from modules.feedback.risk_adjusted import _BaseRiskAdjusted


class RiskAdjustedSortinoFeedback(_BaseRiskAdjusted):
    """
    基於 Sortino Ratio 的風險調整 reward shaping。
    reward = w1 * ret_reward(hold-streak EMA or per-step)
            + w2 * unrealized_pnl
            + daily_sortino_reward + weekly_sortino_reward + monthly_sortino_reward

    週期性 Sortino 以 mean / downside_std 計算（downside = returns[returns < 0]）。
    三個 weight 預設皆為 0.0（停用）。
    """

    _METRIC_NAME = "sortino"

    def __init__(self, hyperparameters: Hyperparameters):
        super().__init__(hyperparameters)
        self._hold_un_norman: float = 0.0
        self._lock_in_hit_count: int = 0
        self._complete_trade_count: int = 0

    def _load_weights(self, hp: Hyperparameters) -> None:
        self.w1 = getattr(hp, 'risk_sortino_weight', 1.0)
        self._w_daily: float = getattr(hp, 'risk_daily_sortino_weight', 0.0)
        self._w_weekly: float = getattr(hp, 'risk_weekly_sortino_weight', 0.0)
        self._w_monthly: float = getattr(hp, 'risk_monthly_sortino_weight', 0.0)
        self._min_periods: int = getattr(hp, 'risk_sortino_min_periods', 5)
        self._hold_decay: float = float(getattr(hp, 'risk_hold_decay', 0.7))
        self._lock_in_bonus: float = float(getattr(hp, 'risk_lock_in_bonus', 0.2))

    def reset(self):
        super().reset()
        self._hold_un_norman = 0.0
        self._lock_in_hit_count = 0
        self._complete_trade_count = 0

    def _metric(self, returns: List[float]) -> float:
        if len(returns) < self._min_periods:
            return 0.0
        arr = np.array(returns, dtype=float)
        mean = float(np.mean(arr))
        downside = arr[arr < 0]
        if len(downside) == 0:
            # 全為非負報酬：無下行風險，視為 0（避免無界正獎勵；與 sharpe std=0 行為對齊）
            return 0.0
        downside_std = float(np.std(downside))
        if downside_std < 1e-8:
            return 0.0
        return mean / downside_std

    def _compute_ret_reward(self, prev_pv: float, curr_pv: float, account_info: Dict[str, Any]) -> float:
        """Sortino 版 ret_reward：gate path 加 lock-in bonus，非 gate path 用 hold-streak EMA。

        負責設定與清空 self._entry_pv（供 base 的 drawdown_reward 讀取）。
        """
        raw_return = (curr_pv - prev_pv) / prev_pv if prev_pv != 0 else 0.0
        per_step_return_norm = raw_return / self._risk_return_scale

        prev_position = account_info.get('previous_position', 0.0)
        curr_position = account_info.get('current_position', 0.0)
        in_hold_streak = (prev_position != 0) and (curr_position != 0)

        if self._gate_on_close:
            is_complete_trade = account_info.get('is_complete_trade', False)
            if prev_position == 0 and curr_position != 0:
                self._entry_pv = curr_pv
            if is_complete_trade:
                if self._entry_pv is not None and self._entry_pv != 0:
                    realized = (curr_pv - self._entry_pv) / self._entry_pv
                else:
                    realized = raw_return
                ret_reward = float(np.tanh(realized / self._risk_return_scale))
                self._complete_trade_count += 1
                if realized > 0:
                    ret_reward += self._lock_in_bonus
                    self._lock_in_hit_count += 1
                self._entry_pv = None
                self._hold_un_norman = 0.0
            else:
                ret_reward = 0.0
        else:
            if in_hold_streak:
                r1 = self._hold_decay
                r2 = 1.0 - r1
                self._hold_un_norman = r1 * self._hold_un_norman + r2 * per_step_return_norm
                ret_reward = float(np.tanh(self._hold_un_norman))
            else:
                # 進場（0→≠0）/ 平倉（≠0→0）/ 無倉 hold（0→0）皆走 per-step path
                self._hold_un_norman = 0.0
                ret_reward = float(np.tanh(per_step_return_norm))
        return ret_reward

    def _extra_detail(self) -> Dict[str, float]:
        return {
            'lock_in_hit_count': float(self._lock_in_hit_count),
            'complete_trade_count': float(self._complete_trade_count),
        }
