"""risk_adjusted_sortino.py

Sortino Ratio 版的風險調整 reward shaping。

與 RiskAdjustedFeedback 結構對稱：
  - 共用 _BaseRiskAdjusted 90% 邏輯（period boundary、tanh return、drawdown）
  - 僅 _metric() 改為 mean / downside_std
  - 權重欄位讀取 hp.risk_*_sortino_weight 系列（與 sharpe 系列獨立）
  - 額外：hold-streak EMA reward（一階線性記憶，r1=hp.risk_hold_decay）

設計動機：
  Sharpe 用整體 std 懲罰所有波動，包含上行；Sortino 僅對下行波動敏感，
  在策略已有 stop-loss / drawdown_penalty 機制時能更精準地獎勵「穩健獲利」。

hold-streak EMA：
  原本 ret_reward = tanh((PV[t]-PV[t-1])/PV[t-1]/scale) 只看相鄰兩步，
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

    def calculate_reward(
        self,
        current_state,
        action: int,
        account_info: Dict[str, Any],
        previous_state=None,
        previous_previous_state=None,
    ) -> tuple:
        portfolio_history = list(account_info.get('portfolio_history', []))
        current_value = account_info.get('cash', 0.0) + account_info.get('total_pnl', 0.0)

        if portfolio_history:
            self._portfolio_history = portfolio_history
        elif current_value > 0:
            self._portfolio_history.append(current_value)

        if len(self._portfolio_history) < 2:
            return 0.0, {'risk_return': 0.0, 'risk_drawdown': 0.0}

        prev_pv = self._portfolio_history[-2]
        curr_pv = self._portfolio_history[-1]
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

        # tanh-normalized unrealized PnL（持倉期間每步累積；僅 gate_on_close 路徑會設 _entry_pv）
        if self._entry_pv is not None and self._entry_pv > 0:
            raw_unrealized = (curr_pv - self._entry_pv) / self._entry_pv
            drawdown_reward = float(np.tanh(raw_unrealized / self._risk_return_scale))
        else:
            drawdown_reward = 0.0

        reward = self.w1 * ret_reward + self.w2 * drawdown_reward
        detail = {
            'risk_return': float(self.w1 * ret_reward),
            'risk_drawdown': float(self.w2 * drawdown_reward),
            'lock_in_hit_count': float(self._lock_in_hit_count),
            'complete_trade_count': float(self._complete_trade_count),
        }

        if self._w_daily != 0.0 or self._w_weekly != 0.0 or self._w_monthly != 0.0:
            current_dt = account_info.get('current_dt')
            extra, extra_detail = self._handle_period_boundary(curr_pv, current_dt)
            if prev_pv != 0:
                self._step_returns_today.append((curr_pv - prev_pv) / prev_pv)
            reward += extra
            detail.update(extra_detail)

        return float(reward), detail
