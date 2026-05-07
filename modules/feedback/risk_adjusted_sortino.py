"""risk_adjusted_sortino.py

Sortino Ratio 版的風險調整 reward shaping。

與 RiskAdjustedFeedback 結構對稱：
  - 共用 _BaseRiskAdjusted 90% 邏輯（period boundary、tanh return、drawdown）
  - 僅 _metric() 改為 mean / downside_std
  - 權重欄位讀取 hp.risk_*_sortino_weight 系列（與 sharpe 系列獨立）

設計動機：
  Sharpe 用整體 std 懲罰所有波動，包含上行；Sortino 僅對下行波動敏感，
  在策略已有 stop-loss / drawdown_penalty 機制時能更精準地獎勵「穩健獲利」。
"""

from typing import List

import numpy as np

from modules.params import Hyperparameters
from modules.feedback.risk_adjusted import _BaseRiskAdjusted


class RiskAdjustedSortinoFeedback(_BaseRiskAdjusted):
    """
    基於 Sortino Ratio 的風險調整 reward shaping。
    reward = w1 * per_step_return + w2 * unrealized_pnl
            + daily_sortino_reward + weekly_sortino_reward + monthly_sortino_reward

    週期性 Sortino 以 mean / downside_std 計算（downside = returns[returns < 0]）。
    三個 weight 預設皆為 0.0（停用）。
    """

    _METRIC_NAME = "sortino"

    def _load_weights(self, hp: Hyperparameters) -> None:
        self.w1 = getattr(hp, 'risk_sortino_weight', 1.0)
        self._w_daily: float = getattr(hp, 'risk_daily_sortino_weight', 0.0)
        self._w_weekly: float = getattr(hp, 'risk_weekly_sortino_weight', 0.0)
        self._w_monthly: float = getattr(hp, 'risk_monthly_sortino_weight', 0.0)
        self._min_periods: int = getattr(hp, 'risk_sortino_min_periods', 5)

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
