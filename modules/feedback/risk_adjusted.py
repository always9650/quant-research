"""risk_adjusted.py

風險調整型 reward shaping 共用基類 + Sharpe 變體。

reward 公式：
  reward = w1 * tanh(per_step_return / scale)
        + w2 * tanh(unrealized_pnl / scale)
        + (optional) periodic metric reward (daily / weekly / monthly)

子類僅需 override：
  _metric(returns) -> float           # mean / std (Sharpe) 或 mean / downside_std (Sortino)
  _load_weights(hp) -> None           # 從 hp 載入 w1 / w_daily / w_weekly / w_monthly / min_periods

非馬可夫 unrealized PnL 透過將 [position_flag, unrealized_pnl_pct] 加入 obs 解決。
"""

from typing import Any, Dict, List, Optional

import numpy as np

from modules.params import Hyperparameters
from modules.feedback.base import ExpertFeedbackBase


class _BaseRiskAdjusted(ExpertFeedbackBase):
    """共用：portfolio history、period boundary、tanh return、drawdown。

    子類 override _metric() 與 _load_weights()。
    """

    _METRIC_NAME: str = "metric"  # 子類覆寫 (e.g. "sharpe" / "sortino")，用於 detail key

    def __init__(self, hyperparameters: Hyperparameters):
        self.hp = hyperparameters
        self.w2 = getattr(hyperparameters, 'risk_drawdown_weight', 0.5)
        self._gate_on_close: bool = getattr(hyperparameters, 'enable_risk_reward_only_on_close', False)
        self._risk_return_scale: float = getattr(hyperparameters, 'risk_return_scale', 0.05)

        self._load_weights(hyperparameters)

        self._portfolio_history: List[float] = []
        self._entry_pv: Optional[float] = None

        self._step_returns_today: List[float] = []
        self._daily_returns_this_week: List[float] = []
        self._daily_returns_this_month: List[float] = []
        self._last_date = None
        self._last_week: Optional[tuple] = None
        self._last_month: Optional[tuple] = None
        self._day_start_pv: Optional[float] = None

    # ── 子類必須 override ──────────────────────────────────────────────────────

    def _metric(self, returns: List[float]) -> float:
        """從 return 序列計算指標值。"""
        raise NotImplementedError

    def _load_weights(self, hp: Hyperparameters) -> None:
        """設定 self.w1 / self._w_daily / self._w_weekly / self._w_monthly / self._min_periods。"""
        raise NotImplementedError

    # ── 子類可 override 的 hook ────────────────────────────────────────────────

    def _compute_ret_reward(self, prev_pv: float, curr_pv: float, account_info: Dict[str, Any]) -> float:
        """計算 per-step / per-trade 的 return reward。

        預設實作：gate_on_close 時於平倉計 realized return，否則計每步 return。
        負責設定與清空 self._entry_pv（供後續 drawdown_reward 讀取）。
        子類可 override 以注入額外記憶（如 hold-streak EMA、lock-in bonus）。
        """
        if self._gate_on_close:
            prev_position = account_info.get('previous_position', 0.0)
            curr_position = account_info.get('current_position', 0.0)
            is_complete_trade = account_info.get('is_complete_trade', False)

            if prev_position == 0 and curr_position != 0:
                self._entry_pv = curr_pv

            if is_complete_trade:
                if self._entry_pv is not None and self._entry_pv != 0:
                    raw_return = (curr_pv - self._entry_pv) / self._entry_pv
                else:
                    raw_return = (curr_pv - prev_pv) / prev_pv if prev_pv != 0 else 0.0
                ret_reward = float(np.tanh(raw_return / self._risk_return_scale))
                self._entry_pv = None
                # target-state 翻轉（平倉+反向開倉同 step）：curr 仍有倉 → 立即記新倉進場基準
                if prev_position * curr_position < 0:
                    self._entry_pv = curr_pv
            else:
                ret_reward = 0.0
        else:
            raw_return = (curr_pv - prev_pv) / prev_pv if prev_pv != 0 else 0.0
            ret_reward = float(np.tanh(raw_return / self._risk_return_scale))
        return ret_reward

    def _extra_detail(self) -> Dict[str, float]:
        """子類可 override 以加入額外的 detail key（如計數器）。預設無。"""
        return {}

    # ── 共用邏輯 ───────────────────────────────────────────────────────────────

    def reset(self):
        self._portfolio_history = []
        self._entry_pv = None

        self._step_returns_today = []
        self._daily_returns_this_week = []
        self._daily_returns_this_month = []
        self._last_date = None
        self._last_week = None
        self._last_month = None
        self._day_start_pv = None

    def _handle_period_boundary(self, curr_pv: float, current_dt) -> tuple:
        """偵測日/週/月邊界，計算對應指標，返回 (extra_reward, detail_dict)。"""
        if current_dt is None or not hasattr(current_dt, 'date'):
            return 0.0, {}

        current_date = current_dt.date()
        iso = current_dt.isocalendar()
        current_week = (int(iso[0]), int(iso[1]))
        current_month = (current_dt.year, current_dt.month)

        if self._last_date is None:
            self._last_date = current_date
            self._last_week = current_week
            self._last_month = current_month
            self._day_start_pv = curr_pv
            return 0.0, {}

        extra_reward = 0.0
        detail: Dict[str, float] = {}

        is_new_day = (current_date != self._last_date)
        if is_new_day:
            daily_r = self._w_daily * self._metric(self._step_returns_today)
            if daily_r != 0.0:
                extra_reward += daily_r
                detail[f'periodic_daily_{self._METRIC_NAME}'] = daily_r

            day_return = (
                (curr_pv - self._day_start_pv) / self._day_start_pv
                if self._day_start_pv and self._day_start_pv != 0 else 0.0
            )
            self._daily_returns_this_week.append(day_return)
            self._daily_returns_this_month.append(day_return)

            self._step_returns_today = []
            self._day_start_pv = curr_pv
            self._last_date = current_date

        if current_week != self._last_week:
            weekly_r = self._w_weekly * self._metric(self._daily_returns_this_week)
            if weekly_r != 0.0:
                extra_reward += weekly_r
                detail[f'periodic_weekly_{self._METRIC_NAME}'] = weekly_r
            self._daily_returns_this_week = []
            self._last_week = current_week

        if current_month != self._last_month:
            monthly_r = self._w_monthly * self._metric(self._daily_returns_this_month)
            if monthly_r != 0.0:
                extra_reward += monthly_r
                detail[f'periodic_monthly_{self._METRIC_NAME}'] = monthly_r
            self._daily_returns_this_month = []
            self._last_month = current_month

        return extra_reward, detail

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

        ret_reward = self._compute_ret_reward(prev_pv, curr_pv, account_info)

        # tanh-normalized unrealized PnL（持倉期間每步累積）
        if self._entry_pv is not None and self._entry_pv > 0:
            raw_unrealized = (curr_pv - self._entry_pv) / self._entry_pv
            drawdown_reward = float(np.tanh(raw_unrealized / self._risk_return_scale))
        else:
            drawdown_reward = 0.0

        reward = self.w1 * ret_reward + self.w2 * drawdown_reward
        detail = {
            'risk_return': float(self.w1 * ret_reward),
            'risk_drawdown': float(self.w2 * drawdown_reward),
        }
        detail.update(self._extra_detail())

        # 週期性指標獎勵：先偵測邊界（用前一日資料計算），再累積本 step return
        if self._w_daily != 0.0 or self._w_weekly != 0.0 or self._w_monthly != 0.0:
            current_dt = account_info.get('current_dt')
            extra, extra_detail = self._handle_period_boundary(curr_pv, current_dt)
            if prev_pv != 0:
                self._step_returns_today.append((curr_pv - prev_pv) / prev_pv)
            reward += extra
            detail.update(extra_detail)

        return float(reward), detail


# ══════════════════════════════════════════════════════════════════════════════
# RiskAdjustedFeedback (Sharpe)
# ══════════════════════════════════════════════════════════════════════════════

class RiskAdjustedFeedback(_BaseRiskAdjusted):
    """
    基於 Sharpe Ratio 的風險調整 reward shaping。
    reward = w1 * per_step_return + w2 * unrealized_pnl
            + daily_sharpe_reward + weekly_sharpe_reward + monthly_sharpe_reward

    週期性 Sharpe 以 mean / std 計算（無年化）。三個 weight 預設皆為 0.0（停用）。
    """

    _METRIC_NAME = "sharpe"

    def _load_weights(self, hp: Hyperparameters) -> None:
        self.w1 = getattr(hp, 'risk_sharpe_weight', 0.5)
        self._w_daily: float = getattr(hp, 'risk_daily_sharpe_weight', 0.0)
        self._w_weekly: float = getattr(hp, 'risk_weekly_sharpe_weight', 0.0)
        self._w_monthly: float = getattr(hp, 'risk_monthly_sharpe_weight', 0.0)
        self._min_periods: int = getattr(hp, 'risk_sharpe_min_periods', 5)

    def _metric(self, returns: List[float]) -> float:
        if len(returns) < self._min_periods:
            return 0.0
        arr = np.array(returns, dtype=float)
        std = float(np.std(arr))
        if std < 1e-8:
            return 0.0
        return float(np.mean(arr) / std)
