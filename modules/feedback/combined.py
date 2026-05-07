"""combined.py

Kline + risk-adjusted 混合 reward shaping。

CombinedFeedback         — kline + RiskAdjustedFeedback (Sharpe)
CombinedSortinoFeedback  — kline + RiskAdjustedSortinoFeedback (Sortino)

混合公式：alpha * kline_reward + (1 - alpha) * risk_reward
"""

from typing import Any, Dict

from modules.params import Hyperparameters
from modules.feedback.base import ExpertFeedbackBase
from modules.feedback.kline import ExpertFeedback
from modules.feedback.risk_adjusted import RiskAdjustedFeedback
from modules.feedback.risk_adjusted_sortino import RiskAdjustedSortinoFeedback


class _BaseCombined(ExpertFeedbackBase):
    """共用 alpha 混合邏輯。子類在 __init__ 內注入 self._risk。"""

    def __init__(self, hyperparameters: Hyperparameters):
        self.alpha = getattr(hyperparameters, 'combined_alpha', 0.5)
        self._kline = ExpertFeedback(hyperparameters)
        self._risk: ExpertFeedbackBase = self._build_risk(hyperparameters)

    def _build_risk(self, hp: Hyperparameters) -> ExpertFeedbackBase:
        raise NotImplementedError

    def reset(self):
        self._kline.reset()
        self._risk.reset()

    def calculate_reward(
        self,
        current_state,
        action: int,
        account_info: Dict[str, Any],
        previous_state=None,
        previous_previous_state=None,
    ) -> tuple:
        kline_r, kline_detail = self._kline.calculate_reward(
            current_state, action, account_info, previous_state, previous_previous_state
        )
        risk_r, risk_detail = self._risk.calculate_reward(
            current_state, action, account_info, previous_state, previous_previous_state
        )
        total = self.alpha * kline_r + (1.0 - self.alpha) * risk_r
        detail = {**kline_detail, **risk_detail, 'combined_total': float(total)}
        return float(total), detail


class CombinedFeedback(_BaseCombined):
    """alpha * kline_reward + (1 - alpha) * RiskAdjustedFeedback (Sharpe)。"""

    def _build_risk(self, hp: Hyperparameters) -> ExpertFeedbackBase:
        return RiskAdjustedFeedback(hp)


class CombinedSortinoFeedback(_BaseCombined):
    """alpha * kline_reward + (1 - alpha) * RiskAdjustedSortinoFeedback (Sortino)。"""

    def _build_risk(self, hp: Hyperparameters) -> ExpertFeedbackBase:
        return RiskAdjustedSortinoFeedback(hp)
