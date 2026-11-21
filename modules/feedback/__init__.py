"""modules/feedback — reward shaping 子套件。

公開 API：
  ExpertFeedbackBase             # 抽象介面
  ExpertFeedback                 # K 線型態 + 技術指標規則
  RiskAdjustedFeedback           # Sharpe-based 風險調整
  RiskAdjustedSortinoFeedback    # Sortino-based 風險調整
  CombinedFeedback               # kline + Sharpe
  CombinedSortinoFeedback        # kline + Sortino
  CombinedV2Feedback             # RSI shaping + Sortino 四桶式
  make_expert_feedback(hp)       # factory，依 hp.feedback_type 派發
"""

from modules.params import Hyperparameters
from modules.feedback.base import ExpertFeedbackBase
from modules.feedback.kline import ExpertFeedback
from modules.feedback.risk_adjusted import RiskAdjustedFeedback
from modules.feedback.risk_adjusted_sortino import RiskAdjustedSortinoFeedback
from modules.feedback.combined import CombinedFeedback, CombinedSortinoFeedback
from modules.feedback.combined_v2 import CombinedV2Feedback
from modules.feedback.raw_pnl import RawPnlFeedback
from modules.feedback.raw_pnl_trade import RawPnlTradeFeedback
from modules.feedback.raw_pnl_dense import RawPnlDenseFeedback


_FEEDBACK_REGISTRY = {
    'kline': ExpertFeedback,
    'risk_adjusted': RiskAdjustedFeedback,
    'combined': CombinedFeedback,
    'risk_adjusted_sortino': RiskAdjustedSortinoFeedback,
    'combined_sortino': CombinedSortinoFeedback,
    'combined_v2': CombinedV2Feedback,
    'raw_pnl': RawPnlFeedback,  # MCTS Oracle Phase 2：V* aux 啟用時的 base reward（無 shaping）
    'raw_pnl_trade': RawPnlTradeFeedback,  # Stage 2 §9-5：trade-level 結算 + 選配 σ̂ 位勢 shaping
    'raw_pnl_dense': RawPnlDenseFeedback,  # Stage 3 §D：逐 bar Δlog(PV)，無 shaping
}


def make_expert_feedback(hp: Hyperparameters) -> ExpertFeedbackBase:
    """根據 hp.feedback.feedback_type 建立對應 reward 模組。

    支援的 feedback_type：
      kline | risk_adjusted | combined | risk_adjusted_sortino
      | combined_sortino | combined_v2 | raw_pnl | raw_pnl_trade | raw_pnl_dense

    未知值 raise ValueError（舊版靜默退回 kline，拼錯名稱就會訓練錯的 reward）。
    """
    feedback_type = getattr(hp, 'feedback_type', 'kline')
    cls = _FEEDBACK_REGISTRY.get(feedback_type)
    if cls is None:
        supported = ", ".join(sorted(_FEEDBACK_REGISTRY))
        raise ValueError(f"未知的 feedback_type {feedback_type!r}；支援：{supported}")
    return cls(hp)


# 會讀 hp.expert_reward_weight_* 的類型：kline 本身，以及內含一個 kline ExpertFeedback 的 combined 系列
# （modules/feedback/combined.py 的 _BaseCombined）。tune 只在這些類型下搜尋那六個權重。
KLINE_WEIGHT_FEEDBACK_TYPES = frozenset({'kline', 'combined', 'combined_sortino'})


__all__ = [
    "ExpertFeedbackBase",
    "ExpertFeedback",
    "RiskAdjustedFeedback",
    "RiskAdjustedSortinoFeedback",
    "CombinedFeedback",
    "CombinedSortinoFeedback",
    "CombinedV2Feedback",
    "RawPnlFeedback",
    "RawPnlTradeFeedback",
    "RawPnlDenseFeedback",
    "make_expert_feedback",
    "KLINE_WEIGHT_FEEDBACK_TYPES",
]
