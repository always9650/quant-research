"""Backward-compat shim.

Real implementation moved to modules/feedback/. 此檔僅為兼容舊 import 路徑：
  from modules.expert_feedback import RiskAdjustedFeedback, make_expert_feedback, ...
"""

from modules.feedback import (
    ExpertFeedbackBase,
    ExpertFeedback,
    RiskAdjustedFeedback,
    RiskAdjustedSortinoFeedback,
    CombinedFeedback,
    CombinedSortinoFeedback,
    CombinedV2Feedback,
    make_expert_feedback,
)

__all__ = [
    "ExpertFeedbackBase",
    "ExpertFeedback",
    "RiskAdjustedFeedback",
    "RiskAdjustedSortinoFeedback",
    "CombinedFeedback",
    "CombinedSortinoFeedback",
    "CombinedV2Feedback",
    "make_expert_feedback",
]
