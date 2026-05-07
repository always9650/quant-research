"""base.py

ExpertFeedbackBase — 所有 reward shaping 模組的抽象介面。

子類需實作：
  - calculate_reward(...) -> (total_reward, detail_dict)
  - reset() -> None
"""

from abc import ABC, abstractmethod


class ExpertFeedbackBase(ABC):
    @abstractmethod
    def calculate_reward(
        self,
        current_state,
        action: int,
        account_info,
        previous_state=None,
        previous_previous_state=None,
    ) -> tuple:
        """返回 (total_reward: float, detail_dict: dict)。"""
        ...

    @abstractmethod
    def reset(self):
        ...
