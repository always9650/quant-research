"""base.py

ExpertFeedbackBase — 所有 reward shaping 模組的抽象介面。

子類需實作：
  - calculate_reward(...) -> (total_reward, detail_dict)
  - reset() -> None
"""

from abc import ABC, abstractmethod


class ExpertFeedbackBase(ABC):
    # A4: True 表示 per-step reward 已累積 realized PnL（如 raw_pnl，
    # 每步 = (PV_t-PV_{t-1})/initial → 整段加總 = 累積總報酬）。此類 feedback 下，
    # 終端 bankruptcy penalty 的 proportional_loss 會與已累積的 step reward 雙重計虧損；
    # 由 hp.feedback.fix_terminal_pnl_double_count flag 控制是否在終端扣除 proportional_loss。
    # shaping feedback（combined_v2 / sortino / kline）為 False（per-step 是整形訊號，不累積 raw PnL）。
    reward_accumulates_pnl: bool = False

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
