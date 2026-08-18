"""raw_pnl_dense.py

RawPnlDenseFeedback — Stage 3 Phase 2（PROMPT_stage3 §D）reward 定案：

  r_t = Δlog(PV_t) = log(PV_t / PV_{t-1})

  - 逐 bar mark-to-market：PV 取 account_info['portfolio_history']（env 已於 step 內
    append 當前 PV），未實現損益逐步入 reward；成本於成交步即時入帳（PV 已扣費）。
  - Σ r_t = log(PV_T / PV_0)：episode 級訊號 = 終態 log 報酬，無「累積虧損鎖死 +
    flat penalty 常數化」病理（Stage 2 Addendum 第 5 點的修復對象）。
  - 無 shaping（σ̂ 不入 reward）；與 kline/V* shaping 互斥紅線維持。
  - 設計上搭配 trade.bankruptcy_threshold: 0（破產事件根除）；若仍觸發終端懲罰
    （cash<0 護欄），fix_terminal_pnl_double_count + reward_accumulates_pnl 去重。

flag-gated：feedback_type='raw_pnl_dense' 才生效，預設不啟用。
"""

from typing import List, Optional

import numpy as np

from modules.params import Hyperparameters
from modules.feedback.base import ExpertFeedbackBase


class RawPnlDenseFeedback(ExpertFeedbackBase):
    """逐 bar Δlog(PV) dense reward，無 shaping（Stage 3 §D）。"""

    # Σ Δlog(PV) = log(PV_T/PV_0)：終端 proportional_loss 會與已累積 reward 雙計，
    # 搭配 fix_terminal_pnl_double_count 去重（同 raw_pnl）。
    reward_accumulates_pnl: bool = True

    def __init__(self, hyperparameters: Hyperparameters):
        self.hp = hyperparameters
        self._initial_balance: float = float(
            getattr(hyperparameters, 'initial_balance', 1.0)) or 1.0

    def calculate_reward(
        self,
        current_state,
        action: int,
        account_info,
        previous_state=None,
        previous_previous_state=None,
    ) -> tuple:
        pv: Optional[List[float]] = \
            account_info.get('portfolio_history') if account_info else None
        if not pv:
            return 0.0, {}
        prev = float(pv[-2]) if len(pv) >= 2 else float(
            account_info.get('initial_balance', self._initial_balance))
        cur = float(pv[-1])
        if prev <= 0.0 or cur <= 0.0:
            # PV 非正（理論上 threshold=0 下不應發生）：退化為線性分數變化，避免 log 爆炸
            initial = float(account_info.get('initial_balance', self._initial_balance)) \
                or self._initial_balance
            raw = (cur - prev) / initial
            return float(raw), {"raw_pnl_dense_degenerate": float(raw)}
        raw = float(np.log(cur / prev))
        return raw, {"raw_pnl_dense": raw}

    def reset(self):
        pass
