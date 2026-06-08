"""raw_pnl.py

RawPnlFeedback — 純 raw PnL reward，**無任何 shaping**。

MCTS Oracle 子專案 design.md §1.4 紅線 #4：當 V* aux head / shaping 啟用時，
`kline` / `risk_adjusted` 等手工近似 shaping 必須關閉，只留 raw PnL 為 base reward，
避免「真值（V*）+ 近似值（kline）」雙重訊號打架。

reward = (PV_t - PV_{t-1}) / initial_balance
  - PV 取 account_info['portfolio_history']（env 已於 step 內 append 當前 PV）
  - 以 initial_balance 正規化為「每步分數報酬」，量級穩定且含 transaction cost / 槓桿效果
  - 不做 tanh / drawdown / metric 等任何 shaping
"""

from typing import Any, Dict, List, Optional

from modules.params import Hyperparameters
from modules.feedback.base import ExpertFeedbackBase


class RawPnlFeedback(ExpertFeedbackBase):
    """純 raw PnL，無 shaping（V* aux / shaping 啟用時的 base reward）。"""

    # A4: per-step reward = (PV_t-PV_{t-1})/initial → 整段加總 = 累積總報酬，
    # 終端 proportional_loss 會雙計（見 base.py / fix_terminal_pnl_double_count）。
    reward_accumulates_pnl: bool = True

    def __init__(self, hyperparameters: Hyperparameters):
        self.hp = hyperparameters
        self._initial_balance: float = float(getattr(hyperparameters, 'initial_balance', 1.0)) or 1.0

    def calculate_reward(
        self,
        current_state,
        action: int,
        account_info,
        previous_state=None,
        previous_previous_state=None,
    ) -> tuple:
        pv: Optional[List[float]] = account_info.get('portfolio_history') if account_info else None
        if not pv or len(pv) < 2:
            return 0.0, {}

        initial = float(account_info.get('initial_balance', self._initial_balance)) or self._initial_balance
        raw = (pv[-1] - pv[-2]) / initial
        return float(raw), {"raw_pnl": float(raw)}

    def reset(self):
        # 無內部狀態（PV history 由 env 持有），nothing to reset。
        pass
