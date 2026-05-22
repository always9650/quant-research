"""combined_v2.py

CombinedV2Feedback — RSI reward shaping × Sortino 交易品質評估的四桶式組合。

分工：
  - rsi.py（RSIRewardShaping）  → 方向性 reward shaping（開倉動作好壞、續抱對錯）。
  - risk_adjusted_sortino.py    → 加強評估「每次交易好壞」（持倉品質、平倉 realized）。

四桶（依 previous_position / current_position 分類，與 action 無關）：

| 桶        | 條件          | reward 公式                                   |
|-----------|---------------|-----------------------------------------------|
| OPEN      | 0 → ≠0        | w_open · rsi_r                                |
| HOLD_POS  | ≠0 → ≠0       | w_hold_pos · (ρ·rsi_r + (1-ρ)·sortino_ema)    |
| HOLD_FLAT | 0 → 0         | w_hold_flat · (ρ·rsi_r + (1-ρ)·shadow_r)      |
| CLOSE     | ≠0 → 0        | w_close · (ρ·rsi_r + (1-ρ)·realized_r)        |

  ρ = combined_v2_rsi_ratio（rsi 佔比）。

設計要點：
  1. OPEN 由 rsi 全權提供；sortino 經 T1（commit 4e2b31dd）開倉步中性化為 0。
  2. HOLD_POS 的 sortino 訊號 = hold-streak EMA per-step return（強制 gate=false）。
  3. HOLD_FLAT 以「第一個 hold 的 Close」為影子多單進場價：
       shadow_r = -tanh(影子報酬/scale)　→ 漲沒買懲罰、跌沒買獎勵。
  4. CLOSE 的 realized_r 以 pre-fee 進場 PV 計整筆交易報酬（自帶 round-trip 手續費），
     獲利再加 lock_in_bonus。手續費在 sell 結算 → CLOSE 權重設計上最大。
  5. drawdown_reward 由 rsi 取代，故 sortino 子模組強制 risk_drawdown_weight=0（需求 6）。
  6. 絕對值權重排序：HOLD_FLAT < HOLD_POS < OPEN < CLOSE。
"""

from typing import Any, Dict

import numpy as np

from modules.params import Hyperparameters
from modules.feedback.base import ExpertFeedbackBase
from modules.feedback.rsi import RSIRewardShaping
from modules.feedback.risk_adjusted_sortino import RiskAdjustedSortinoFeedback


class CombinedV2Feedback(ExpertFeedbackBase):
    """RSI shaping + Sortino 交易品質評估的四桶式 reward。"""

    def __init__(self, hyperparameters: Hyperparameters):
        self._rsi = RSIRewardShaping(hyperparameters)
        self._sortino = RiskAdjustedSortinoFeedback(hyperparameters)
        # HOLD_POS 需要 hold-streak EMA 訊號 → 強制非 gate 模式。
        self._sortino._gate_on_close = False
        # drawdown_reward 由 rsi 取代（需求 6）→ 關閉 sortino 的 drawdown 分量。
        self._sortino.w2 = 0.0

        self._scale = float(getattr(hyperparameters, 'risk_return_scale', 0.05))
        self._lock_in_bonus = float(getattr(hyperparameters, 'risk_lock_in_bonus', 0.2))

        # 四桶權重（探索維度；預設滿足 |flat| < |pos| < |open| < |close|）。
        self.w_open = float(getattr(hyperparameters, 'combined_v2_w_open', 0.6))
        self.w_hold_pos = float(getattr(hyperparameters, 'combined_v2_w_hold_pos', 0.3))
        self.w_hold_flat = float(getattr(hyperparameters, 'combined_v2_w_hold_flat', 0.1))
        self.w_close = float(getattr(hyperparameters, 'combined_v2_w_close', 1.0))
        self.rsi_ratio = float(getattr(hyperparameters, 'combined_v2_rsi_ratio', 0.5))

        self._trading_direction = getattr(hyperparameters, 'trading_direction', 'long')

        # combined_v2 自行追蹤的狀態
        self._entry_pv = None            # pre-fee 進場 PV（CLOSE realized 用）
        self._shadow_entry_price = None  # 無倉影子多單進場價（HOLD_FLAT 用）

    def reset(self):
        self._sortino.reset()
        self._entry_pv = None
        self._shadow_entry_price = None

    # ── 子計算 ────────────────────────────────────────────────────────────────

    def _realized_reward(self, curr_pv) -> float:
        """整筆交易 realized 報酬 → tanh，獲利加 lock_in_bonus。"""
        if self._entry_pv is None or self._entry_pv == 0 or curr_pv is None:
            return 0.0
        realized = (curr_pv - self._entry_pv) / self._entry_pv
        r = float(np.tanh(realized / self._scale))
        if realized > 0:
            r += self._lock_in_bonus
        return r

    def _shadow_reward(self, current_state) -> float:
        """無倉影子多單：漲沒買 → 懲罰（負）；跌沒買 → 獎勵（正）。"""
        price = current_state.get('Close') if hasattr(current_state, 'get') else None
        if price is None or not np.isfinite(price):
            return 0.0
        if self._shadow_entry_price is None:
            # 第一個 hold 當作影子買入價格，當步不評價。
            self._shadow_entry_price = float(price)
            return 0.0
        shadow_ret = (float(price) - self._shadow_entry_price) / self._shadow_entry_price
        return float(-np.tanh(shadow_ret / self._scale))

    # ── 主介面 ────────────────────────────────────────────────────────────────

    def calculate_reward(
        self,
        current_state,
        action: int,
        account_info: Dict[str, Any],
        previous_state=None,
        previous_previous_state=None,
    ) -> tuple:
        # 每步都呼叫 sortino，推進其內部狀態（portfolio history、EMA、entry 暫存）。
        _, s_detail = self._sortino.calculate_reward(
            current_state, action, account_info, previous_state, previous_previous_state
        )
        sortino_ema = float(s_detail.get('risk_return', 0.0))  # w2=0 → 純 ret_reward

        prev_position = account_info.get('previous_position', 0.0)
        curr_position = account_info.get('current_position', 0.0)

        portfolio_history = list(account_info.get('portfolio_history', []))
        prev_pv = portfolio_history[-2] if len(portfolio_history) >= 2 else None
        curr_pv = portfolio_history[-1] if portfolio_history else None

        rsi = current_state.get('RSI_20') if hasattr(current_state, 'get') else None
        td = self._trading_direction

        is_open = (prev_position == 0) and (curr_position != 0)
        is_close = (prev_position != 0) and (curr_position == 0)
        is_hold_pos = (prev_position != 0) and (curr_position != 0)

        if is_open:
            pos_sign = 1 if curr_position > 0 else -1
            rsi_r = self._rsi.shaping_score(rsi, 'open', pos_sign, td)
            risk_r = 0.0
            total = self.w_open * rsi_r
            bucket = 0
            self._entry_pv = prev_pv          # pre-fee 進場基準
            self._shadow_entry_price = None

        elif is_close:
            pos_sign = 1 if prev_position > 0 else -1
            rsi_r = self._rsi.shaping_score(rsi, 'close', pos_sign, td)
            risk_r = self._realized_reward(curr_pv)
            total = self.w_close * (self.rsi_ratio * rsi_r + (1.0 - self.rsi_ratio) * risk_r)
            bucket = 3
            self._entry_pv = None
            self._shadow_entry_price = None

        elif is_hold_pos:
            pos_sign = 1 if curr_position > 0 else -1
            rsi_r = self._rsi.shaping_score(rsi, 'hold_pos', pos_sign, td)
            risk_r = sortino_ema
            total = self.w_hold_pos * (self.rsi_ratio * rsi_r + (1.0 - self.rsi_ratio) * risk_r)
            bucket = 1

        else:  # HOLD_FLAT：prev==0 且 curr==0
            rsi_r = self._rsi.shaping_score(rsi, 'hold_flat', 0, td)
            risk_r = self._shadow_reward(current_state)
            total = self.w_hold_flat * (self.rsi_ratio * rsi_r + (1.0 - self.rsi_ratio) * risk_r)
            bucket = 2

        detail = {
            'combined_v2_total': float(total),
            'cv2_rsi': float(rsi_r),
            'cv2_risk': float(risk_r),
            'cv2_bucket': float(bucket),
            'cv2_sortino_ema': sortino_ema,
        }
        return float(total), detail
