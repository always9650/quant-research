"""raw_pnl_trade.py

RawPnlTradeFeedback — Stage 2 DQfD（PROMPT_stage2_dqfd_cell1515.md §9-5）reward 兩機制：

機制①（trade-level 結算）：
  僅在 `is_complete_trade`（平倉或翻轉）時結算該筆交易的 net PnL；其餘步 reward = 0。
  結算採「進場前 PV 基線」法：settle = (PV_close − PV_baseline) / initial_balance。
  - baseline 於進場步記為 pv[-2]（進場執行**前**的 PV）→ 進場腿手續費計入本筆。
  - 翻轉步結算後 baseline 重設為 pv[-1]（翻轉開倉腿費用已入前筆結算，新筆不重計）
    → 每筆費用恰好落入一筆交易，Σ settle = 持倉期間累積 PnL，無重複計。
  - episode 截斷時未平倉的尾筆不結算（與 Stage 1 DP 段末強平豁免同精神；記錄於 spec）。

機制②（potential-based shaping，flag-gated `enable_pnl_shaping`）：
  r_shape = c · (γ·Φ_{t+1} − Φ_t)，Φ_t = 𝟙[pos_t ≠ 0] · σ̂_t / σ̄_train。
  σ̂ 由 tools/mcts_oracle/s2_make_demo.py offline 物化（B2 同管線 GBDT 幅度回歸，
  預測 |下一 15min block return|；train-only 擬合、全 cache 預測）。
  Ng 位勢定理保最優解不變；σ̂ 僅入 reward、不入 observation（obs 對等性 §9-2）。

紅線：與 kline shaping 互斥（feedback_type 唯一）；V* 不出現在本模組任何路徑。
"""

from typing import Optional

import numpy as np
import pandas as pd

from modules.params import Hyperparameters
from modules.feedback.base import ExpertFeedbackBase


class RawPnlTradeFeedback(ExpertFeedbackBase):
    """trade-level 結算 + 選配 σ̂ 位勢 shaping（Stage 2 §9-5）。"""

    # settle 累積 = 持倉期間累積 realized PnL → 終端 proportional_loss 需去重
    # （搭配 fix_terminal_pnl_double_count，同 raw_pnl）。
    reward_accumulates_pnl: bool = True

    def __init__(self, hyperparameters: Hyperparameters):
        self.hp = hyperparameters
        self._initial_balance: float = float(
            getattr(hyperparameters, 'initial_balance', 1.0)) or 1.0

        self._shaping = bool(getattr(hyperparameters.feedback, 'enable_pnl_shaping', False))
        self._coef = float(getattr(hyperparameters.feedback, 'pnl_shaping_coef', 0.0))
        self._gamma = float(getattr(hyperparameters.ppo, 'gamma', 0.99))
        self._sigma_ts: Optional[np.ndarray] = None    # int64 ns，升冪
        self._sigma_val: Optional[np.ndarray] = None
        self._sigma_bar: float = 1.0
        if self._shaping:
            path = str(getattr(hyperparameters.feedback, 'pnl_shaping_sigma_path', '') or '')
            if not path:
                raise ValueError(
                    "enable_pnl_shaping=True 需要 feedback.pnl_shaping_sigma_path"
                    "（s2_make_demo.py 產出的 σ̂ parquet）。")
            df = pd.read_parquet(path, columns=["ts", "sigma_hat", "sigma_bar"])
            df = df.sort_values("ts").reset_index(drop=True)
            self._sigma_ts = pd.to_datetime(df["ts"]).to_numpy().astype("datetime64[ns]").astype(np.int64)
            self._sigma_val = df["sigma_hat"].to_numpy(np.float64)
            self._sigma_bar = float(df["sigma_bar"].iloc[0]) or 1.0

        # trade-level 結算內部狀態（reset() 歸零）
        self._entry_baseline_pv: Optional[float] = None

    # ── σ̂ lookup ────────────────────────────────────────────────────────────
    def _sigma_at(self, idx: int) -> float:
        if idx < 0:
            return 0.0
        idx = min(idx, len(self._sigma_val) - 1)
        v = self._sigma_val[idx]
        return float(v) if np.isfinite(v) else 0.0

    def _sigma_idx(self, dt) -> int:
        """ts ≤ dt 的最後一根 bar index（backward；找不到 → -1）。"""
        key = np.int64(pd.Timestamp(dt).value)
        return int(np.searchsorted(self._sigma_ts, key, side="right")) - 1

    # ── reward ──────────────────────────────────────────────────────────────
    def calculate_reward(
        self,
        current_state,
        action: int,
        account_info,
        previous_state=None,
        previous_previous_state=None,
    ) -> tuple:
        if not account_info:
            return 0.0, {}
        prev_pos = float(account_info.get('previous_position', 0.0) or 0.0)
        cur_pos = float(account_info.get('current_position', 0.0) or 0.0)
        pv = account_info.get('portfolio_history') or []
        initial = float(account_info.get('initial_balance', self._initial_balance)) \
            or self._initial_balance

        reward = 0.0
        detail = {}

        is_flip = prev_pos * cur_pos < 0
        is_entry = (prev_pos == 0.0 and cur_pos != 0.0)
        is_close = bool(account_info.get('is_complete_trade', False))  # 平倉或翻轉

        # ── 機制①：trade-level 結算 ────────────────────────────────────────
        if is_close and self._entry_baseline_pv is not None and pv:
            settle = (float(pv[-1]) - self._entry_baseline_pv) / initial
            reward += settle
            detail['trade_settle'] = float(settle)

        # baseline 維護：進場記 pv[-2]（執行前 PV）；翻轉重設 pv[-1]；平倉清空
        if is_entry:
            self._entry_baseline_pv = float(pv[-2]) if len(pv) >= 2 else initial
        elif is_flip:
            self._entry_baseline_pv = float(pv[-1]) if pv else initial
        elif cur_pos == 0.0:
            self._entry_baseline_pv = None

        # ── 機制②：potential-based shaping ─────────────────────────────────
        if self._shaping:
            dt = account_info.get('current_dt')
            idx = self._sigma_idx(dt) if dt is not None else -1
            phi_t = (1.0 if prev_pos != 0.0 else 0.0) * self._sigma_at(idx) / self._sigma_bar
            phi_n = (1.0 if cur_pos != 0.0 else 0.0) * self._sigma_at(idx + 1) / self._sigma_bar
            r_shape = self._coef * (self._gamma * phi_n - phi_t)
            reward += r_shape
            detail['pnl_shaping'] = float(r_shape)

        return float(reward), detail

    def reset(self):
        self._entry_baseline_pv = None
