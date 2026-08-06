"""遲滯門檻執行器共用語義（reward_dist v2 追問輪 → v3 eval 選模）。

單一事實來源：`desired_action`/`resolve_mask_fallback` 同時被
  - tools/mcts_oracle/threshold_hysteresis_rollout.py（離線 rollout 工具）
  - modules/callback.py MaskableEvalCallback（run.eval_hysteresis_n > 0 時的 eval 迴路）
引用，保證兩端狀態機逐 bar 一致（smoke gate 以實測重放驗證）。

target-state 三態語義（action ∈ {0:SHORT, 1:FLAT, 2:LONG}，機率 = masked 3-class）：
  FLAT 時：p_short > n → 開空；p_long > n → 開多；否則 FLAT
  空倉時：p_short >= n → 續持；p_short < n → 出場（同 bar 立即重查反手條件）
  多倉時：對稱
  desired 被 mask 禁止時：當前 target 若合法則續持，否則 FLAT。
"""
from __future__ import annotations

import numpy as np

SHORT, FLAT, LONG = 0, 1, 2


def desired_action(p: np.ndarray, pos_sign: int, n: float) -> int:
    """遲滯狀態機的 desired target（未考慮 mask）。"""
    ps, pl = float(p[0]), float(p[2])
    if pos_sign < 0:
        if ps >= n:
            return SHORT
        return LONG if pl > n else FLAT
    if pos_sign > 0:
        if pl >= n:
            return LONG
        return SHORT if ps > n else FLAT
    return SHORT if ps > n else (LONG if pl > n else FLAT)


def resolve_mask_fallback(a: int, mask: np.ndarray, pos_sign: int) -> int:
    """desired 被 mask 禁止時的 fallback：當前 target 合法則續持，否則 FLAT。"""
    if mask[a]:
        return a
    cur = LONG if pos_sign > 0 else (SHORT if pos_sign < 0 else FLAT)
    return cur if mask[cur] else FLAT
