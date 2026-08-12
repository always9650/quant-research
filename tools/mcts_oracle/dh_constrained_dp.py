"""Constrained full-path oracle DP over (Δ, h): decision granularity × min-hold.

Campaign: PROMPT_oracle_tolerance_explore.md Stage 1（2026-08-12 定稿）。

語義（target-state，沿 dp_solver.py）：position ∈ {SHORT(0), FLAT(1), LONG(2)}，
sign ∈ {-1, 0, +1}。約束：

  Δ  決策粒度：只能在 block 邊界（每 Δ 根 bar）變更目標倉位。
  h  最短持有：任何倉位變更（含轉 FLAT / 自 FLAT 進場，§9-8）後至少維持
     h 根 bar；以 block 單位 H = ceil(h/Δ) 實作（實際最短持有 H·Δ ≥ h）。
     資料段末端強制平倉豁免（會計慣例）；接近末端（k+H > K）不允許變更
     （保守：premium 為下界，尾端 ≤ H·Δ bars 的機會被放棄）。

DP（change-point 遞迴，僅在「自由」狀態間轉移——變更後 H 個 block 內無決策，
故被鎖定區間可壓縮成一次跳躍）：

  V[K][pos]  = -legs(pos, FLAT)·c                     # 段末強制平倉
  V[k][pos]  = max( sign(pos)·R_k + V[k+1][pos],      # hold（保持自由）
                    max_{pos'≠pos, k+H≤K}
                      -legs(pos,pos')·c
                      + sign(pos')·(S[k+H]-S[k])
                      + V[k+H][pos'] )                # change → 鎖 H blocks

  R_k = Σ r over block k；S = R 前綴和。tie 時偏向 hold（穩定性）。
  會計：1× 曝險（exposure=1）、additive fractional return（單利），
  c = cost_per_side · exposure per leg（legs: flip=2）。

O(K·9) time、O(K·3) memory。K = ceil(n/Δ)。純 Python 核心（numba 不在環境）。

不變量（單元測試強制）：重放 extract 出的 per-bar targets（含段末平倉 leg）
的總 net == V[0][FLAT]（浮點容差內）。
"""
from __future__ import annotations

import numpy as np

SHORT, FLAT, LONG = 0, 1, 2
SGN = (-1.0, 0.0, 1.0)
# legs(curr, target) = |sign difference|（flip = 2 legs）
LEGS = ((0.0, 1.0, 2.0),
        (1.0, 0.0, 1.0),
        (2.0, 1.0, 0.0))
_OTHERS = ((1, 2), (0, 2), (0, 1))


def solve_dh(
    r: np.ndarray,
    delta: int,
    min_hold: int,
    cost_per_side: float = 0.0007,
    exposure: float = 1.0,
) -> dict:
    """Solve constrained oracle DP.

    r: per-bar return r(τ→τ+1)，len n（r[-1]=0；縫界 r=0 由呼叫端保證）。
    Returns dict:
      value          V[0][FLAT]（fractional return，含段末平倉成本）
      targets        per-bar target ∈ {-1,0,+1}，len n（oracle 最優路徑）
      block_pos      per-block position index，len K
      rec            (K, 3) int8 — 每個自由狀態 (k, pos) 的最優 target
                     （off-path 建議，供帶寬量測）；k+H>K 的 change 已禁用
      K, H           block 數、min-hold block 數
    """
    if min_hold < delta:
        raise ValueError(f"min_hold({min_hold}) must be >= delta({delta})")
    n = len(r)
    K = (n + delta - 1) // delta
    H = -(-min_hold // delta)  # ceil
    if K < H + 1:
        raise ValueError(f"series too short: K={K} blocks < H+1={H + 1}")

    c = cost_per_side * exposure
    # block returns R_k 與前綴和 S（S[k] = Σ_{j<k} R_j）
    R_np = np.add.reduceat(np.asarray(r, dtype=np.float64) * exposure,
                           np.arange(0, n, delta))
    S_np = np.concatenate([[0.0], np.cumsum(R_np)])
    R = R_np.tolist()
    S = S_np.tolist()

    NEG = float("-inf")
    V0 = [NEG] * (K + 1)  # SHORT
    V1 = [NEG] * (K + 1)  # FLAT
    V2 = [NEG] * (K + 1)  # LONG
    V = (V0, V1, V2)
    for pos in (SHORT, FLAT, LONG):
        V[pos][K] = -LEGS[pos][FLAT] * c
    rec = np.empty((K, 3), dtype=np.int8)

    lc = LEGS
    for k in range(K - 1, -1, -1):
        Rk = R[k]
        can_change = k + H <= K
        if can_change:
            seg = S[k + H] - S[k]
            kH = k + H
        for pos in (SHORT, FLAT, LONG):
            best = SGN[pos] * Rk + V[pos][k + 1]
            tgt = pos
            if can_change:
                row = lc[pos]
                for pos2 in _OTHERS[pos]:
                    v = SGN[pos2] * seg - row[pos2] * c + V[pos2][kH]
                    if v > best:
                        best = v
                        tgt = pos2
            V[pos][k] = best
            rec[k, pos] = tgt

    # ── extract optimal path from (0, FLAT) ────────────────────────────────
    block_pos = np.empty(K, dtype=np.int8)
    k, pos = 0, FLAT
    while k < K:
        tgt = int(rec[k, pos])
        if tgt == pos:
            block_pos[k] = pos
            k += 1
        else:
            end = min(k + H, K)
            block_pos[k:end] = tgt
            pos = tgt
            k = end

    targets = np.repeat(SGN_ARR[block_pos], delta)[:n]

    return {
        "value": V[FLAT][0],
        "targets": targets,
        "block_pos": block_pos,
        "rec": rec,
        "K": K,
        "H": H,
    }


SGN_ARR = np.array([-1.0, 0.0, 1.0])


def replay_1x(targets: np.ndarray, r: np.ndarray,
              cost_per_side: float = 0.0007, exposure: float = 1.0,
              close_at_end: bool = True) -> dict:
    """統一 step_pnl 單利重放（1× 座標；沿 reward_dist_replay 語義 + 段末平倉）。"""
    t = np.asarray(targets, dtype=np.float64)
    prev = np.concatenate([[0.0], t[:-1]])
    legs = np.abs(t - prev)
    c = cost_per_side * exposure
    step = t * exposure * r - legs * c
    end_cost = abs(t[-1]) * c if close_at_end else 0.0
    return {
        "step": step,
        "legs": legs,
        "net": float(step.sum() - end_cost),
        "gross": float((t * exposure * r).sum()),
        "total_legs": float(legs.sum() + (abs(t[-1]) if close_at_end else 0.0)),
    }


def jitter_replay(targets: np.ndarray, r: np.ndarray, j: int,
                  cost_per_side: float = 0.0007, exposure: float = 1.0) -> float:
    """執行延遲 j 根：target 序列整體後移 j bars（前 j bars FLAT），回傳 net。"""
    t = np.concatenate([np.zeros(j), np.asarray(targets, dtype=np.float64)[:-j]]) \
        if j > 0 else np.asarray(targets, dtype=np.float64)
    return replay_1x(t, r, cost_per_side, exposure)["net"]


def segments(targets: np.ndarray) -> list[tuple[int, int, float]]:
    """(start, length, sign) 連續同倉位段列表（含 FLAT 段）。"""
    t = np.asarray(targets)
    if len(t) == 0:
        return []
    change = np.flatnonzero(t[1:] != t[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(t)]])
    return [(int(s), int(e - s), float(t[s])) for s, e in zip(starts, ends)]


def band_runs(rec: np.ndarray, H: int, delta: int) -> dict:
    """自由狀態建議的帶寬（沿前作「進場帶」儀器：同建議連續 run 長度 × Δ bars）。

    entry band：rec[k, FLAT] ≠ FLAT 的連續同方向 run。
    exit band ：rec[k, LONG] ≠ LONG 或 rec[k, SHORT] ≠ SHORT 的連續 run。
    尾端 k > K−H（change 禁用區）排除。
    """
    K = rec.shape[0]
    valid = K - H  # k ∈ [0, K-H] 可 change；帶寬只在此範圍量
    out = {}
    ent = rec[:valid, FLAT]
    out["entry"] = _runs_where(ent != FLAT, ent, delta)
    ex_long = rec[:valid, LONG] != LONG
    ex_short = rec[:valid, SHORT] != SHORT
    out["exit"] = _runs_where(ex_long, None, delta) + _runs_where(ex_short, None, delta)
    return out


def _runs_where(mask: np.ndarray, same_val: np.ndarray | None, delta: int) -> list[int]:
    runs = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i + 1
            while j < n and mask[j] and (same_val is None or same_val[j] == same_val[i]):
                j += 1
            runs.append((j - i) * delta)
            i = j
        else:
            i += 1
    return runs
