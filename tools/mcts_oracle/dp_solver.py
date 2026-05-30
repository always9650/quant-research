"""Bounded-depth Bellman DP for V* over deterministic OHLC trajectory.

Target-state semantics: position ∈ {SHORT(-1), FLAT(0), LONG(+1)}, encoded as
{0, 1, 2}. At decision bar τ the agent picks target_τ; new position = target_τ
held over [τ, τ+1]; PnL realized at bar τ+1 close.

V_d[τ, pos] = max return starting at bar τ with current position pos, taking
exactly d more decisions then forced FLAT at bar τ+d.

  V_0[τ, pos] = -legs(pos, FLAT) · cost                              # forced close
  V_d[τ, pos] = max_target step_pnl(τ, pos, target) + V_{d-1}[τ+1, target]

  step_pnl(τ, pos, target) = sign(target)·exposure·r(τ→τ+1)
                           - legs(pos, target)·cost_per_leg

Iterate d=1..D; final V_D[τ, pos] for τ ∈ [0, N-1-D]. O(D·N·9), fully vectorized.

Returns fractional-return units (additive across bars). Scale-free wrt PV.
Liquidation modeling (margin call mid-bar) NOT modeled — see phase1_dev_notes.md.
"""

from __future__ import annotations

import numpy as np

SHORT, FLAT, LONG = 0, 1, 2
POS_SIGN = np.array([-1.0, 0.0, +1.0], dtype=np.float64)

LEGS = np.array([
    [0, 1, 2],
    [1, 0, 1],
    [2, 1, 0],
], dtype=np.float64)


def solve_dp(
    close_prices: np.ndarray,
    lookahead_D: int,
    cost_per_side: float = 0.0007,
    leverage: float = 50.0,
    position_ratio: float = 0.85,
) -> dict:
    n = len(close_prices)
    if n < lookahead_D + 2:
        raise ValueError(f"need at least lookahead_D+2={lookahead_D + 2} bars, got {n}")

    close = np.asarray(close_prices, dtype=np.float64)
    r = np.empty(n, dtype=np.float64)
    r[:-1] = (close[1:] - close[:-1]) / close[:-1]
    r[-1] = 0.0

    exposure = leverage * position_ratio
    cost_per_leg = cost_per_side * exposure
    tc = LEGS * cost_per_leg  # (3, 3) transition cost by (curr, target)

    # V_prev[τ, pos] = V_0 initially (forced FLAT close cost)
    V_prev = np.broadcast_to(-LEGS[:, FLAT] * cost_per_leg, (n, 3)).copy()
    best_final = np.full((n, 3), -1, dtype=np.int8)
    cert_final = np.full((n, 3), np.nan, dtype=np.float32)

    for d in range(1, lookahead_D + 1):
        # holding[τ, target] = sign(target) · exposure · r[τ]  (independent of pos)
        holding = POS_SIGN[np.newaxis, :] * exposure * r[:n - 1, np.newaxis]  # (n-1, 3)
        # step[τ, pos, target] = holding[τ, target] - tc[pos, target]
        step = holding[:, np.newaxis, :] - tc[np.newaxis, :, :]  # (n-1, 3, 3)
        # cand[τ, pos, target] = step + V_prev[τ+1, target]
        cand = step + V_prev[1:, np.newaxis, :]  # (n-1, 3, 3)

        V_new = np.full((n, 3), -np.inf, dtype=np.float64)
        V_new[:n - 1] = cand.max(axis=2)

        if d == lookahead_D:
            best_final[:n - 1] = cand.argmax(axis=2).astype(np.int8)
            sorted_cand = np.sort(cand, axis=2)
            with np.errstate(invalid="ignore"):  # -inf − -inf at trim tail
                cert_final[:n - 1] = (sorted_cand[..., -1] - sorted_cand[..., -2]).astype(np.float32)

        V_prev = V_new

    # bars with insufficient lookahead → NaN sentinel
    trim = n - lookahead_D
    V_out = V_prev.astype(np.float32)
    V_out[trim:] = np.nan
    best_final[trim:] = -1
    cert_final[trim:] = np.nan

    return {
        "V": V_out,
        "best_target": best_final,
        "certainty": cert_final,
    }
