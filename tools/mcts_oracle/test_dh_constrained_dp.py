"""Unit tests for dh_constrained_dp — brute-force gold standard + invariants.

執行：uv run python tools/mcts_oracle/test_dh_constrained_dp.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.mcts_oracle.dh_constrained_dp import (
    solve_dh, replay_1x, segments, SHORT, FLAT, LONG, SGN_ARR, LEGS,
)

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        print(f" FAIL {name}  {detail}")


def brute_force(r: np.ndarray, delta: int, min_hold: int, cost: float) -> float:
    """Enumerate all valid block-position paths; return max value."""
    n = len(r)
    K = (n + delta - 1) // delta
    H = -(-min_hold // delta)
    R = np.add.reduceat(np.asarray(r, dtype=np.float64), np.arange(0, n, delta))
    best = -np.inf
    for path in itertools.product((SHORT, FLAT, LONG), repeat=K):
        prev = FLAT
        changes = []
        for k, p in enumerate(path):
            if p != prev:
                changes.append(k)
                prev = p
        ok = all(c + H <= K for c in changes) and \
            all(b - a >= H for a, b in zip(changes, changes[1:]))
        if not ok:
            continue
        val = sum(SGN_ARR[p] * R[k] for k, p in enumerate(path))
        prev = FLAT
        for k, p in enumerate(path):
            if p != prev:
                val -= LEGS[prev][p] * cost
                prev = p
        val -= LEGS[prev][FLAT] * cost  # end forced close
        if val > best:
            best = val
    return best


def main():
    rng = np.random.default_rng(20260812)

    # 1) brute-force equivalence（gold standard）
    for trial in range(6):
        n = 20
        r = rng.normal(0, 0.01, n)
        r[-1] = 0.0
        for delta, h in [(2, 2), (2, 4), (2, 6), (4, 4), (4, 8)]:
            cost = 0.002
            res = solve_dh(r, delta, h, cost_per_side=cost, exposure=1.0)
            bf = brute_force(r, delta, h, cost)
            check(f"bruteforce t{trial} Δ{delta} h{h}",
                  abs(res["value"] - bf) < 1e-12,
                  f"dp={res['value']:.8f} bf={bf:.8f}")

    # Δ=1 小样本 brute force（K=10）
    for trial in range(3):
        n = 10
        r = rng.normal(0, 0.01, n)
        r[-1] = 0.0
        for h in (1, 3, 5):
            res = solve_dh(r, 1, h, cost_per_side=0.001)
            bf = brute_force(r, 1, h, 0.001)
            check(f"bruteforce Δ1 t{trial} h{h}", abs(res["value"] - bf) < 1e-12,
                  f"dp={res['value']:.8f} bf={bf:.8f}")

    # 2) replay invariant：extract path 重放 net == DP value（大样本）
    n = 50_000
    r = rng.normal(0, 0.001, n)
    r[-1] = 0.0
    for delta, h in [(1, 1), (1, 60), (5, 15), (15, 240), (60, 1440), (240, 4320)]:
        res = solve_dh(r, delta, h, cost_per_side=0.0007)
        rep = replay_1x(res["targets"], r, cost_per_side=0.0007)
        check(f"replay==value Δ{delta} h{h}",
              abs(rep["net"] - res["value"]) < 1e-9,
              f"replay={rep['net']:.10f} dp={res['value']:.10f}")

    # 3) 約束驗證：Δ 邊界 + min-hold（block 層）
    res = solve_dh(r, 15, 240, cost_per_side=0.0007)
    t = res["targets"]
    chg = np.flatnonzero(t[1:] != t[:-1]) + 1
    check("changes on Δ boundaries", bool((chg % 15 == 0).all()))
    segs = segments(t)
    H_bars = res["H"] * 15
    inner = segs[1:]  # 首段（初始 FLAT）不受限
    check("min-hold respected",
          all(s[1] >= H_bars for s in inner[:-1]) and
          (len(inner) == 0 or inner[-1][1] >= 1),
          f"segs={[(s[1], s[2]) for s in segs[:8]]}")

    # 4) 巢狀單調性：同 Δ 下 h ↑ → value ↓（可行集縮小）
    vals = [solve_dh(r, 5, h, cost_per_side=0.0007)["value"]
            for h in (5, 15, 60, 240, 1440)]
    check("monotone in h", all(a >= b - 1e-12 for a, b in zip(vals, vals[1:])),
          f"vals={vals}")
    # Δ 巢狀（Δ' 整除 Δ 時 value(Δ') ≥ value(Δ)，h 固定可行）
    v1 = solve_dh(r, 5, 240, cost_per_side=0.0007)["value"]
    v2 = solve_dh(r, 15, 240, cost_per_side=0.0007)["value"]
    check("monotone in Δ (5|15)", v1 >= v2 - 1e-12, f"{v1} vs {v2}")

    # 5) 手算小例：確定性趨勢 + 成本
    r5 = np.array([0.01, 0.01, 0.01, -0.02, 0.0])
    res = solve_dh(r5, 1, 1, cost_per_side=0.001)
    # 最優：LONG bars0-2（+0.03），bar3 SHORT（+0.02），legs: 1(entry)+2(flip)+1(close)=4
    expect = 0.03 + 0.02 - 4 * 0.001
    check("hand-computed toy", abs(res["value"] - expect) < 1e-12,
          f"dp={res['value']} expect={expect}")

    # 6) zero-return series → oracle 全 FLAT、value=0
    rz = np.zeros(100)
    res = solve_dh(rz, 1, 1, cost_per_side=0.0007)
    check("zero series stays FLAT", res["value"] == 0.0 and
          (res["targets"] == 0).all())

    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
