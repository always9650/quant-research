#!/usr/bin/env python
"""遲滯狀態機單元測試（reward_dist v3 smoke gate #3；≥12 cases）。

驗證 modules/hysteresis.py 的 desired_action + resolve_mask_fallback：
進場 / 續持 / 出場 / 反手 / mask fallback 全分支。
執行：uv run python tools/mcts_oracle/test_hysteresis_semantics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from modules.hysteresis import desired_action, resolve_mask_fallback, SHORT, FLAT, LONG

N = 0.60
ALL_OPEN = np.array([True, True, True])

cases = [
    # (id, p=[ps,pf,pl], pos_sign, expected desired)
    # ── FLAT 時進場 ──
    ("flat_no_entry",        [0.30, 0.40, 0.30],  0, FLAT),   # 皆不過門檻
    ("flat_enter_long",      [0.10, 0.25, 0.65],  0, LONG),   # p_long > n
    ("flat_enter_short",     [0.65, 0.25, 0.10],  0, SHORT),  # p_short > n
    ("flat_at_threshold",    [0.60, 0.10, 0.30],  0, FLAT),   # 嚴格 >：p=n 不進場
    # ── 多倉持有/出場/反手 ──
    ("long_hold",            [0.10, 0.25, 0.65],  1, LONG),   # p_long >= n 續持
    ("long_hold_at_n",       [0.20, 0.20, 0.60],  1, LONG),   # 遲滯：持有用 >=，p=n 續持
    ("long_exit_to_flat",    [0.30, 0.40, 0.30],  1, FLAT),   # p_long < n 且空方不過 → FLAT
    ("long_reverse_short",   [0.70, 0.10, 0.20],  1, SHORT),  # 出場當 bar 反手
    ("long_rev_at_n_no",     [0.60, 0.10, 0.30],  1, FLAT),   # 反手用嚴格 >：p_short=n 不反手
    # ── 空倉對稱 ──
    ("short_hold",           [0.65, 0.25, 0.10], -1, SHORT),
    ("short_hold_at_n",      [0.60, 0.20, 0.20], -1, SHORT),
    ("short_exit_to_flat",   [0.30, 0.40, 0.30], -1, FLAT),
    ("short_reverse_long",   [0.20, 0.10, 0.70], -1, LONG),
    ("short_rev_at_n_no",    [0.30, 0.10, 0.60], -1, FLAT),
]

fallback_cases = [
    # (id, desired, mask=[S,F,L], pos_sign, expected executed)
    ("mask_ok_passthrough",  LONG,  [True, True, True],    0, LONG),
    ("mask_entry_blocked",   LONG,  [False, True, False],  0, FLAT),   # 結算窗禁開倉 → FLAT
    ("mask_hold_cur_long",   SHORT, [False, True, True],   1, LONG),   # desired 禁 → 當前 target 合法續持
    ("mask_hold_cur_short",  LONG,  [True, True, False],  -1, SHORT),
    ("mask_force_flat",      LONG,  [False, True, False],  1, FLAT),   # 當前 target 亦被禁 → FLAT（T-1min 強平）
    ("mask_flat_from_short", SHORT, [False, True, False], -1, FLAT),
]

fails = 0
for cid, p, pos, exp in cases:
    got = desired_action(np.asarray(p, dtype=np.float64), pos, N)
    ok = got == exp
    fails += (not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] desired {cid}: pos={pos:+d} p={p} → {got} (exp {exp})")

for cid, des, mask, pos, exp in fallback_cases:
    got = resolve_mask_fallback(des, np.asarray(mask, dtype=bool), pos)
    ok = got == exp
    fails += (not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] fallback {cid}: desired={des} mask={mask} pos={pos:+d} → {got} (exp {exp})")

n_total = len(cases) + len(fallback_cases)
print(f"\n{n_total - fails}/{n_total} cases passed")
sys.exit(1 if fails else 0)
