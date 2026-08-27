#!/usr/bin/env python
"""Stage 6b §9 G3 smoke — 4 值標籤 bc_weight 管線單元測試（plain-script 慣例）。

執行（worktree root）：
  uv run python tools/mcts_oracle/test_s6b_g3_smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.s6b_make_demo import bc_weights_6b  # noqa: E402


# ── bc_weights_6b 公式 ────────────────────────────────────────────────────

def test_teach_full_weight_incl_active0():
    # ±1 與 3 恆 w=1；含 3 為多數時背景仍被降權
    t = np.array([0] * 200 + [1] * 10 + [3] * 10 + [0] * 200)
    w = bc_weights_6b(t, zero_ratio=1.0, turn_window=2)
    assert (w[t != 0] == 1.0).all()
    assert w[0] < 1.0 and w[-1] < 1.0


def test_n_teach_counts_active0():
    # 純 active-0 教材（無 ±1）：n_teach = |{3}|，背景照樣依公式降權
    t = np.array([0] * 400 + [3] * 20 + [0] * 400)
    w = bc_weights_6b(t, zero_ratio=1.0, turn_window=2)
    assert (w[t == 3] == 1.0).all()
    far0 = w[t == 0]
    assert far0.min() < 1.0
    # Σw(背景) ≈ zero_ratio × n_teach（容差：鄰域整數效應）
    assert abs(w[t == 0].sum() - 20) / 20 < 0.35


def test_bg_active0_boundary_not_a_turn():
    # 背景 0 ↔ active-0 邊界 collapse 後同值＝非轉折 → 邊界外背景不因鄰域升權
    t = np.array([0] * 500 + [3] * 50 + [0] * 500 + [1] * 5 + [0] * 100)
    w = bc_weights_6b(t, zero_ratio=1.0, turn_window=2)
    # active-0 span 邊界外側背景 bar（idx 499 / 550）不是轉折鄰域
    assert w[499] < 1.0 and w[550] < 1.0
    # ±1 span 邊界（idx 1050/1055 前後 ±2）是轉折鄰域 → w=1
    assert w[1048] == 1.0 and w[1049] == 1.0
    assert w[1055] == 1.0 and w[1056] == 1.0


def test_zero_minority_caps_to_one():
    # 背景為少數 → w0 cap 1.0（全 1 退化，沿 S5 語義）
    t = np.array([1] * 60 + [3] * 30 + [0] * 10)
    w = bc_weights_6b(t, zero_ratio=1.0, turn_window=2)
    assert (w == 1.0).all()


def test_weights_floor():
    t = np.array([0] * 100000 + [1, 3] + [0] * 100000)
    w = bc_weights_6b(t, zero_ratio=1.0, turn_window=2)
    assert w.min() >= 0.01 - 1e-9


# ── collapse / demo_action 映射語義 ───────────────────────────────────────

def test_collapse_mapping():
    t4 = np.array([-1, 0, 1, 3])
    t3 = np.where(t4 == 3, 0, t4)
    demo = (t3 + 1).astype(np.int8)
    assert demo.tolist() == [0, 1, 2, 1]  # S / F / L / F(active-0)


def main():
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    for name, fn in fns:
        fn()
        print(f"  ok {name}")
    print(f"all {len(fns)} checks passed")


if __name__ == "__main__":
    main()
