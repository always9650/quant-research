#!/usr/bin/env python
"""Stage 5 smoke — 標籤語義單元測試（合成序列 + 隨機性質驗證）。

沿 test_s2_smoke.py plain-script 慣例（無 pytest 依賴）。執行（repo root）：
  uv run python tools/mcts_oracle/test_s5_smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_constrained_dp import replay_1x, segments  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import (  # noqa: E402
    COST_RT, scan_exits, greedy_path, build_labels, block_reduce,
)
from tools.mcts_oracle.s5_g01_replay import seg_runs, rebuild  # noqa: E402

B2 = 2 * COST_RT  # 28 bp


def path(r, W, B, name):
    ex = scan_exits(np.asarray(r, float), W, B)
    return greedy_path(*ex[name])


# ── first_touch 語義 ──────────────────────────────────────────────────────

def test_ft_up_touch():
    # 三根 +10bp → 累積 +30bp 於 bar 3 收盤觸 +28bp；持有 [0,3)
    r = [0.001, 0.001, 0.001, 0.0, 0.0]
    t = path(r, 4, B2, "ft")
    assert t.tolist() == [1, 1, 1, 0, 0]


def test_ft_down_first_wins():
    # 先跌後漲：bar1 收盤 −30bp 先觸下障礙 → −1 段持有 [0,1)
    r = [-0.003, 0.006, 0.0, 0.0]
    t = path(r, 4, B2, "ft")
    assert t[0] == -1 and t[1] != -1


def test_ft_no_touch_flat():
    r = [0.0005, -0.0005] * 10
    t = path(r, 5, B2, "ft")
    assert (t == 0).all()


def test_ft_window_limit():
    # 累積 +30bp 需要 3 bars；W=2 窗內只 +20bp → 不進場
    r = [0.001] * 3 + [0.0] * 3
    t = path(r, 2, B2, "ft")
    assert (t == 0).all()


# ── mfe 語義 ──────────────────────────────────────────────────────────────

def test_mfe_exit_at_peak():
    # +40bp 於 bar 2 到頂後回落：mfe 於 argmax（u=2）出場 → 持有 [0,2)
    r = [0.002, 0.002, -0.003, -0.003, 0.0]
    t = path(r, 5, B2, "mfe")
    assert t.tolist()[:2] == [1, 1] and t[2] != 1


def test_mfe_larger_side_wins():
    # 上行 MFE +30bp、下行 −50bp → 取空方
    r = [0.003, -0.008, 0.0, 0.0]
    t = path(r, 4, B2, "mfe")
    assert t[0] == -1


# ── horizon_end 語義 ──────────────────────────────────────────────────────

def test_he_point_to_point():
    # W=3：S[3]−S[0] = +30bp ≥ 28bp → 持有 [0,3)
    r = [0.002, -0.001, 0.002, 0.0, 0.0, 0.0]
    t = path(r, 3, B2, "he")
    assert t.tolist()[:3] == [1, 1, 1]


def test_he_tail_no_entry():
    # t+W 超出段尾 → 該 bar 不觸發（即使尾端漲幅足夠）
    r = np.array([0.0, 0.0, 0.003, 0.003, 0.003])
    he_dir, _ = scan_exits(r, 3, B2)["he"]
    assert he_dir[2] == 1          # t=2：t+W=5=n 合法，D=+90bp
    assert (he_dir[3:] == 0).all()  # t=3,4：窗超尾 → 0


# ── 構造保證：每段 gross ≥ B（隨機序列，全 18 欄）────────────────────────

def test_guarantee_all_arms_random_walk():
    rng = np.random.default_rng(7)
    r = rng.normal(0, 0.0012, size=20000)
    for delta in (1, 15):
        _, r_g = block_reduce(r, np.arange(len(r)), delta)
        cols = build_labels(r_g, delta)
        S = np.concatenate([[0.0], np.cumsum(r_g)])
        assert len(cols) == 18
        for name, t in cols.items():
            n_mult = int(name.rsplit("n", 1)[1])
            B = n_mult * COST_RT
            for s, l, v in seg_runs(t.astype(float)):
                gross = v * (S[s + l] - S[s])
                assert gross >= B - 1e-9, f"{name} seg@{s} gross {gross} < {B}"
            # G0 net 必為正（每段 net ≥ (n−1)·c_rt）
            rep = replay_1x(t.astype(float), r_g, COST_RT / 2)
            n_segs = len(seg_runs(t.astype(float)))
            if n_segs:
                assert rep["net"] > 0


# ── 15min block 會計等價：block 重放 == 1min 展開重放 ─────────────────────

def test_block_expand_equivalence():
    rng = np.random.default_rng(11)
    r = rng.normal(0, 0.0015, size=3000)
    _, R = block_reduce(r, np.arange(len(r)), 15)
    cols = build_labels(R, 15)
    t_blk = cols["ft_W4_n2"].astype(float)
    net_blk = replay_1x(t_blk, R, 0.0007)["net"]
    t_1min = np.repeat(t_blk, 15)[:len(r)]
    net_1min = replay_1x(t_1min, r, 0.0007)["net"]
    assert abs(net_blk - net_1min) < 1e-10


# ── 段 jitter 重建語義 ────────────────────────────────────────────────────

def test_rebuild_delay_and_overwrite():
    t = np.array([1, 1, 0, -1, -1, 0, 0], dtype=float)
    runs = seg_runs(t)
    # 進場延遲 1 / 出場延遲 1：段1 [1,3)、段2 [4,6)
    out = rebuild(runs, [1, 1], [1, 1], len(t))
    assert out.tolist() == [0, 1, 1, 0, -1, -1, 0]
    # 段1 出場延遲 2 → 侵入段2 進場（無延遲）：後段進場優先覆寫
    out = rebuild(runs, [0, 0], [2, 0], len(t))
    assert out.tolist() == [1, 1, 1, -1, -1, 0, 0]
    # 延遲後長度 ≤ 0 → 段剔除
    out = rebuild(runs, [3, 0], [0, 0], len(t))
    assert out[:3].tolist() == [0, 0, 0]


def test_rebuild_drop_mask():
    t = np.array([1, 1, 0, -1, -1], dtype=float)
    runs = seg_runs(t)
    out = rebuild(runs, [0, 0], [0, 0], len(t), keep=[True, False])
    assert out.tolist() == [1, 1, 0, 0, 0]


# ── segments 邊界 ─────────────────────────────────────────────────────────

def test_segments_merged_runs():
    # 直接翻倉：+1 與 −1 相鄰為兩個 run
    t = np.array([1, 1, -1, -1, 0], dtype=float)
    assert seg_runs(t) == [(0, 2, 1.0), (2, 2, -1.0)]
    assert len(segments(t)) == 3


def main():
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    for name, fn in fns:
        fn()
        print(f"  ok {name}")
    print(f"all {len(fns)} checks passed")


if __name__ == "__main__":
    main()
