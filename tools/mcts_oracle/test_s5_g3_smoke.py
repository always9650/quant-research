#!/usr/bin/env python
"""Stage 5 G3 smoke — BC 加權管線單元測試（plain-script 慣例）。

執行（repo root）：
  uv run python tools/mcts_oracle/test_s5_g3_smoke.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.s5_make_demo import bc_weights  # noqa: E402
from modules.maskable_ppo_with_demo import DemoLoader  # noqa: E402
from modules.buffers import DemoMaskableRolloutBuffer  # noqa: E402


# ── bc_weights 公式 ────────────────────────────────────────────────────────

def test_weights_zero_minority_caps_to_one():
    # 0 類為少數 → w0 cap 1.0（全 1 = Stage 4 配方退化）
    t = np.array([1] * 90 + [0] * 10)
    w = bc_weights(t, zero_ratio=1.0, turn_window=2)
    assert (w == 1.0).all()


def test_weights_zero_majority_downweighted():
    # 0 類為多數：遠離轉折的 0 bar 降權至 Σw0 ≈ n_dir
    t = np.array([0] * 200 + [1] * 20 + [0] * 200)
    w = bc_weights(t, zero_ratio=1.0, turn_window=2)
    dir_m = t != 0
    zero_m = ~dir_m
    assert (w[dir_m] == 1.0).all()
    # 轉折鄰域（±2 於 idx 200/220 邊界）保留 1
    assert w[198] == 1.0 and w[199] == 1.0 and w[220] == 1.0 and w[221] == 1.0
    # 遠端 0 bar 被降權
    assert w[0] < 1.0 and w[-1] < 1.0
    # 總權比 ≈ zero_ratio（容差：鄰域整數效應）
    assert abs(w[zero_m].sum() - 20) / 20 < 0.35


def test_weights_floor():
    t = np.array([0] * 100000 + [1, 1] + [0] * 100000)
    w = bc_weights(t, zero_ratio=1.0, turn_window=2)
    assert w.min() >= 0.01 - 1e-9


# ── DemoLoader 權重欄 ──────────────────────────────────────────────────────

def _demo_df():
    ts = pd.date_range("2021-01-01", periods=5, freq="1min")
    return pd.DataFrame({
        "ts": ts, "demo_action": np.array([2, 2, -1, 0, 1], dtype=np.int8),
        "sigma_hat": np.zeros(5, dtype=np.float32),
        "sigma_bar": np.float32(1.0),
        "bc_weight": np.array([1.0, 0.5, 1.0, 0.01, 1.0], dtype=np.float32),
    })


def test_loader_weight_column():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "demo.parquet"
        _demo_df().to_parquet(p, index=False)
        ld = DemoLoader(str(p), use_weights=True)
        ts = _demo_df()["ts"]
        assert ld.lookup(ts[1]) == 2 and abs(ld.lookup_weight(ts[1]) - 0.5) < 1e-7
        assert ld.lookup(ts[2]) == -1
        assert ld.lookup_weight(pd.Timestamp("2020-01-01")) == 1.0
        # flag off → 權重全 1（Stage 4 行為）
        ld0 = DemoLoader(str(p), use_weights=False)
        assert ld0.lookup_weight(ts[1]) == 1.0


def test_loader_missing_column_raises():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "demo.parquet"
        _demo_df().drop(columns=["bc_weight"]).to_parquet(p, index=False)
        try:
            DemoLoader(str(p), use_weights=True)
            raise AssertionError("應 raise")
        except ValueError:
            pass
        ld = DemoLoader(str(p), use_weights=False)  # 舊 schema flag off 正常
        assert ld.lookup(_demo_df()["ts"][0]) == 2


# ── 加權 CE 語義（獨立重算，不跑 SB3）──────────────────────────────────────

def test_weighted_ce_equals_mean_when_uniform():
    nll = th.tensor([0.5, 1.0, 2.0])
    w = th.ones(3)
    assert th.isclose((w * nll).sum() / w.sum(), nll.mean())
    w2 = th.tensor([1.0, 0.0, 0.0])
    assert th.isclose((w2 * nll).sum() / w2.sum().clamp_min(1e-8), nll[0])


# ── buffer demo_weight 儲存/對齊 ──────────────────────────────────────────

def test_buffer_weight_roundtrip():
    import gymnasium as gym
    obs_space = gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32)
    act_space = gym.spaces.Discrete(3)
    buf = DemoMaskableRolloutBuffer(8, obs_space, act_space, device="cpu")
    buf.reset()
    for i in range(8):
        buf.add(np.zeros((1, 3), dtype=np.float32), np.array([[i % 3]]),
                np.array([0.0]), np.array([False]),
                th.zeros(1), th.zeros(1),
                action_masks=np.ones((1, 3), dtype=bool),
                demo_action=np.array([i % 3]),
                demo_weight=np.array([0.1 * i], dtype=np.float32))
    buf.compute_returns_and_advantage(th.zeros(1), np.array([False]))
    got = next(buf.get(8))
    acts = np.asarray(got.demo_action).reshape(-1)
    ws = np.asarray(got.demo_weight).reshape(-1)
    # 每列 (action, weight) 對必須保持配對：weight/0.1 mod 3 == action
    for a, w in zip(acts, ws):
        assert int(round(float(w) / 0.1)) % 3 == int(a), (a, w)


def main():
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    for name, fn in fns:
        fn()
        print(f"  ok {name}")
    print(f"all {len(fns)} checks passed")


if __name__ == "__main__":
    main()
