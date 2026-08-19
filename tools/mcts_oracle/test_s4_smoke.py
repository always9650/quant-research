#!/usr/bin/env python
"""Stage 4 BC 注入 smoke tests（純合成資料，不觸 Datas/；秒級）。

執行：uv run python tools/mcts_oracle/test_s4_smoke.py
（沿 test_s2_smoke.py 的 plain-script check() 慣例，無 pytest 依賴）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch as th
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.buffers import DemoMaskableRolloutBuffer  # noqa: E402
from modules.maskable_ppo_with_demo import MaskablePPOWithDemo  # noqa: E402
from modules.params import Hyperparameters  # noqa: E402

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


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


def test_bc_lambda_schedule():
    m = object.__new__(MaskablePPOWithDemo)   # 不跑 __init__，只測純函式
    m._bc_coef = 1.0
    m._bc_coef_end = 0.1
    m._bc_anneal_end = 1_500_000
    check("λ_BC(0) = 1.0", approx(m._bc_lambda_now(0), 1.0))
    check("λ_BC(750k) = 0.55（線性中點）", approx(m._bc_lambda_now(750_000), 0.55))
    check("λ_BC(1.5M) = 0.1", approx(m._bc_lambda_now(1_500_000), 0.1))
    check("λ_BC(3M) = 0.1（恆值不歸零）", approx(m._bc_lambda_now(3_000_000), 0.1))


def test_demo_buffer_alignment():
    """demo_action 與 obs 同 swap_and_flatten → minibatch random index 對齊。"""
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32)
    act_space = spaces.MultiDiscrete([3])
    buf = DemoMaskableRolloutBuffer(8, obs_space, act_space, device="cpu", n_envs=1)
    for i in range(8):
        # obs 標記 = i；demo：偶數 bar = i%3、奇數 bar = -1（sentinel）
        buf.add(
            np.array([[float(i)]], dtype=np.float32),
            np.array([[i % 3]]),
            np.array([0.0], dtype=np.float32),
            np.array([False]),
            th.tensor([0.0]),
            th.tensor([0.0]),
            action_masks=np.ones((1, 3), dtype=bool),
            demo_action=np.array([i % 3 if i % 2 == 0 else -1]),
        )
    buf.compute_returns_and_advantage(last_values=th.tensor([0.0]), dones=np.array([False]))
    seen, mismatch = 0, 0
    for s in buf.get(4):
        obs_marker = s.observations.cpu().numpy().reshape(-1).astype(int)
        for o, d in zip(obs_marker, np.asarray(s.demo_action).reshape(-1)):
            seen += 1
            expect = o % 3 if o % 2 == 0 else -1
            if int(d) != expect:
                mismatch += 1
    check("buffer: 全 8 樣本經 minibatch 取出", seen == 8, f"seen={seen}")
    check("buffer: demo_action 與 obs 標記逐樣本對齊", mismatch == 0,
          f"mismatch={mismatch}")


def test_demo_buffer_sentinel_default():
    """add 未帶 demo_action → slot 保持 -1（不會誤參與 BC）。"""
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32)
    act_space = spaces.MultiDiscrete([3])
    buf = DemoMaskableRolloutBuffer(2, obs_space, act_space, device="cpu", n_envs=1)
    for i in range(2):
        buf.add(np.array([[0.0]], dtype=np.float32), np.array([[0]]),
                np.array([0.0], dtype=np.float32), np.array([False]),
                th.tensor([0.0]), th.tensor([0.0]),
                action_masks=np.ones((1, 3), dtype=bool))
    buf.compute_returns_and_advantage(last_values=th.tensor([0.0]), dones=np.array([False]))
    vals = [int(v) for s in buf.get(2) for v in np.asarray(s.demo_action).reshape(-1)]
    check("buffer: 未帶 demo_action → sentinel -1", vals == [-1, -1], f"got {vals}")


def test_params_defaults_and_s4_yaml():
    hp = Hyperparameters()
    check("params: dqfd_bc_coef 預設 0.0（flag-gated 關）",
          float(hp.network.dqfd_bc_coef) == 0.0)
    check("params: dqfd_bc_coef_end 預設 0.1",
          float(hp.network.dqfd_bc_coef_end) == 0.1)
    check("params: dqfd_bc_anneal_end_steps 預設 1.5M",
          int(hp.network.dqfd_bc_anneal_end_steps) == 1_500_000)

    import yaml
    cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "configs" / "btcusdt_15min_s4.yaml")
        .read_text())
    check("s4 yaml: bc_coef 1.0 / feedback raw_pnl_dense / shaping off",
          cfg["network"]["dqfd_bc_coef"] == 1.0
          and cfg["feedback"]["feedback_type"] == "raw_pnl_dense"
          and cfg["feedback"]["enable_pnl_shaping"] is False)
    check("s4 yaml: bankruptcy_threshold 未覆寫（紅線：沿預設 0.2）",
          "bankruptcy_threshold" not in cfg.get("trade", {})
          and approx(float(hp.trade.bankruptcy_threshold), 0.2, 1e-12))
    check("s4 yaml: ent_coef 0.05 / 3M steps / save_final_model true",
          cfg["ppo"]["ent_coef"] == 0.05
          and cfg["ppo"]["total_timesteps"] == 3_000_000
          and cfg["run"]["save_final_model"] is True)


def test_bc_guard():
    """bc_coef>0 但 buffer 未接線 → __init__ raise（防呆）。"""
    import gymnasium as gym
    from stable_baselines3.common.env_util import make_vec_env

    class TinyEnv(gym.Env):
        observation_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
        action_space = spaces.MultiDiscrete([3])

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(4, dtype=np.float32), 0.0, False, False, {}

        def action_masks(self):
            return np.ones(3, dtype=bool)

    env = make_vec_env(TinyEnv, n_envs=1)
    try:
        MaskablePPOWithDemo("MlpPolicy", env, n_steps=8, batch_size=4,
                            bc_coef=1.0, demo_path="", seed=0)
        check("guard: bc_coef>0 無 Demo buffer → raise", False, "未 raise")
    except ValueError:
        check("guard: bc_coef>0 無 Demo buffer → raise", True)
    # 正確接線：帶 buffer class 可建構
    m = MaskablePPOWithDemo("MlpPolicy", env, n_steps=8, batch_size=4,
                            bc_coef=1.0, demo_path="",
                            rollout_buffer_class=DemoMaskableRolloutBuffer, seed=0)
    check("guard: 帶 DemoMaskableRolloutBuffer 可建構",
          isinstance(m.rollout_buffer, DemoMaskableRolloutBuffer))


def main():
    for fn in [test_bc_lambda_schedule, test_demo_buffer_alignment,
               test_demo_buffer_sentinel_default, test_params_defaults_and_s4_yaml,
               test_bc_guard]:
        print(f"[{fn.__name__}]")
        fn()
    print(f"\n{PASS} pass / {FAIL} fail")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()


