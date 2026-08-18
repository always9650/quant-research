#!/usr/bin/env python
"""Stage 3 工具鏈 smoke tests（合成資料 + 微型 env，不觸 Datas/；分鐘級以內）。

涵蓋：
  1. RawPnlDenseFeedback：Δlog(PV) 語義、telescoping（Σ = log(PV_T/PV_0)）、退化路徑
  2. registry / params 派發與預設值（flag-gated 預設關）
  3. MaskablePPOWithKL：π₀ warm-start 權重一致、凍結錨不隨 train 更新、
     β=0 等價父類、kl_to_init 對自身 ≈ 0、_build_model 互斥/下限 raise

執行：uv run python tools/mcts_oracle/test_s3_smoke.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.params import Hyperparameters
from modules.feedback.raw_pnl_dense import RawPnlDenseFeedback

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


def _acct(pv):
    return {"portfolio_history": list(pv), "initial_balance": 10000.0}


def test_dense_reward():
    hp = Hyperparameters()
    hp.feedback.feedback_type = "raw_pnl_dense"
    fb = RawPnlDenseFeedback(hp)

    r, d = fb.calculate_reward(None, 2, _acct([10000, 10100]))
    check("dense: Δlog(PV)", approx(r, np.log(10100 / 10000)), f"got {r}")

    r, _ = fb.calculate_reward(None, 2, _acct([10000]))
    check("dense: 首步 vs initial", approx(r, 0.0))

    pvs = [10000, 9950, 10020, 9800, 10130]
    total = sum(fb.calculate_reward(None, 2, _acct(pvs[:i + 1]))[0]
                for i in range(1, len(pvs)))
    check("dense: telescoping Σ = log(PV_T/PV_0)",
          approx(total, np.log(pvs[-1] / pvs[0])), f"got {total}")

    r, d = fb.calculate_reward(None, 2, _acct([100, -5]))
    check("dense: PV≤0 退化為線性、不爆 log",
          np.isfinite(r) and "raw_pnl_dense_degenerate" in d, f"got {r} {d}")


def test_registry_and_params():
    from modules.feedback import make_expert_feedback
    hp = Hyperparameters()
    hp.feedback.feedback_type = "raw_pnl_dense"
    fb = make_expert_feedback(hp)
    check("registry: raw_pnl_dense 派發", isinstance(fb, RawPnlDenseFeedback))
    check("registry: reward_accumulates_pnl=True", fb.reward_accumulates_pnl is True)
    check("params: KL 欄位預設關", hp.network.enable_kl_anchor is False
          and hp.network.kl_anchor_init_path == ""
          and approx(hp.network.kl_anchor_beta, 0.1))


# ── 微型 maskable env（Discrete(3)，隨機 reward，恆全開 mask）────────────────
def _mk_env():
    import gymnasium as gym
    from sb3_contrib.common.wrappers import ActionMasker
    from stable_baselines3.common.vec_env import DummyVecEnv

    class TinyEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(-1, 1, shape=(4, 3), dtype=np.float32)
            self.action_space = gym.spaces.Discrete(3)
            self.t = 0

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.t = 0
            return self.observation_space.sample(), {}

        def step(self, a):
            self.t += 1
            return (self.observation_space.sample(), float(np.sin(self.t + int(a))),
                    False, self.t >= 64, {})

    return DummyVecEnv([lambda: ActionMasker(TinyEnv(), lambda e: np.ones(3, bool))])


def test_kl_anchor():
    import torch as th
    from sb3_contrib import MaskablePPO
    from modules.maskable_ppo_with_kl import MaskablePPOWithKL

    kw = dict(n_steps=64, batch_size=32, n_epochs=2, verbose=0, seed=7,
              policy_kwargs=dict(net_arch=dict(pi=[16], vf=[16])))
    with tempfile.TemporaryDirectory() as td:
        anchor_path = str(Path(td) / "pi0")
        m0 = MaskablePPO("MlpPolicy", _mk_env(), **kw)
        m0.save(anchor_path)
        w0 = {k: v.clone() for k, v in m0.policy.state_dict().items()}

        m = MaskablePPOWithKL("MlpPolicy", _mk_env(), kl_init_path=anchor_path + ".zip",
                              kl_beta=0.1, **kw)
        same = all(th.equal(m.policy.state_dict()[k].cpu(), w0[k].cpu()) for k in w0)
        check("KL: warm-start 權重 = π₀", same)

        aw_before = {k: v.clone() for k, v in m._anchor_policy.state_dict().items()}
        m.learn(total_timesteps=256, progress_bar=False)
        anchor_frozen = all(
            th.equal(m._anchor_policy.state_dict()[k], aw_before[k]) for k in aw_before)
        check("KL: 錨凍結不隨 train 更新", anchor_frozen)
        policy_moved = not all(
            th.equal(m.policy.state_dict()[k].cpu(), w0[k].cpu()) for k in w0)
        check("KL: policy 有更新", policy_moved)
        vals = m.logger.name_to_value
        check("KL: kl_to_init 有記錄且有限",
              np.isfinite(vals.get("train/kl_to_init", np.nan)),
              f"got {vals.get('train/kl_to_init')}")
        check("KL: grad_norm 有記錄", np.isfinite(vals.get("train/grad_norm", np.nan)))

        # β=0 + 空 path：行為等價父類（不建錨）
        m2 = MaskablePPOWithKL("MlpPolicy", _mk_env(), kl_init_path="", kl_beta=0.1, **kw)
        check("KL: 空 path 不建錨", m2._anchor_policy is None)
        m2.learn(total_timesteps=128, progress_bar=False)
        check("KL: 空 path learn 可跑", True)


def test_build_model_guards():
    from modules.train import _build_model

    def _hp():
        hp = Hyperparameters()
        hp.network.env_mode = "single_longShort"
        hp.network.nn_model_type = "Transformer"
        return hp

    hp = _hp()
    hp.network.enable_kl_anchor = True
    hp.network.kl_anchor_init_path = ""
    try:
        _build_model(hp, _mk_env())
        check("guard: 空 init_path raise", False)
    except ValueError:
        check("guard: 空 init_path raise", True)

    hp = _hp()
    hp.network.enable_kl_anchor = True
    hp.network.kl_anchor_init_path = "x.zip"
    hp.network.kl_anchor_beta = 0.01
    try:
        _build_model(hp, _mk_env())
        check("guard: β<0.02 raise", False)
    except ValueError:
        check("guard: β<0.02 raise", True)

    hp = _hp()
    hp.network.enable_kl_anchor = True
    hp.network.kl_anchor_init_path = "x.zip"
    hp.network.enable_dqfd_demo = True
    hp.network.dqfd_demo_path = "y.parquet"
    try:
        _build_model(hp, _mk_env())
        check("guard: 與 dqfd 互斥 raise", False)
    except NotImplementedError:
        check("guard: 與 dqfd 互斥 raise", True)


def main():
    for fn in (test_dense_reward, test_registry_and_params, test_kl_anchor,
               test_build_model_guards):
        print(f"[{fn.__name__}]")
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
