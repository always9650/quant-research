"""modules/maskable_ppo_with_demo.py — Stage 2 DQfD demo-action forcing。

`MaskablePPOWithDemo` subclass `MaskablePPO`，在 `collect_rollouts` 內以
**window 式 demo-action forcing** 把受限 oracle (Δ15, h15) 的目標倉位軌跡混入
on-policy rollout（PROMPT_stage2_dqfd_cell1515.md §9-3）：

  - 非強制狀態下每 step 以 p_start 進入長 W bars 的強制窗（覆蓋 oracle 完整進出場段）；
    p_start 由初值線性退火至 0（anneal_end_steps 後純 on-policy）。
  - 強制步：action = demo target（以 env bar Date 查表）；
    `old_log_prob = log π_θ(a_demo|s)`（視為自 policy 取樣 → PPO ratio 收集時 = 1）；
    value 同步以 policy 評估。demo action 被 mask 禁止或查無 demo → fallback 取樣動作。
  - 學習端 = 父類 train()（純 env reward PPO 更新；**無模仿 loss**，紅線）。

紅線（§0/§9-3）：demo 只作行為端；V* 值不進 observation / value head。
版本耦合：`collect_rollouts` 複製自 sb3_contrib 2.7.1 父體並做最小插入（同
`maskable_ppo_with_aux.py` 慣例），插入處以 `# [DEMO]` 標註。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch as th
from gymnasium import spaces

from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import VecEnv

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import (
    MaskableDictRolloutBuffer,
    MaskableRolloutBuffer,
)
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported


class DemoLoader:
    """demo parquet（ts → target-state action id）查表；exact-match（同 cache bar ts）。"""

    def __init__(self, parquet_path: str):
        df = pd.read_parquet(parquet_path, columns=["ts", "demo_action"])
        df = df.sort_values("ts").reset_index(drop=True)
        self.ts = pd.to_datetime(df["ts"]).to_numpy().astype("datetime64[ns]").astype(np.int64)
        self.action = df["demo_action"].to_numpy(np.int64)

    def lookup(self, dt) -> int:
        """回傳 demo action ∈ {0,1,2}；查無（ts 不匹配或 sentinel -1）→ -1。"""
        key = np.int64(pd.Timestamp(dt).value)
        i = int(np.searchsorted(self.ts, key))
        if i >= len(self.ts) or self.ts[i] != key:
            return -1
        return int(self.action[i])


class MaskablePPOWithDemo(MaskablePPO):
    """MaskablePPO + demo-action forcing（flag-gated；demo_path 空 = 與父類同行為）。"""

    def __init__(
        self,
        *args,
        demo_path: str = "",
        demo_force_window: int = 16,
        demo_p_start: float = 0.02,
        demo_anneal_end_steps: int = 1_500_000,
        **kwargs,
    ):
        self._demo_path = str(demo_path or "")
        self._demo_window = int(demo_force_window)
        self._demo_p_start = float(demo_p_start)
        self._demo_anneal_end = max(1, int(demo_anneal_end_steps))
        self.demo_loader: DemoLoader | None = None
        self._demo_force_left = 0
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        if self._demo_path:
            self.demo_loader = DemoLoader(self._demo_path)
        # 專用 RNG：與 policy 取樣流分離，seed 派生自 self.seed 保重現性
        self._demo_rng = np.random.default_rng(
            None if self.seed is None else self.seed + 977)

    # ── forcing 排程（pure，供單元測試）─────────────────────────────────────
    def _demo_p_now(self, num_timesteps: int) -> float:
        frac = 1.0 - num_timesteps / self._demo_anneal_end
        return self._demo_p_start * max(0.0, frac)

    # ──────────────────────────────────────────────────────────────────────
    # collect_rollouts：複製 sb3_contrib 2.7.1 父體，僅 [DEMO] 處插入 forcing
    # ──────────────────────────────────────────────────────────────────────
    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
        use_masking: bool = True,
    ) -> bool:
        assert isinstance(
            rollout_buffer, (MaskableRolloutBuffer, MaskableDictRolloutBuffer)
        ), "RolloutBuffer doesn't support action masking"
        assert self._last_obs is not None, "No previous observation was provided"
        self.policy.set_training_mode(False)
        n_steps = 0
        action_masks = None
        rollout_buffer.reset()

        if use_masking and not is_masking_supported(env):
            raise ValueError("Environment does not support action masking. Consider using ActionMasker wrapper")

        callback.on_rollout_start()

        # [DEMO] 本 rollout 的 forcing 統計與 env datetime 序列快取
        demo_forced = 0
        demo_active = self.demo_loader is not None and env.num_envs == 1
        env_datetime = env.get_attr("datetime")[0] if demo_active else None

        while n_steps < n_rollout_steps:
            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                if use_masking:
                    action_masks = get_action_masks(env)
                actions, values, log_probs = self.policy(obs_tensor, action_masks=action_masks)

                # [DEMO] window 式 forcing：先更新窗狀態，再嘗試覆寫動作
                if demo_active:
                    if self._demo_force_left <= 0 and \
                            self._demo_rng.random() < self._demo_p_now(self.num_timesteps):
                        self._demo_force_left = self._demo_window
                    if self._demo_force_left > 0:
                        self._demo_force_left -= 1
                        cur_step = int(env.get_attr("current_step")[0])
                        if 0 <= cur_step < len(env_datetime):
                            a_demo = self.demo_loader.lookup(env_datetime.iloc[cur_step])
                            mask_ok = (
                                a_demo >= 0 and (
                                    action_masks is None
                                    or bool(np.asarray(action_masks).reshape(-1)[a_demo])
                                )
                            )
                            if mask_ok:
                                forced = th.as_tensor(
                                    np.array([[a_demo]], dtype=np.int64), device=self.device)
                                values, log_probs, _ = self.policy.evaluate_actions(
                                    obs_tensor, forced, action_masks=action_masks)
                                actions = forced
                                demo_forced += 1

            actions = actions.cpu().numpy()
            new_obs, rewards, dones, infos = env.step(actions)

            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos, dones)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)

            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]
                    rewards[idx] += self.gamma * terminal_value

                # [DEMO] episode 重啟 → 中止當前強制窗並更新 datetime 快取
                if done and demo_active:
                    self._demo_force_left = 0
                    env_datetime = env.get_attr("datetime")[0]

            rollout_buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs,
                action_masks=action_masks,
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones

        with th.no_grad():
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)

        # [DEMO] forcing 佔比與當前 p_start 記錄（TensorBoard rollout/*）
        if demo_active:
            self.logger.record("rollout/demo_forced_frac", demo_forced / max(1, n_steps))
            self.logger.record("rollout/demo_p_start", self._demo_p_now(self.num_timesteps))

        callback.on_rollout_end()

        return True
