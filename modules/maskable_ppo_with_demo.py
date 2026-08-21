"""modules/maskable_ppo_with_demo.py — Stage 2 DQfD demo-action forcing。

`MaskablePPOWithDemo` subclass `MaskablePPO`，在 `collect_rollouts` 內以
**window 式 demo-action forcing** 把受限 oracle (Δ15, h15) 的目標倉位軌跡混入
on-policy rollout（PROMPT_stage2_dqfd_cell1515.md §9-3）：

  - 非強制狀態下每 step 以 p_start 進入長 W bars 的強制窗（覆蓋 oracle 完整進出場段）；
    p_start 由初值線性退火至 0（anneal_end_steps 後純 on-policy）。
  - 強制步：action = demo target（以 env bar Date 查表）；
    `old_log_prob = log π_θ(a_demo|s)`（視為自 policy 取樣 → PPO ratio 收集時 = 1）；
    value 同步以 policy 評估。demo action 被 mask 禁止或查無 demo → fallback 取樣動作。
  - 學習端 = 父類 train()（純 env reward PPO 更新；Stage 2 設定下**無模仿 loss**）。

Stage 4（PROMPT_stage4 §C；用戶 2026-08-18 裁決解禁 BC/模仿 loss）：
  - `bc_coef > 0` 時另開 **BC 輔助損失**：L = PPO_loss + λ_BC·CE(π(s), a_demo)，
    λ_BC 由 bc_coef 線性退火至 bc_coef_end（bc_anneal_end_steps 後恆 bc_coef_end
    不歸零——保留機制，對照 Stage 2 forcing 歸零→零保留教訓）。
  - CE 樣本 = rollout 中 demo 可查表且 mask 合法的 bar（sentinel -1 排除）。
    註（執行者裁量，報告記錄）：spec「僅對強制窗樣本」與「loss 錨不歸零」在
    forcing p→0 後互斥——強制窗消失則錨自動歸零；故實作為「全 demo 覆蓋樣本」，
    行為佔比（forcing）可歸零、loss 錨不歸零的預登記意圖以此成立。
  - demo_action 經 `DemoMaskableRolloutBuffer` 與 obs 同 index 空間入 minibatch；
    TB 記 train/bc_loss、train/bc_lambda、train/bc_cover、rollout/bankruptcy_*。

紅線（§0/§9-3）：demo 只作行為端+標籤端；V* 值不進 observation / value head。
版本耦合：`collect_rollouts`/`train` 複製自 sb3_contrib 2.7.1 父體並做最小插入
（同 `maskable_ppo_with_aux.py` 慣例），插入處以 `# [DEMO]` / `# [BC]` 標註。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch as th
from gymnasium import spaces

from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import explained_variance, obs_as_tensor
from stable_baselines3.common.vec_env import VecEnv
from torch.nn import functional as F

from modules.buffers import DemoMaskableRolloutBuffer

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import (
    MaskableDictRolloutBuffer,
    MaskableRolloutBuffer,
)
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported


class DemoLoader:
    """demo parquet（ts → target-state action id）查表；exact-match（同 cache bar ts）。"""

    def __init__(self, parquet_path: str, use_weights: bool = False):
        cols = ["ts", "demo_action"]
        import pyarrow.parquet as pq
        schema_cols = pq.read_schema(parquet_path).names
        has_w = "bc_weight" in schema_cols
        if use_weights and not has_w:
            raise ValueError(f"bc_use_weights=True 但 {parquet_path} 無 bc_weight 欄。")
        if use_weights:
            cols.append("bc_weight")
        df = pd.read_parquet(parquet_path, columns=cols)
        df = df.sort_values("ts").reset_index(drop=True)
        self.ts = pd.to_datetime(df["ts"]).to_numpy().astype("datetime64[ns]").astype(np.int64)
        self.action = df["demo_action"].to_numpy(np.int64)
        # [S5 §8] bc_weight：flag off 或欄缺 → 全 1（Stage 4 bit-for-bit 同行為）
        self.weight = (df["bc_weight"].to_numpy(np.float32) if use_weights
                       else np.ones(len(df), dtype=np.float32))

    def lookup(self, dt) -> int:
        """回傳 demo action ∈ {0,1,2}；查無（ts 不匹配或 sentinel -1）→ -1。"""
        i = self._idx(dt)
        return -1 if i < 0 else int(self.action[i])

    def lookup_weight(self, dt) -> float:
        """該 bar 的 BC 樣本權重；查無 → 1.0（該樣本本就被 demo_action=-1 排除）。"""
        i = self._idx(dt)
        return 1.0 if i < 0 else float(self.weight[i])

    def _idx(self, dt) -> int:
        key = np.int64(pd.Timestamp(dt).value)
        i = int(np.searchsorted(self.ts, key))
        if i >= len(self.ts) or self.ts[i] != key:
            return -1
        return i


class MaskablePPOWithDemo(MaskablePPO):
    """MaskablePPO + demo-action forcing（flag-gated；demo_path 空 = 與父類同行為）。"""

    def __init__(
        self,
        *args,
        demo_path: str = "",
        demo_force_window: int = 16,
        demo_p_start: float = 0.02,
        demo_anneal_end_steps: int = 1_500_000,
        bc_coef: float = 0.0,
        bc_coef_end: float = 0.1,
        bc_anneal_end_steps: int = 1_500_000,
        bc_use_weights: bool = False,
        **kwargs,
    ):
        self._demo_path = str(demo_path or "")
        self._demo_window = int(demo_force_window)
        self._demo_p_start = float(demo_p_start)
        self._demo_anneal_end = max(1, int(demo_anneal_end_steps))
        self._bc_coef = float(bc_coef)                    # [BC] λ_BC 初值；0 = off
        self._bc_coef_end = float(bc_coef_end)            # [BC] 退火後恆值（不歸零）
        self._bc_anneal_end = max(1, int(bc_anneal_end_steps))
        self._bc_use_weights = bool(bc_use_weights)       # [S5 §8] BC 加權 CE
        self.demo_loader: DemoLoader | None = None
        self._demo_force_left = 0
        self._bankrupt_total = 0                          # [DEMO] 破產事件累計（TB）
        super().__init__(*args, **kwargs)
        if self._bc_coef > 0.0 and not isinstance(
                self.rollout_buffer, DemoMaskableRolloutBuffer):
            raise ValueError(
                "bc_coef>0 需要 rollout_buffer_class=DemoMaskableRolloutBuffer"
                "（train.py enable_dqfd_demo 分支負責接線）。")

    def _setup_model(self) -> None:
        super()._setup_model()
        if self._demo_path:
            self.demo_loader = DemoLoader(self._demo_path, self._bc_use_weights)
        # 專用 RNG：與 policy 取樣流分離，seed 派生自 self.seed 保重現性
        self._demo_rng = np.random.default_rng(
            None if self.seed is None else self.seed + 977)

    # ── forcing 排程（pure，供單元測試）─────────────────────────────────────
    def _demo_p_now(self, num_timesteps: int) -> float:
        frac = 1.0 - num_timesteps / self._demo_anneal_end
        return self._demo_p_start * max(0.0, frac)

    # ── [BC] λ_BC 排程（pure，供單元測試）：線性 bc_coef → bc_coef_end，之後恆值 ──
    def _bc_lambda_now(self, num_timesteps: int) -> float:
        frac = min(1.0, num_timesteps / self._bc_anneal_end)
        return self._bc_coef + (self._bc_coef_end - self._bc_coef) * frac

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
        bankrupt_events = 0
        demo_active = self.demo_loader is not None and env.num_envs == 1
        env_datetime = env.get_attr("datetime")[0] if demo_active else None
        # [BC] buffer 支援時逐 bar 記 demo 標籤（-1 = 查無/被 mask，BC 排除）
        bc_buffer = isinstance(rollout_buffer, DemoMaskableRolloutBuffer)

        while n_steps < n_rollout_steps:
            a_demo_store = -1  # [BC] 本 step 的 BC 標籤
            w_demo_store = 1.0  # [S5 §8] 本 step 的 BC 樣本權重
            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                if use_masking:
                    action_masks = get_action_masks(env)
                actions, values, log_probs = self.policy(obs_tensor, action_masks=action_masks)

                # [DEMO] 逐 bar demo 查表（forcing 與 BC 標籤共用）
                if demo_active:
                    a_demo, mask_ok = -1, False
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
                        a_demo_store = a_demo
                        if self._bc_use_weights:
                            w_demo_store = self.demo_loader.lookup_weight(
                                env_datetime.iloc[cur_step])

                    # [DEMO] window 式 forcing：先更新窗狀態，再嘗試覆寫動作
                    if self._demo_force_left <= 0 and \
                            self._demo_rng.random() < self._demo_p_now(self.num_timesteps):
                        self._demo_force_left = self._demo_window
                    if self._demo_force_left > 0:
                        self._demo_force_left -= 1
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

                # [DEMO] 破產/無法交易終止計數（truncated=時間到，不計）
                if done and not infos[idx].get("TimeLimit.truncated", False):
                    bankrupt_events += 1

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
                **({"demo_action": np.array([a_demo_store]),
                    "demo_weight": np.array([w_demo_store], dtype=np.float32)}
                   if bc_buffer else {}),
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
        # [DEMO] 破產事件（§0 主要健康指標：持續非零 = 機制失敗訊號）
        self._bankrupt_total += bankrupt_events
        self.logger.record("rollout/bankruptcy_events", bankrupt_events)
        self.logger.record("rollout/bankruptcy_total", self._bankrupt_total)

        callback.on_rollout_end()

        return True

    # ──────────────────────────────────────────────────────────────────────
    # [BC] train：bc_coef>0 時複製 sb3_contrib 2.7.1 父體 + BC 輔助損失；
    #      bc_coef=0 → 父類原樣（Stage 2 行為 bit-for-bit 不變）
    # ──────────────────────────────────────────────────────────────────────
    def train(self) -> None:
        if self._bc_coef <= 0.0 or self.demo_loader is None:
            return super().train()

        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        lam_bc = self._bc_lambda_now(self.num_timesteps)   # [BC] 本輪 λ_BC

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        bc_losses, bc_covers = [], []                      # [BC]

        continue_training = True

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations,
                    actions,
                    action_masks=rollout_data.action_masks,
                )

                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                # [BC] CE(π(s), a_demo)：demo 覆蓋且 mask 合法樣本（demo_action >= 0）
                demo_np = np.asarray(rollout_data.demo_action).reshape(-1)
                valid_np = demo_np >= 0
                bc_covers.append(float(valid_np.mean()))
                if valid_np.any():
                    sel = th.as_tensor(valid_np, device=self.device)
                    demo_t = th.as_tensor(
                        demo_np[valid_np], device=self.device, dtype=th.long)
                    if not isinstance(self.action_space, spaces.Discrete):
                        demo_t = demo_t.reshape(-1, 1)     # MultiDiscrete([3])
                    dist_bc = self.policy.get_distribution(
                        rollout_data.observations[sel],
                        action_masks=rollout_data.action_masks[sel])
                    nll = -dist_bc.log_prob(demo_t)
                    if self._bc_use_weights:
                        # [S5 §8] 加權 CE = Σw·nll/Σw；權重全 1 時 ≡ mean（Stage 4）
                        w_t = th.as_tensor(
                            np.asarray(rollout_data.demo_weight).reshape(-1)[valid_np],
                            device=self.device, dtype=nll.dtype)
                        bc_loss = (w_t * nll).sum() / w_t.sum().clamp_min(1e-8)
                    else:
                        bc_loss = nll.mean()
                    bc_losses.append(float(bc_loss.item()))
                else:
                    bc_loss = th.zeros((), device=self.device)

                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                    + lam_bc * bc_loss  # [BC]
                )

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            if not continue_training:
                break

        self._n_updates += self.n_epochs
        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if bc_losses:                                      # [BC]
            self.logger.record("train/bc_loss", np.mean(bc_losses))
        self.logger.record("train/bc_lambda", lam_bc)      # [BC]
        self.logger.record("train/bc_cover", np.mean(bc_covers) if bc_covers else 0.0)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
