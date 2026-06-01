"""modules/maskable_ppo_with_aux.py — MCTS Oracle Phase 2 aux value head 整合。

`MaskablePPOWithAux` subclass `MaskablePPO`，在 PPO 主任務之上加一個 **獨立 auxiliary
value-prediction head** 學離線 oracle 的 V*(s)。

紅線（design.md §1.2 / §1.4，memory: mcts-oracle-design-redlines）：
  1. V* 只進 loss 答案端，**絕不進 observation**——本檔不碰 obs pipeline。
  2. aux head 與 PPO `value_net` 分離（共享 backbone features，但 head 各自獨立）；
     **不動 PPO 原 `vf_loss`**——本檔僅在 `train()` 的 total loss 末端加
     `λ_aux · MSE(aux_head(features), V*_targets)`。
  3. bar_idx → V* 的查表 offset 由 Trainer 以 timestamp 對齊算出（processor warmup
     會讓 cache 與 raw 絕對 index 差固定 offset）。

版本耦合：`collect_rollouts` / `train` 複製自 sb3_contrib 2.7.1 父體並做最小插入；
升級 sb3_contrib 時須同步對照。插入處皆以 `# [AUX]` 標註。
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch as th
from gymnasium import spaces
from torch.nn import functional as F

from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import explained_variance, obs_as_tensor
from stable_baselines3.common.vec_env import VecEnv

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer, MaskableRolloutBuffer
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported

from modules.buffers import AuxMaskableRolloutBuffer
from modules.aux_value_head import OracleSignalLoader, maybe_attach_aux_head


class MaskablePPOWithAux(MaskablePPO):
    """MaskablePPO + auxiliary V* prediction head（flag-gated，baseline 不受影響）。"""

    def __init__(
        self,
        *args,
        aux_hp=None,
        aux_oracle_loader: Optional[OracleSignalLoader] = None,
        aux_oracle_signals_path: Optional[str] = None,
        aux_value_loss_weight: float = 0.05,
        aux_value_normalize: str = "zscore",
        aux_target_cols=("V_short", "V_flat", "V_long"),
        aux_bar_idx_offset: int = 0,
        **kwargs,
    ):
        if aux_oracle_loader is None and aux_oracle_signals_path is None:
            raise ValueError("MaskablePPOWithAux 需要 aux_oracle_loader 或 aux_oracle_signals_path")
        # aux 設定須在 super().__init__ 之前就位（_setup_model 會在 super 內被呼叫）。
        self._aux_hp = aux_hp
        self._aux_oracle_loader = aux_oracle_loader  # Trainer 可預建並傳入（含算 offset），避免重讀 parquet
        self._aux_oracle_signals_path = aux_oracle_signals_path
        self.aux_value_loss_weight = float(aux_value_loss_weight)
        self._aux_value_normalize = aux_value_normalize
        self._aux_target_cols = tuple(aux_target_cols)
        self.aux_bar_idx_offset = int(aux_bar_idx_offset)
        self.oracle_loader: Optional[OracleSignalLoader] = None
        self.aux_value_head = None

        # 強制使用記錄 bar_idx 的 buffer（除非呼叫端已顯式指定）。
        kwargs.setdefault("rollout_buffer_class", AuxMaskableRolloutBuffer)
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()  # 建 policy + optimizer
        # 接 aux head（maybe_attach_aux_head 會把 head 參數 add_param_group 進 optimizer，
        # 並設為 policy 的 submodule → policy.parameters() 含其參數供 grad clip）。
        self.aux_value_head = maybe_attach_aux_head(self.policy, self._aux_hp)
        if self.aux_value_head is None:
            raise RuntimeError(
                "enable_aux_value_head 應為 True 才會使用 MaskablePPOWithAux；"
                "maybe_attach_aux_head 回傳 None。"
            )
        if self._aux_oracle_loader is not None:
            self.oracle_loader = self._aux_oracle_loader
        else:
            self.oracle_loader = OracleSignalLoader(
                parquet_path=self._aux_oracle_signals_path,
                target_cols=self._aux_target_cols,
                normalize=self._aux_value_normalize,
            )

    # ──────────────────────────────────────────────────────────────────────────
    # collect_rollouts：複製 sb3_contrib 2.7.1 父體，僅 [AUX] 處插入 bar_idx 收集
    # ──────────────────────────────────────────────────────────────────────────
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

        while n_steps < n_rollout_steps:
            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                if use_masking:
                    action_masks = get_action_masks(env)
                actions, values, log_probs = self.policy(obs_tensor, action_masks=action_masks)

            actions = actions.cpu().numpy()
            new_obs, rewards, dones, infos = env.step(actions)

            # [AUX] 取每個 env 當前 obs 對應的 bar_idx（env info["step"] = 被 act 的 bar，
            # 即 self._last_obs 的 bar；缺值以 -1 標示，lookup 時自動 NaN-mask）。
            bar_idx = np.array([info.get("step", -1) for info in infos], dtype=np.int64)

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

            rollout_buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs,
                action_masks=action_masks,
                bar_idx=bar_idx,  # [AUX]
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones

        with th.no_grad():
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)

        callback.on_rollout_end()

        return True

    # ──────────────────────────────────────────────────────────────────────────
    # train：複製 sb3_contrib 2.7.1 父體，僅 [AUX] 處加 aux MSE loss 與 logging
    # ──────────────────────────────────────────────────────────────────────────
    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        aux_losses = []          # [AUX]
        aux_valid_fracs = []     # [AUX]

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

                # [AUX] auxiliary V* prediction loss（獨立 head，不動上面的 value_loss）。
                aux_targets_np = self.oracle_loader.lookup(
                    rollout_data.bar_idx + self.aux_bar_idx_offset
                )
                aux_targets = th.as_tensor(aux_targets_np, device=self.device)
                valid_mask = ~th.isnan(aux_targets).any(dim=1)
                n_valid = int(valid_mask.sum().item())
                aux_valid_fracs.append(n_valid / max(1, valid_mask.numel()))
                if n_valid > 0:
                    features = self.policy.extract_features(rollout_data.observations)
                    aux_pred = self.aux_value_head(features)
                    aux_loss = F.mse_loss(aux_pred[valid_mask], aux_targets[valid_mask])
                else:
                    aux_loss = th.zeros((), device=self.device)
                aux_losses.append(aux_loss.item())

                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                    + self.aux_value_loss_weight * aux_loss  # [AUX]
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
        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/aux_loss", np.mean(aux_losses))                # [AUX]
        self.logger.record("train/aux_valid_frac", np.mean(aux_valid_fracs))     # [AUX]
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
