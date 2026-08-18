"""modules/maskable_ppo_with_kl.py — Stage 3 Phase 2：π₀ warm-start + KL 錨 fine-tune。

`MaskablePPOWithKL` subclass `MaskablePPO`（PROMPT_stage3 §D）：

  - **warm-start**：`kl_init_path`（s3_distill.py 產出的 π₀ zip）的 policy 權重於
    `_setup_model` 載入 self.policy（含 features extractor / pi / vf 頭全部）。
  - **KL 錨**：train() 的 total loss 加 `β · KL(π_θ ‖ π₀)`（π₀ = 凍結副本，
    forward 於同 minibatch obs + 同 action masks；categorical 解析 KL）。
  - TB 記錄：train/kl_to_init（錨距離，>0.5 超帶警報線）、train/grad_norm
    （clip 前全參數 L2，Phase 3 動力學分析用）、train/adv_mean、train/adv_std
    （advantage 退化偵測，對照 Stage 2 −10.8 病理）。

紅線：π₀ 只作行為錨（loss 端）；V*/oracle 值不出現在本模組任何路徑。
版本耦合：`train` 複製自 sb3_contrib 2.7.1 父體並做最小插入（同
`maskable_ppo_with_aux.py` 慣例），插入處以 `# [KL]` 標註。
"""

from __future__ import annotations

import copy

import numpy as np
import torch as th
from gymnasium import spaces
from torch.nn import functional as F

from stable_baselines3.common.utils import explained_variance

from sb3_contrib import MaskablePPO


class MaskablePPOWithKL(MaskablePPO):
    """MaskablePPO + π₀ warm-start + KL(π‖π₀) 錨（flag-gated；kl_init_path 空 = 純父類）。"""

    def __init__(
        self,
        *args,
        kl_init_path: str = "",
        kl_beta: float = 0.1,
        **kwargs,
    ):
        self._kl_init_path = str(kl_init_path or "")
        self.kl_beta = float(kl_beta)
        self._anchor_policy = None
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        if not self._kl_init_path:
            return
        init_model = MaskablePPO.load(self._kl_init_path, device=self.device)
        self.policy.load_state_dict(init_model.policy.state_dict())
        # 凍結錨：深拷貝已載入權重的 policy，永不更新
        self._anchor_policy = copy.deepcopy(self.policy)
        self._anchor_policy.set_training_mode(False)
        for p in self._anchor_policy.parameters():
            p.requires_grad_(False)
        del init_model

    # ──────────────────────────────────────────────────────────────────────────
    # train：複製 sb3_contrib 2.7.1 父體，僅 [KL] 處加錨 loss 與動力學 logging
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
        kl_anchor_vals = []      # [KL]
        grad_norms = []          # [KL] Phase 3 動力學
        adv_means, adv_stds = [], []  # [KL]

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
                adv_means.append(float(advantages.mean().item()))   # [KL] 正規化前
                adv_stds.append(float(advantages.std().item()))     # [KL]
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

                # [KL] 錨 loss：KL(π_θ ‖ π₀) 於同 obs / 同 masks（categorical 解析式）
                if self._anchor_policy is not None and self.kl_beta > 0.0:
                    dist_cur = self.policy.get_distribution(
                        rollout_data.observations,
                        action_masks=rollout_data.action_masks)
                    with th.no_grad():
                        dist_anchor = self._anchor_policy.get_distribution(
                            rollout_data.observations,
                            action_masks=rollout_data.action_masks)
                    kl_anchor = th.distributions.kl_divergence(
                        dist_cur.distribution, dist_anchor.distribution).mean()
                    kl_anchor_vals.append(float(kl_anchor.item()))
                else:
                    kl_anchor = th.zeros((), device=self.device)

                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                    + self.kl_beta * kl_anchor  # [KL]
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
                # [KL] clip 前全參數 grad L2（Phase 3 尖峰計數用）
                with th.no_grad():
                    sq = 0.0
                    for p in self.policy.parameters():
                        if p.grad is not None:
                            sq += float(p.grad.detach().norm(2).item() ** 2)
                    grad_norms.append(sq ** 0.5)
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            if not continue_training:
                break

        self._n_updates += self.n_epochs
        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if kl_anchor_vals:                                            # [KL]
            self.logger.record("train/kl_to_init", np.mean(kl_anchor_vals))
            self.logger.record("train/kl_to_init_max", np.max(kl_anchor_vals))
        if grad_norms:                                                # [KL]
            self.logger.record("train/grad_norm", np.mean(grad_norms))
            self.logger.record("train/grad_norm_max", np.max(grad_norms))
        self.logger.record("train/adv_mean", np.mean(adv_means))      # [KL]
        self.logger.record("train/adv_std", np.mean(adv_stds))        # [KL]
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
