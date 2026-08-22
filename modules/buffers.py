"""modules/buffers.py — MCTS Oracle Phase 2 rollout buffer 擴充。

`AuxMaskableRolloutBuffer` 在 `MaskableRolloutBuffer` 之上額外記錄每筆 transition 的
`bar_idx`（= env `info["step"]`，對應 `_last_obs` 的 bar），供 train() minibatch 時以
`OracleSignalLoader.lookup()` 查 V* target。

設計重點：
  - `bar_idx` 與 obs 同 swap_and_flatten，確保 minibatch random index 完全對齊。
  - 不動父類任何欄位；`enable_aux_value_head=False` 時根本不會用到本類別。
  - `bar_idx` 全程保持 numpy int64（不 to_torch）——OracleSignalLoader.lookup 需 np.ndarray，
    且 bar_idx 是「查表 key」非「可微張量」。

版本耦合：對齊 sb3_contrib 2.7.1 的 MaskableRolloutBuffer.get/_get_samples 結構。
"""

from __future__ import annotations

from typing import Generator, NamedTuple, Optional

import numpy as np
import torch as th
from stable_baselines3.common.vec_env import VecNormalize

from sb3_contrib.common.maskable.buffers import (
    MaskableRolloutBuffer,
    MaskableRolloutBufferSamples,
)


class AuxMaskableRolloutBufferSamples(NamedTuple):
    """MaskableRolloutBufferSamples + bar_idx（numpy，非 torch）。"""

    observations: th.Tensor
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    action_masks: th.Tensor
    bar_idx: np.ndarray


class AuxMaskableRolloutBuffer(MaskableRolloutBuffer):
    """記錄 per-transition bar_idx 的 MaskableRolloutBuffer。"""

    bar_idx: np.ndarray

    def reset(self) -> None:
        super().reset()
        self.bar_idx = np.full((self.buffer_size, self.n_envs), -1, dtype=np.int64)

    def add(self, *args, bar_idx: Optional[np.ndarray] = None, **kwargs) -> None:
        """於 super().add() 遞增 self.pos 之前，先把 bar_idx 寫進當前 slot。"""
        if bar_idx is not None:
            self.bar_idx[self.pos] = np.asarray(bar_idx, dtype=np.int64).reshape((self.n_envs,))
        super().add(*args, **kwargs)

    def get(
        self, batch_size: Optional[int] = None
    ) -> Generator[AuxMaskableRolloutBufferSamples, None, None]:  # type: ignore[override]
        # 在父類 flatten 其餘 tensor（並設 generator_ready=True）之前，先 flatten bar_idx，
        # 確保兩者落在同一個 (buffer_size*n_envs,) index 空間。
        if not self.generator_ready:
            self.bar_idx = self.swap_and_flatten(self.bar_idx)
        yield from super().get(batch_size)

    def _get_samples(  # type: ignore[override]
        self, batch_inds: np.ndarray, env: Optional[VecNormalize] = None
    ) -> AuxMaskableRolloutBufferSamples:
        base: MaskableRolloutBufferSamples = super()._get_samples(batch_inds, env)
        bar_idx = self.bar_idx[batch_inds]  # 已 flatten → (batch,) int64 numpy
        return AuxMaskableRolloutBufferSamples(*base, bar_idx=bar_idx)


class DemoMaskableRolloutBufferSamples(NamedTuple):
    """MaskableRolloutBufferSamples + demo_action（numpy int64；-1 = 無 demo 覆蓋）
    + demo_weight（numpy float32；BC 加權 CE 用，預設 1.0——Stage 5 §8）。"""

    observations: th.Tensor
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    action_masks: th.Tensor
    demo_action: np.ndarray
    demo_weight: np.ndarray


class DemoMaskableRolloutBuffer(MaskableRolloutBuffer):
    """記錄 per-transition demo_action 的 MaskableRolloutBuffer（Stage 4 BC loss 用）。

    結構與 AuxMaskableRolloutBuffer 同慣例：demo_action 與 obs 同 swap_and_flatten，
    minibatch random index 完全對齊；-1 = 該 bar 無 demo（BC loss 排除）。
    """

    demo_action: np.ndarray
    demo_weight: np.ndarray

    def reset(self) -> None:
        super().reset()
        self.demo_action = np.full((self.buffer_size, self.n_envs), -1, dtype=np.int64)
        self.demo_weight = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, *args, demo_action: Optional[np.ndarray] = None,
            demo_weight: Optional[np.ndarray] = None, **kwargs) -> None:
        """於 super().add() 遞增 self.pos 之前，先把 demo_action/weight 寫進當前 slot。"""
        if demo_action is not None:
            self.demo_action[self.pos] = np.asarray(
                demo_action, dtype=np.int64).reshape((self.n_envs,))
        if demo_weight is not None:
            self.demo_weight[self.pos] = np.asarray(
                demo_weight, dtype=np.float32).reshape((self.n_envs,))
        super().add(*args, **kwargs)

    def get(
        self, batch_size: Optional[int] = None
    ) -> Generator[DemoMaskableRolloutBufferSamples, None, None]:  # type: ignore[override]
        if not self.generator_ready:
            self.demo_action = self.swap_and_flatten(self.demo_action)
            self.demo_weight = self.swap_and_flatten(self.demo_weight)
        yield from super().get(batch_size)

    def _get_samples(  # type: ignore[override]
        self, batch_inds: np.ndarray, env: Optional[VecNormalize] = None
    ) -> DemoMaskableRolloutBufferSamples:
        base: MaskableRolloutBufferSamples = super()._get_samples(batch_inds, env)
        demo = self.demo_action[batch_inds]  # 已 flatten → (batch,) int64 numpy
        return DemoMaskableRolloutBufferSamples(
            *base, demo_action=demo, demo_weight=self.demo_weight[batch_inds])
