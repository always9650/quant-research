import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Type, Union, Dict, List, Optional

import numpy as np
import gymnasium as gym


# ── Observation finiteness guard ────────────────────────────────────────────────
# 上游 processor 的 std=0 視窗、跨資料缺口的 pct_change、或 unrealized_pnl 邊界可能
# 產生 NaN/inf。單一 NaN 觀測會毒化整個 batch 梯度 → policy 靜默崩潰且難以 debug。
# 此處在 extractor 入口攔截：偵測到非有限值時「記錄一次警告」（不靜默吞掉，方便追溯
# 上游資料問題，見 audit B9），再以 0 取代後繼續。
_NANGUARD_WARNED: set = set()


def _guard_finite(x: torch.Tensor, source: str) -> torch.Tensor:
    if not torch.isfinite(x).all():
        if source not in _NANGUARD_WARNED:
            _NANGUARD_WARNED.add(source)
            n_bad = int((~torch.isfinite(x)).sum().item())
            warnings.warn(
                f"[NaNGuard] {source}: 偵測到 {n_bad} 個非有限觀測值，已以 0 取代"
                f"（此 source 後續警告抑制）。請追查上游特徵 NaN/inf 來源。"
            )
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.distributions import CategoricalDistribution, DiagGaussianDistribution, MultiCategoricalDistribution
from stable_baselines3.common.utils import get_device
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy


# ══════════════════════════════════════════════════════════════════════════════
# Positional Encoding
# ══════════════════════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    """
    為 Transformer 序列輸入添加位置編碼。
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): 輸入張量 (batch_size, sequence_length, d_model)。
        Returns:
            torch.Tensor: 添加位置編碼後的張量。
        """
        x = x + self.pe[:, :x.size(1)]
        return x


# ══════════════════════════════════════════════════════════════════════════════
# Single-target Feature Extractors
# ══════════════════════════════════════════════════════════════════════════════

class TransformerFeaturesExtractor(BaseFeaturesExtractor):
    """
    基於 Transformer 架構的特徵提取器。
    適用於處理序列數據，例如時間序列特徵。
    輸入形狀為 (batch_size, n_step, feature_dim)。

    pooling_mode:
      "mean" — 時序平均池化（預設）
      "last" — 取最後時間步輸出（最新資訊優先）
      "cls"  — 前置可學習 CLS token，取其輸出
    norm_first:
      False — Post-LayerNorm（原始 Transformer）
      True  — Pre-LayerNorm（GPT-2 style，深層訓練更穩定）
    """
    def __init__(self, observation_space: gym.Space, num_encoder_layers: int = 6,
                 d_model: int = 256, nhead: int = 8, dim_feedforward: int = 512,
                 dropout_rate: float = 0.1, pooling_mode: str = "mean", norm_first: bool = True):
        super().__init__(observation_space, features_dim=d_model)

        assert isinstance(observation_space, gym.spaces.Box), \
            "TransformerFeaturesExtractor 僅支持 Box 觀察空間。"
        assert len(observation_space.shape) == 2, \
            "觀察空間形狀應為 (n_step, feature_dim)。"
        assert pooling_mode in ("mean", "last", "cls"), \
            f"pooling_mode 必須為 'mean'、'last' 或 'cls'，收到 '{pooling_mode}'。"

        n_step, feature_dim = observation_space.shape
        self.n_step = n_step
        self.feature_dim = feature_dim
        self.d_model = d_model
        self.pooling_mode = pooling_mode

        self.input_projection = nn.Linear(feature_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        cls_extra = 1 if pooling_mode == "cls" else 0
        self.positional_encoding = PositionalEncoding(d_model, max_len=n_step + cls_extra)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout_rate, batch_first=True, norm_first=norm_first
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        if pooling_mode == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        observations = _guard_finite(observations, "TransformerFeaturesExtractor")
        x = self.input_norm(self.input_projection(observations))  # (B, T, d_model)
        if self.pooling_mode == "cls":
            cls = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat([cls, x], dim=1)             # (B, T+1, d_model)
        x = self.positional_encoding(x)
        x = self.transformer_encoder(x)
        if self.pooling_mode == "last":
            return x[:, -1, :]                         # (B, d_model)
        elif self.pooling_mode == "cls":
            return x[:, 0, :]                          # (B, d_model)
        else:
            return x.mean(dim=1)                       # (B, d_model)


class LSTMFeaturesExtractor(BaseFeaturesExtractor):
    """
    基於 LSTM 架構的特徵提取器。
    輸入形狀為 (batch_size, n_step, feature_dim)。
    """
    def __init__(self, observation_space: gym.Space,
                 hidden_size: int = 256, num_layers: int = 2, dropout_rate: float = 0.2):
        super().__init__(observation_space, features_dim=hidden_size)

        assert isinstance(observation_space, gym.spaces.Box), \
            "LSTMFeaturesExtractor 僅支持 Box 觀察空間。"
        assert len(observation_space.shape) == 2, \
            "觀察空間形狀應為 (n_step, feature_dim)。"

        n_step, feature_dim = observation_space.shape
        self.n_step = n_step
        self.feature_dim = feature_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        observations = _guard_finite(observations, "LSTMFeaturesExtractor")
        lstm_out, (h_n, c_n) = self.lstm(observations)
        last_hidden_state = h_n[-1]
        last_hidden_state = self.dropout(last_hidden_state)
        return last_hidden_state


# ══════════════════════════════════════════════════════════════════════════════
# Multi-target Feature Extractor (Transformer3D)
# ══════════════════════════════════════════════════════════════════════════════

class Transformer3DFeaturesExtractor(BaseFeaturesExtractor):
    """
    兩階段 Attention 特徵提取器，適用於 MultiTargetEnv。
    觀察空間形狀：(M, T, F)。

    Stage 1 — Temporal Attention：對每個 target 的時間序列做 Transformer，
              依 pooling_mode 聚合 → (B, M, d_model)。
    Stage 2 — Cross-Asset Attention：跨 target 做 MHA，捕捉標的物互動，
              輸出 (B, M, d_model)。

    features_dim = M * d_model（輸出 flatten，由 MultiTargetActorCriticPolicy 再 view 回 (B, M, d_model)）。

    pooling_mode: Stage 1 時序聚合方式 — "mean"、"last"、"cls"
    norm_first:   False=Post-LN（原始 Transformer）；True=Pre-LN（GPT-2 style）
    """
    def __init__(
        self,
        observation_space: gym.Space,
        num_encoder_layers: int = 3,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 256,
        dropout_rate: float = 0.1,
        num_cross_layers: int = 2,
        pooling_mode: str = "mean",
        norm_first: bool = True,
    ):
        assert isinstance(observation_space, gym.spaces.Box), \
            "Transformer3DFeaturesExtractor 僅支持 Box 觀察空間。"
        assert len(observation_space.shape) == 3, \
            "觀察空間形狀應為 (M, T, F)。"
        assert pooling_mode in ("mean", "last", "cls"), \
            f"pooling_mode 必須為 'mean'、'last' 或 'cls'，收到 '{pooling_mode}'。"

        M, T, F = observation_space.shape
        self.M = M
        self.T = T
        self.F = F
        self.d_model = d_model
        self.pooling_mode = pooling_mode

        features_dim = M * d_model
        super().__init__(observation_space, features_dim=features_dim)

        # Stage 1: temporal per-target
        self.input_projection = nn.Linear(F, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        cls_extra = 1 if pooling_mode == "cls" else 0
        self.positional_encoding = PositionalEncoding(d_model, max_len=T + cls_extra)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout_rate, batch_first=True, norm_first=norm_first
        )
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=num_encoder_layers)

        if pooling_mode == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        # Stage 2: cross-asset
        cross_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout_rate, batch_first=True, norm_first=norm_first
        )
        self.cross_encoder = nn.TransformerEncoder(cross_layer, num_layers=num_cross_layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Args:
            observations: (B, M, T, F)
        Returns:
            (B, M * d_model) — flattened per-target features
        """
        observations = _guard_finite(observations, "Transformer3DFeaturesExtractor")
        B, M, T, F = observations.shape

        # Stage 1: (B*M, T, F) → (B*M, d_model) → (B, M, d_model)
        x = observations.view(B * M, T, F)
        x = self.input_norm(self.input_projection(x))  # (B*M, T, d_model)
        if self.pooling_mode == "cls":
            cls = self.cls_token.expand(B * M, -1, -1)
            x = torch.cat([cls, x], dim=1)        # (B*M, T+1, d_model)
        x = self.positional_encoding(x)
        x = self.temporal_encoder(x)              # (B*M, T[+1], d_model)
        if self.pooling_mode == "last":
            x = x[:, -1, :]                       # (B*M, d_model)
        elif self.pooling_mode == "cls":
            x = x[:, 0, :]                        # (B*M, d_model)
        else:
            x = x.mean(dim=1)                     # (B*M, d_model)
        x = x.view(B, M, self.d_model)            # (B, M, d_model)

        # Stage 2: cross-asset attention
        x = self.cross_encoder(x)                 # (B, M, d_model)

        return x.view(B, M * self.d_model)        # (B, M*d_model)


# ══════════════════════════════════════════════════════════════════════════════
# Single-target Policy (MaskablePPO, MultiDiscrete)
# ══════════════════════════════════════════════════════════════════════════════

class CustomActorCriticPolicy(MaskableActorCriticPolicy):
    """
    自定義的 Actor-Critic 策略，使用 Transformer 或 LSTM 作為特徵提取器。
    支援 MultiDiscrete action space（single 系列的 [3] 或 [3, N_lev]）。
    """
    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule,
        *args,
        **kwargs,
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            *args,
            **kwargs,
        )
        # MaskableActorCriticPolicy 已原生支援 Discrete 與 MultiDiscrete。
        # Box 空間不常見，保留備用。
        if isinstance(action_space, gym.spaces.Box):
            self.action_dist = DiagGaussianDistribution(action_space.shape[0])


# ══════════════════════════════════════════════════════════════════════════════
# Multi-target Policy (MaskablePPO / PPO, MultiDiscrete with M head)
# ══════════════════════════════════════════════════════════════════════════════

class _MultiHeadActionNet(nn.Module):
    """
    Attention-based action logits producer for multi-target modes.
    Input: (B, M*d_model) flat features from Transformer3D.
    Output: flat logits (B, sum_nvec) aligned with MultiDiscrete.
    """
    def __init__(self, M: int, d_model: int, has_action: bool, has_leverage: bool, n_lev: int = 0):
        super().__init__()
        self.M = M
        self.d_model = d_model
        self.target_head = nn.Linear(d_model, 1)
        self.action_head = nn.Linear(d_model, 3) if has_action else None
        self.leverage_head = nn.Linear(d_model, n_lev) if has_leverage else None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        B = features.shape[0]
        x = features.view(B, self.M, self.d_model)          # (B, M, d)
        target_logits = self.target_head(x).squeeze(-1)      # (B, M)
        target_probs = torch.softmax(target_logits, dim=-1)  # (B, M)
        soft_ctx = (target_probs.unsqueeze(-1) * x).sum(dim=1)  # (B, d)
        heads = [target_logits]
        if self.action_head is not None:
            heads.append(self.action_head(soft_ctx))         # (B, 3)
        if self.leverage_head is not None:
            heads.append(self.leverage_head(soft_ctx))       # (B, N_lev)
        return torch.cat(heads, dim=-1)


class _GlobalMeanValueNet(nn.Module):
    """Global mean pool over M targets then project to scalar value."""
    def __init__(self, M: int, d_model: int):
        super().__init__()
        self.M = M
        self.d_model = d_model
        self.linear = nn.Linear(d_model, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        B = features.shape[0]
        x = features.view(B, self.M, self.d_model).mean(dim=1)  # (B, d)
        return self.linear(x)                                    # (B, 1)


class _IdentityMlpExtractor(nn.Module):
    """Thin shim satisfying SB3's mlp_extractor interface (latent_dim_pi/vf)."""
    def __init__(self, d_model: int):
        super().__init__()
        self.latent_dim_pi = d_model
        self.latent_dim_vf = d_model

    def forward(self, features: torch.Tensor):
        return features, features


class MultiTargetActorCriticPolicy(MaskableActorCriticPolicy):
    """
    多標的物 Actor-Critic 策略。配合 Transformer3DFeaturesExtractor 使用。
    features shape: (B, M * d_model) → custom multi-head nets.

    Heads 依 nvec 動態建立：
      nvec = [m]            → target head only          (multi_long)
      nvec = [m, 3]         → target + action heads     (multi_longShort)
      nvec = [m, N_lev]     → target + leverage heads   (multi_long_leverage)
      nvec = [m, 3, N_lev]  → target + action + lev     (multi_longShort_leverage)

    Value head: global mean pool → Linear。
    SB3 standard forward/evaluate_actions/predict all work unchanged.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule,
        *args,
        m_target: int = 1,
        d_model: int = 128,
        **kwargs,
    ):
        self._m_target = m_target
        self._d_model = d_model
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            *args,
            **kwargs,
        )

    def _build_mlp_extractor(self) -> None:
        # Replace SB3's MlpExtractor with identity; latent_dim_pi/vf = d_model
        # so that _build() creates correctly-sized interim action_net/value_net
        # before we swap them out below.
        self.mlp_extractor = _IdentityMlpExtractor(self._d_model)

    def _build(self, lr_schedule) -> None:
        # Let parent create default action_net/value_net (and optimizer)
        super()._build(lr_schedule)

        if isinstance(self.action_space, gym.spaces.MultiDiscrete):
            nvec = list(self.action_space.nvec)
        else:
            nvec = [self.action_space.n]

        M, d = self._m_target, self._d_model
        has_action = len(nvec) >= 2 and nvec[1] == 3
        lev_idx = 2 if has_action else 1
        has_leverage = len(nvec) > lev_idx
        n_lev = nvec[lev_idx] if has_leverage else 0

        # Replace with attention-based multi-head nets
        self.action_net = _MultiHeadActionNet(M, d, has_action, has_leverage, n_lev)
        self.value_net = _GlobalMeanValueNet(M, d)


# ══════════════════════════════════════════════════════════════════════════════
# 範例使用
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import numpy as np

    n_step = 10
    feature_dim = 5
    num_actions = 3

    observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(n_step, feature_dim), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([num_actions])

    print("\n--- 測試 TransformerFeaturesExtractor + CustomActorCriticPolicy ---")
    transformer_policy = CustomActorCriticPolicy(
        observation_space=observation_space,
        action_space=action_space,
        lr_schedule=lambda _: 1e-3,
        features_extractor_class=TransformerFeaturesExtractor,
        features_extractor_kwargs=dict(num_encoder_layers=2, d_model=128, nhead=4, dim_feedforward=256, dropout_rate=0.1),
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
    )

    dummy_obs = torch.randn(1, n_step, feature_dim)
    actions, values, log_prob = transformer_policy.forward(dummy_obs)
    print(f"actions: {actions.shape}, values: {values.shape}, log_prob: {log_prob.shape}")

    print("\n--- 測試 Transformer3DFeaturesExtractor + MultiTargetActorCriticPolicy ---")
    M, T, F = 4, 10, 5
    multi_obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(M, T, F), dtype=np.float32)
    multi_action_space = gym.spaces.MultiDiscrete([M, 3])  # multi_longShort

    multi_policy = MultiTargetActorCriticPolicy(
        observation_space=multi_obs_space,
        action_space=multi_action_space,
        lr_schedule=lambda _: 1e-3,
        features_extractor_class=Transformer3DFeaturesExtractor,
        features_extractor_kwargs=dict(num_encoder_layers=2, d_model=128, nhead=4, dim_feedforward=256, dropout_rate=0.1),
        m_target=M,
        d_model=128,
    )

    dummy_multi_obs = torch.randn(2, M, T, F)
    actions_m, values_m, log_prob_m = multi_policy.forward(dummy_multi_obs)
    print(f"actions: {actions_m.shape}, values: {values_m.shape}, log_prob: {log_prob_m.shape}")
