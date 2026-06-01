"""Aux value-prediction head for MCTS Oracle subproject Phase 2.

This module is self-contained and decoupled from PPO. It exposes two parameterized
primitives that downstream wiring (custom MaskablePPO subclass) imports:

  - AuxValueHead: nn.Module mapping backbone features → V*-target vector
  - OracleSignalLoader: in-memory bar_idx → V* lookup over Phase 1 parquet output

All dims, paths, and normalization schemes flow from NetworkConfig — no hardcoded
schema. This lets Phase 1 schema decisions (target_dim, D, normalize) cascade in
without code change.

Wiring plan (kept here for cross-reference; not implemented):
  1. modules/network.py: after Policy._build(), call `maybe_attach_aux_head(policy, hp)`.
     Aux head consumes the same backbone features as policy/value heads.
  2. modules/maskable_ppo_with_aux.py (TBD): subclass MaskablePPO, override train()
     to add MSE(aux_head(features), V*_targets) to total loss, weighted by
     hp.network.aux_value_loss_weight. Original ppo_loss / vf_loss untouched.
  3. RolloutBuffer extension: track bar_idx alongside obs so V*_targets can be
     queried per minibatch from OracleSignalLoader.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class AuxValueHead(nn.Module):
    """MLP head predicting V*(s) from backbone features.

    Parameters
    ----------
    feature_dim : int
        Input dim from backbone (= d_model for Transformer extractors).
    target_dim : int
        Number of V* values predicted per state. Phase 1 outputs 3 (SHORT/FLAT/LONG).
    hidden_layers : int
        Number of hidden Linear+ReLU+Dropout blocks. 0 = direct linear projection.
    hidden_dim : int
        Width of each hidden layer.
    dropout : float
        Dropout probability between hidden blocks.
    """

    def __init__(
        self,
        feature_dim: int,
        target_dim: int = 3,
        hidden_layers: int = 2,
        hidden_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = feature_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, target_dim))
        self.net = nn.Sequential(*layers)
        self.target_dim = target_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class OracleSignalLoader:
    """Loads Phase 1 V* parquet and serves per-bar_idx target lookup.

    Parameters
    ----------
    parquet_path : str
        Phase 1 output, e.g. BTCUSDT_1min_D60_train.parquet.
        Schema expected: bar_idx, V_short, V_flat, V_long, best_target, certainty.
    target_cols : tuple[str, ...]
        Columns to expose as targets (order = output dim order).
        Default ("V_short", "V_flat", "V_long") matches AuxValueHead target_dim=3.
    normalize : {"none", "zscore", "minmax"}
        Normalization scheme applied to targets at load time. Stats computed on
        the loaded set; stored as `self.norm_stats` so eval splits can reuse.
    norm_stats : dict, optional
        If provided, skip stats computation and use these (for valid/test reuse).
    """

    def __init__(
        self,
        parquet_path: str,
        target_cols: tuple[str, ...] = ("V_short", "V_flat", "V_long"),
        normalize: str = "zscore",
        norm_stats: Optional[dict] = None,
    ):
        import pyarrow.parquet as pq

        path = Path(parquet_path)
        if not path.exists():
            raise FileNotFoundError(f"oracle signals parquet not found: {path}")

        tbl = pq.read_table(str(path), columns=["bar_idx", "ts", *target_cols])
        df = tbl.to_pandas()
        self._bar_idx_to_row = {int(b): i for i, b in enumerate(df["bar_idx"].values)}
        # ts(int64 ns) → bar_idx：供 Trainer 對齊 env current_step 與 oracle 絕對 bar_idx
        # （processor warmup 會砍掉 cache 前緣若干列，兩者存在固定 offset）。
        import pandas as pd  # 局部 import，避免模組頂層耦合

        ts_ns = pd.to_datetime(df["ts"]).astype("int64").to_numpy()
        self._ts_ns_to_bar_idx = {int(t): int(b) for t, b in zip(ts_ns, df["bar_idx"].values)}
        raw = df[list(target_cols)].to_numpy(dtype=np.float32)

        if normalize == "none":
            self._targets = raw
            self.norm_stats = {"mean": 0.0, "std": 1.0}
        elif normalize == "zscore":
            # 用 nan-aware 統計：oracle V* 尾端 lookahead 邊界有少量 NaN，
            # 不可讓其污染 mean/std（否則全表 target 變 NaN）。NaN 列保留為 NaN，
            # 由下游 train() 以 valid_mask 排除。
            if norm_stats is None:
                mu = np.nanmean(raw, axis=0)
                sigma = np.nanstd(raw, axis=0) + 1e-8
                self.norm_stats = {"mean": mu, "std": sigma}
            else:
                self.norm_stats = norm_stats
            self._targets = (raw - self.norm_stats["mean"]) / self.norm_stats["std"]
        elif normalize == "minmax":
            if norm_stats is None:
                lo = np.nanmin(raw, axis=0)
                hi = np.nanmax(raw, axis=0)
                self.norm_stats = {"min": lo, "max": hi}
            else:
                self.norm_stats = norm_stats
            denom = (self.norm_stats["max"] - self.norm_stats["min"]) + 1e-8
            self._targets = (raw - self.norm_stats["min"]) / denom
        else:
            raise ValueError(f"unknown normalize scheme: {normalize}")

        self.target_dim = self._targets.shape[1]
        self.target_cols = target_cols

    def lookup(self, bar_indices: np.ndarray) -> np.ndarray:
        """Vectorized lookup. bar_indices shape (B,) int → targets shape (B, target_dim).

        Missing bar_idx (not in oracle output range due to lookahead trim) returns NaN;
        caller masks these out before MSE.
        """
        out = np.full((len(bar_indices), self.target_dim), np.nan, dtype=np.float32)
        for i, b in enumerate(bar_indices):
            row = self._bar_idx_to_row.get(int(b))
            if row is not None:
                out[i] = self._targets[row]
        return out

    def bar_idx_for_ts(self, ts) -> Optional[int]:
        """以 timestamp 反查 oracle 絕對 bar_idx。

        用於計算 env current_step → oracle bar_idx 的 offset：
        env-train 第 0 列的 ts 對應的 oracle bar_idx 即為 offset。
        ts 接受 pandas.Timestamp / datetime / np.datetime64；找不到回 None。
        """
        import pandas as pd

        key = int(pd.Timestamp(ts).value)  # int64 ns
        return self._ts_ns_to_bar_idx.get(key)

    def __len__(self) -> int:
        return len(self._bar_idx_to_row)


def maybe_attach_aux_head(policy, hp) -> Optional[AuxValueHead]:
    """Factory called from train.py after policy build. Returns None if flag off.

    Reads NetworkConfig fields (all parametrized via params.py):
      enable_aux_value_head, aux_value_target_dim, aux_value_hidden_layers,
      aux_value_hidden_dim, aux_value_dropout.
    """
    nc = hp.network
    if not getattr(nc, "enable_aux_value_head", False):
        return None

    feature_dim = policy.features_extractor.features_dim
    head = AuxValueHead(
        feature_dim=feature_dim,
        target_dim=nc.aux_value_target_dim,
        hidden_layers=nc.aux_value_hidden_layers,
        hidden_dim=nc.aux_value_hidden_dim,
        dropout=nc.aux_value_dropout,
    )
    head = head.to(policy.device)
    policy.aux_value_head = head
    if hasattr(policy, "optimizer"):
        policy.optimizer.add_param_group({"params": head.parameters()})
    return head
