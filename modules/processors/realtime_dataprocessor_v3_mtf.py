"""V3 DataProcessor + Multi-TF Broadcast (V3_MTF).

Extends V3 by appending MultiTFBroadcastFeatures last. Broadcast columns
are pre-normalized at source TF — V3_MTF skips them in the local normalize
stage by extending _NORMALIZE_SKIP_PREFIXES with "MTF_".

Dispatch via hp.data.processor_version='v3_mtf'.
"""

from __future__ import annotations

import pandas as pd

from modules.processors.core.multi_tf_broadcast import (
    DEFAULT_SPECS,
    MultiTFBroadcastFeatures,
)
from modules.processors.realtime_dataprocessor_v3 import (
    RealTimeDataProcessorV3,
    _NORMALIZE_SKIP_PREFIXES as V3_SKIP_PREFIXES,
)

_NORMALIZE_SKIP_PREFIXES = V3_SKIP_PREFIXES + ("MTF_",)


class RealTimeDataProcessorV3MTF(RealTimeDataProcessorV3):
    """V3 + MultiTFBroadcast. enable_mtf_broadcast=True by default."""

    def __init__(self, hp=None):
        super().__init__(hp)
        if getattr(self.hp.data, "enable_mtf_broadcast", True):
            specs = getattr(self.hp.data, "mtf_broadcast_specs", None)
            if specs:
                specs = tuple(tuple(s) for s in specs)
            self.feature_groups.append(MultiTFBroadcastFeatures(specs=specs))
            self._calculate_num_columns()

    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Reuse parent logic but with extended skip prefixes.
        # We monkey-swap the module-level constant at call time by
        # delegating to a custom path: easiest is to inline minimal logic.
        price_cols = ["Open", "High", "Low", "Close"]
        out: dict = {}
        for col in price_cols:
            if col in df.columns:
                out[col] = df[col]

        method = getattr(self.hp.data, "normalize_method", "zscore")
        clip_strategy = getattr(self.hp.data, "clip_strategy", "hard")
        rank_window = getattr(self.hp.data, "long_window_rank", 5000)
        zscore_window = (
            max(self.hp.window_sizes) if self.hp.window_sizes else 20
        )

        for col in df.columns:
            if col in price_cols or col in ("Date", "Volume"):
                continue
            if any(col.startswith(p) for p in _NORMALIZE_SKIP_PREFIXES):
                out[col] = df[col]
                continue
            normalized = self._normalize_one(
                df[col], method, zscore_window, rank_window
            )
            out[col] = self._apply_clip(normalized, clip_strategy)

        df_out = pd.DataFrame(out, index=df.index)
        if "Date" in df.columns:
            df_out["Date"] = df["Date"]
        if "Volume" in df.columns:
            df_out["Volume"] = df["Volume"]
        return df_out
