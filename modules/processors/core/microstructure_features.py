"""Microstructure features (V2): high-frequency volume/price-impact proxies.

For 1-min bars without tick-level data, we derive proxies for:
  - volume burst (Z-scored anomalous volume)
  - signed volume / order flow imbalance proxy (using price direction)
  - Kyle's Lambda proxy (price impact per unit volume)
  - short-vs-long volume momentum

These features are gated on the presence of a `Volume` column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters


class MicrostructureFeatures(BaseFeatureGroup):
    """Volume-based microstructure feature group for V2 processor."""

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        if "Volume" not in df.columns:
            return df

        volume = df["Volume"].astype(float)
        close = df["Close"].astype(float)
        ret = close.pct_change().fillna(0.0)
        signed_volume = np.sign(ret) * volume

        # 1. Volume burst Z-score per window
        for w in hp.window_sizes:
            mean_v = volume.rolling(window=w, min_periods=max(5, w // 4)).mean()
            std_v = volume.rolling(window=w, min_periods=max(5, w // 4)).std()
            df[f"Volume_Burst_Z_{w}"] = (volume - mean_v) / std_v.replace(0, np.nan)

        # 2. Order flow imbalance proxy (rolling sum of signed volume / total volume)
        for p in hp.micro_ofi_periods:
            num = signed_volume.rolling(window=p, min_periods=1).sum()
            den = volume.rolling(window=p, min_periods=1).sum().replace(0, np.nan)
            df[f"OFI_Proxy_{p}"] = num / den

        # 3. Kyle's Lambda proxy — price impact per unit volume
        for w in hp.window_sizes:
            num = ret.abs().rolling(window=w, min_periods=max(5, w // 4)).mean()
            den = volume.rolling(window=w, min_periods=max(5, w // 4)).mean().replace(
                0, np.nan
            )
            df[f"Kyle_Lambda_{w}"] = num / den

        # 4. Short vs long volume momentum (log ratio)
        sp, lp = hp.micro_volmom_periods
        short_v = volume.rolling(window=sp, min_periods=1).sum()
        long_v = volume.rolling(window=lp, min_periods=1).sum().replace(0, np.nan)
        df[f"VolMomentum_{sp}_{lp}"] = np.log(short_v / long_v).replace(
            [np.inf, -np.inf], np.nan
        )

        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        defs: list[str] = []
        for w in hp.window_sizes:
            defs.append(f"Volume_Burst_Z_{w}")
        for p in hp.micro_ofi_periods:
            defs.append(f"OFI_Proxy_{p}")
        for w in hp.window_sizes:
            defs.append(f"Kyle_Lambda_{w}")
        sp, lp = hp.micro_volmom_periods
        defs.append(f"VolMomentum_{sp}_{lp}")
        return defs
