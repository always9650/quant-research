"""Signed, volatility/structure-normalized features (V4).

Implements the three *signed* feature families explicitly recommended but
never built in `autoresearch/feature_diag/.../v2_vs_v3_comparison.md` §7.3.
Each is SIGNED (unlike MS_Range which is unsigned → all no_power) and is a
genuinely new transform (not an HLC3 mirror of an existing Close feature):

  1. ATRNormReturn_{p}  = (Close_t - Close_{t-p}) / (ATR_p · sqrt(p))
        Volatility-standardized directional momentum. Dividing the p-bar
        signed move by the random-walk-scaled typical range makes the
        feature comparable across regimes and horizons.
  2. WickAsym          = ((High - max(O,C)) - (min(O,C) - Low)) / (High - Low)
        Per-bar intrabar attack/defense imbalance, bounded ~[-1, 1]. The
        existing Upper_/Lower_Shadow rank(pct) features destroy this sign;
        this keeps it. WickAsym_{w} = rolling mean over window w.
  3. VWDirMom_{p}       = rolling_mean_p( sign(Return_1) · Volume_z )
        Volume-weighted directional momentum (量價同向). Volume-gated:
        only emitted when a Volume column is present.

All features are computed causally (only past/current bars) and are
normalized downstream by the V4 processor's `_normalize_features`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters

_EPS = 1e-9
_DEFAULT_PERIODS = [5, 30, 240, 1440]


def _periods(hp: Hyperparameters) -> list[int]:
    return list(getattr(hp.data, "signed_structure_periods", _DEFAULT_PERIODS))


class SignedStructureFeatures(BaseFeatureGroup):
    """Emit ATR-normalized returns, signed wick asymmetry, volume-weighted momentum."""

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        periods = _periods(hp)

        # True range → per-period ATR (reuse precomputed TR pieces if absent).
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift()).abs()
        low_close = (df["Low"] - df["Close"].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

        for p in periods:
            atr_p = true_range.rolling(window=p, min_periods=max(2, p // 4)).mean()
            scale = atr_p * np.sqrt(p) + _EPS
            signed_move = df["Close"] - df["Close"].shift(p)
            df[f"ATRNormReturn_{p}"] = (signed_move / scale).replace(
                [np.inf, -np.inf], np.nan
            )

        # Signed wick asymmetry (single bar) + smoothed versions.
        upper_wick = df["High"] - df[["Open", "Close"]].max(axis=1)
        lower_wick = df[["Open", "Close"]].min(axis=1) - df["Low"]
        rng = (df["High"] - df["Low"]).replace(0, np.nan)
        wick = ((upper_wick - lower_wick) / rng).replace([np.inf, -np.inf], np.nan)
        df["WickAsym"] = wick
        for w in hp.window_sizes:
            df[f"WickAsym_{w}"] = wick.rolling(window=w, min_periods=max(2, w // 4)).mean()

        # Volume-weighted directional momentum (gated on Volume presence).
        if "Volume" in df.columns:
            ret1 = df["Close"].pct_change()
            vol = pd.to_numeric(df["Volume"], errors="coerce")
            vz_win = int(getattr(hp.data, "signed_volume_z_window", 240))
            vz_clip = float(getattr(hp.data, "signed_volume_z_clip", 5.0))
            vol_mean = vol.rolling(window=vz_win, min_periods=20).mean()
            vol_std = vol.rolling(window=vz_win, min_periods=20).std()
            vol_z = ((vol - vol_mean) / (vol_std + _EPS)).clip(-vz_clip, vz_clip)
            signed_vol = np.sign(ret1) * vol_z
            for p in periods:
                df[f"VWDirMom_{p}"] = signed_vol.rolling(
                    window=p, min_periods=max(2, p // 4)
                ).mean()

        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        periods = _periods(hp)
        cols: list[str] = [f"ATRNormReturn_{p}" for p in periods]
        cols.append("WickAsym")
        cols.extend(f"WickAsym_{w}" for w in hp.window_sizes)
        if getattr(hp.data, "enable_data_volume", False):
            cols.extend(f"VWDirMom_{p}" for p in periods)
        return cols
