"""Ehlers causal DSP filters (V4 frequency-domain family, leakage-safe).

John Ehlers' digital-signal-processing-for-traders filters are causal IIR
recursions (battle-tested in the quant community). Because they only use
past samples they carry zero look-ahead — the safest entry into the
frequency domain. Implemented with `scipy.signal.lfilter` (C-speed IIR).

The cross-TF study (L-MO05-rev/L-MO06) showed alpha concentrates in the
low-frequency band; 1MIN is high-frequency-noise dominated. The Roofing
filter is a band-pass that strips both the sub-cycle noise (< ss_period)
and the long trend (> hp_period), isolating the tradable cycle band.

Features (all SIGNED, all causal):
  Ehlers_SS_Dist   = (Close - SuperSmoother) / (rolling_std)   trend deviation
  Ehlers_SS_Slope  = SuperSmoother.diff() / (rolling_std)      trend direction
  Ehlers_Roofing   = Roofing(Close) / (rolling_std)            band-pass cycle
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters

_EPS = 1e-9


def _super_smoother_coeffs(period: float) -> tuple[list[float], list[float]]:
    """2-pole SuperSmoother as (b, a) for scipy.signal.lfilter."""
    a1 = np.exp(-1.414 * np.pi / period)
    b1 = 2.0 * a1 * np.cos(1.414 * np.pi / period)
    c2 = b1
    c3 = -a1 * a1
    c1 = 1.0 - c2 - c3
    # input pre-average (x[t]+x[t-1])/2 folded into the FIR numerator
    b = [c1 * 0.5, c1 * 0.5]
    a = [1.0, -c2, -c3]
    return b, a


def _high_pass_coeffs(period: float) -> tuple[list[float], list[float]]:
    """Ehlers 2-pole high-pass as (b, a)."""
    angle = 0.707 * 2.0 * np.pi / period
    alpha1 = (np.cos(angle) + np.sin(angle) - 1.0) / np.cos(angle)
    k = (1.0 - alpha1 / 2.0) ** 2
    b = [k, -2.0 * k, k]
    a = [1.0, -2.0 * (1.0 - alpha1), (1.0 - alpha1) ** 2]
    return b, a


def _super_smoother(x: np.ndarray, period: float) -> np.ndarray:
    b, a = _super_smoother_coeffs(period)
    return lfilter(b, a, x)


def _roofing(x: np.ndarray, hp_period: float, ss_period: float) -> np.ndarray:
    b_hp, a_hp = _high_pass_coeffs(hp_period)
    hp = lfilter(b_hp, a_hp, x)
    return _super_smoother(hp, ss_period)


class EhlersFeatures(BaseFeatureGroup):
    """Causal SuperSmoother trend + Roofing band-pass cycle features."""

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        ss_period = float(getattr(hp.data, "ehlers_ss_period", 10))
        hp_period = float(getattr(hp.data, "ehlers_hp_period", 48))
        norm_win = int(getattr(hp.data, "ehlers_norm_window", 100))

        close = pd.to_numeric(df["Close"], errors="coerce").to_numpy(dtype=float)
        close = np.nan_to_num(close, nan=np.nanmean(close) if np.isfinite(close).any() else 0.0)

        ss = _super_smoother(close, ss_period)
        roof = _roofing(close, hp_period, ss_period)

        ss_s = pd.Series(ss, index=df.index)
        roof_s = pd.Series(roof, index=df.index)

        roll_std = (
            pd.Series(close, index=df.index)
            .rolling(window=norm_win, min_periods=max(2, norm_win // 4))
            .std()
        )
        denom = roll_std + _EPS

        df["Ehlers_SS_Dist"] = ((pd.Series(close, index=df.index) - ss_s) / denom)
        df["Ehlers_SS_Slope"] = (ss_s.diff() / denom)
        # Roofing already detrended → normalize by its own rolling std.
        roof_std = roof_s.rolling(window=norm_win, min_periods=max(2, norm_win // 4)).std()
        df["Ehlers_Roofing"] = (roof_s / (roof_std + _EPS))

        for col in ("Ehlers_SS_Dist", "Ehlers_SS_Slope", "Ehlers_Roofing"):
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        return ["Ehlers_SS_Dist", "Ehlers_SS_Slope", "Ehlers_Roofing"]
