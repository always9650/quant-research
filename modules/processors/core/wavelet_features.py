"""Causal à-trous wavelet multi-resolution decomposition (V4 frequency family).

This is the principled generalization of the proven MTF broadcast: MTF
resamples to higher TFs (a crude low-pass), whereas a wavelet MRA decomposes
the 1MIN series into frequency bands directly. Per L-MO05-rev/L-MO06 the
tradable alpha lives in the lower-frequency bands; the approximation slope is
a denoised trend and the per-level detail energies summarize each band.

LEAKAGE SAFETY — the à-trous (stationary) transform is implemented with
strictly BACKWARD filter taps:

    A_j[t] = Σ_k h[k] · A_{j-1}[t - k·2^{j-1}]

so the coefficient at time t depends only on samples <= t. Standard
`pywt.swt` uses symmetric (centered) filters that read future samples — we
deliberately avoid it. We reuse the wavelet's lowpass decomposition filter
`dec_lo` (via PyWavelets) but apply it causally.

Features (J = wavelet_levels):
  Wavelet_D{j}          signed detail (band-pass) value, rolling-std normalized
  Wavelet_D{j}_Energy   rolling mean of detail^2 — per-band volatility/regime
  Wavelet_AppSlope      diff of the final approximation (denoised log-price
                        trend direction) — SIGNED low-frequency momentum
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pywt

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters

_EPS = 1e-9


def _causal_atrous(x: np.ndarray, h: np.ndarray, levels: int):
    """Return (approximations[0..J], details[1..J]) using backward taps only."""
    h = np.asarray(h, dtype=float)
    h = h / h.sum()  # unit DC gain → approximation stays at signal scale
    approx = [x.astype(float, copy=True)]
    details: list[np.ndarray] = []
    for j in range(1, levels + 1):
        dil = 2 ** (j - 1)
        a_prev = approx[j - 1]
        acc = np.zeros_like(a_prev)
        for k, hk in enumerate(h):
            shift = k * dil
            if shift == 0:
                acc += hk * a_prev
            else:
                shifted = np.concatenate(
                    [np.full(shift, a_prev[0], dtype=float), a_prev[:-shift]]
                )
                acc += hk * shifted
        approx.append(acc)
        details.append(a_prev - acc)
    return approx, details


class WaveletFeatures(BaseFeatureGroup):
    """Causal à-trous MRA: per-level signed details, band energies, trend slope."""

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        name = str(getattr(hp.data, "wavelet_name", "db4"))
        levels = int(getattr(hp.data, "wavelet_levels", 4))
        ewin = int(getattr(hp.data, "wavelet_energy_window", 60))
        norm_win = int(getattr(hp.data, "wavelet_norm_window", 100))

        close = pd.to_numeric(df["Close"], errors="coerce")
        log_price = np.log(close.clip(lower=_EPS)).to_numpy(dtype=float)
        log_price = np.nan_to_num(log_price, nan=np.nanmean(log_price))

        h = pywt.Wavelet(name).dec_lo
        approx, details = _causal_atrous(log_price, h, levels)

        for j in range(1, levels + 1):
            d_series = pd.Series(details[j - 1], index=df.index)
            d_std = d_series.rolling(window=norm_win, min_periods=max(2, norm_win // 4)).std()
            df[f"Wavelet_D{j}"] = (d_series / (d_std + _EPS)).replace(
                [np.inf, -np.inf], np.nan
            )
            energy = (d_series ** 2).rolling(
                window=ewin, min_periods=max(2, ewin // 4)
            ).mean()
            df[f"Wavelet_D{j}_Energy"] = energy

        app_slope = pd.Series(approx[levels], index=df.index).diff()
        df["Wavelet_AppSlope"] = app_slope
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        levels = int(getattr(hp.data, "wavelet_levels", 4))
        cols: list[str] = []
        for j in range(1, levels + 1):
            cols.append(f"Wavelet_D{j}")
            cols.append(f"Wavelet_D{j}_Energy")
        cols.append("Wavelet_AppSlope")
        return cols
