"""Rolling FFT spectral descriptors (V4 frequency-domain family).

Computes the power spectrum over a TRAILING window ending at bar t (uses only
bars <= t → causal, no look-ahead) and extracts low-dimensional regime
descriptors. Motivated by L-MO05-rev/L-MO06: alpha concentrates in the
low-frequency band while 1MIN is high-frequency-noise dominated, so a
"trending vs choppy" spectral summary is a principled regime signal closely
related to Hurst (a proven strong 6H feature).

Input series = log returns (approximately stationary). Each window is
mean-detrended and Hann-tapered before the rFFT. The DC bin is dropped.

Features per window W:
  Spectral_Entropy_{W}    Shannon entropy of the normalized spectrum, /log(N)
                          → [0,1]. Low = concentrated power (trend/cycle);
                          high = white noise (choppy).
  Spectral_Centroid_{W}   power-weighted mean frequency (0..0.5).
  Dominant_Period_{W}     log2(W / peak_bin) — dominant cycle length in bars.
  Band_Power_Ratio_{W}    log(low-band power / high-band power) — trend vs noise.

Computed in row-chunks to bound memory on multi-million-bar series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters

_EPS = 1e-12
_CHUNK_ROWS = 100_000
_DEFAULT_WINDOWS = [256]


def _windows(hp: Hyperparameters) -> list[int]:
    return list(getattr(hp.data, "spectral_windows", _DEFAULT_WINDOWS))


def _spectral_descriptors(returns: np.ndarray, window: int) -> dict[str, np.ndarray]:
    """Causal rolling-window spectral descriptors. Output aligned to bar index.

    feature[t] uses returns[t-window+1 : t+1]; first window-1 entries are NaN.
    """
    n = returns.size
    out_keys = ("entropy", "centroid", "dom_period", "band_ratio")
    out = {k: np.full(n, np.nan, dtype=float) for k in out_keys}
    if n < window:
        return out

    taper = np.hanning(window)
    n_bins = window // 2 + 1
    freqs = np.fft.rfftfreq(window)  # 0 .. 0.5
    # frequency band masks (drop DC at index 0)
    valid = np.arange(n_bins) >= 1
    low_band = valid & (freqs < 0.10)
    high_band = freqs >= 0.25
    log_nbins = np.log(max(2, int(valid.sum())))

    swv = sliding_window_view(returns, window)  # (n-window+1, window), row i ends at i+window-1
    n_rows = swv.shape[0]
    for start in range(0, n_rows, _CHUNK_ROWS):
        stop = min(start + _CHUNK_ROWS, n_rows)
        w = swv[start:stop].astype(np.float64, copy=True)
        w -= w.mean(axis=1, keepdims=True)
        w *= taper
        power = np.abs(np.fft.rfft(w, axis=1)) ** 2  # (rows, n_bins)
        power[:, 0] = 0.0  # drop DC

        total = power.sum(axis=1, keepdims=True) + _EPS
        p_norm = power / total
        # entropy (only over valid bins)
        pv = p_norm[:, valid]
        ent = -(pv * np.log(pv + _EPS)).sum(axis=1) / log_nbins
        # centroid
        centroid = (p_norm * freqs[None, :]).sum(axis=1)
        # dominant period
        peak_bin = power.argmax(axis=1).clip(min=1)
        dom_period = np.log2(window / peak_bin)
        # band ratio
        low_p = power[:, low_band].sum(axis=1) + _EPS
        high_p = power[:, high_band].sum(axis=1) + _EPS
        band_ratio = np.log(low_p / high_p)

        dst = slice(start + window - 1, stop + window - 1)
        out["entropy"][dst] = ent
        out["centroid"][dst] = centroid
        out["dom_period"][dst] = dom_period
        out["band_ratio"][dst] = band_ratio
    return out


class SpectralFeatures(BaseFeatureGroup):
    """Rolling-FFT regime descriptors over one or more trailing windows."""

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        close = pd.to_numeric(df["Close"], errors="coerce")
        log_ret = np.log(close / close.shift()).replace([np.inf, -np.inf], np.nan)
        returns = log_ret.fillna(0.0).to_numpy(dtype=float)

        for window in _windows(hp):
            d = _spectral_descriptors(returns, int(window))
            df[f"Spectral_Entropy_{window}"] = d["entropy"]
            df[f"Spectral_Centroid_{window}"] = d["centroid"]
            df[f"Dominant_Period_{window}"] = d["dom_period"]
            df[f"Band_Power_Ratio_{window}"] = d["band_ratio"]
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        cols: list[str] = []
        for window in _windows(hp):
            cols.append(f"Spectral_Entropy_{window}")
            cols.append(f"Spectral_Centroid_{window}")
            cols.append(f"Dominant_Period_{window}")
            cols.append(f"Band_Power_Ratio_{window}")
        return cols
