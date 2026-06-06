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
# Per-chunk float budget: chunk_rows = max(2000, _CHUNK_BUDGET // window) keeps the
# (rows × window) copy ≈ 400 MB regardless of window length (W=10080 → ~4900 rows),
# so weekly-scale windows on multi-million-bar series don't blow up memory.
_CHUNK_BUDGET = 50_000_000
_DEFAULT_WINDOWS = [256]


def _windows(hp: Hyperparameters) -> list[int]:
    return list(getattr(hp.data, "spectral_windows", _DEFAULT_WINDOWS))


def _spectral_descriptors(
    returns: np.ndarray, window: int, low_band_cut: float = 0.10, high_band_cut: float = 0.25
) -> dict[str, np.ndarray]:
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
    low_band = valid & (freqs < low_band_cut)
    high_band = freqs >= high_band_cut
    log_nbins = np.log(max(2, int(valid.sum())))

    swv = sliding_window_view(returns, window)  # (n-window+1, window), row i ends at i+window-1
    n_rows = swv.shape[0]
    chunk_rows = max(2000, _CHUNK_BUDGET // window)
    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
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

        drift_on = getattr(hp.data, "enable_spectral_cycle_drift", False)
        drift_win = int(getattr(hp.data, "spectral_drift_window", 240))
        min_p = max(2, drift_win // 4)
        low_band_cut = float(getattr(hp.data, "spectral_low_band", 0.10))
        high_band_cut = float(getattr(hp.data, "spectral_high_band", 0.25))
        for window in _windows(hp):
            d = _spectral_descriptors(returns, int(window), low_band_cut, high_band_cut)
            df[f"Spectral_Entropy_{window}"] = d["entropy"]
            df[f"Spectral_Centroid_{window}"] = d["centroid"]
            df[f"Dominant_Period_{window}"] = d["dom_period"]
            df[f"Band_Power_Ratio_{window}"] = d["band_ratio"]
            if drift_on:
                # Cycle drift/persistence: how much the dominant cycle length and
                # spectral centre wander over the trailing drift window. Both are
                # causal (rolling over already-causal descriptors). High = the
                # market is NOT a fixed-period system (regime/cycle drift).
                dom = pd.Series(d["dom_period"], index=df.index)
                cen = pd.Series(d["centroid"], index=df.index)
                df[f"Cycle_Drift_{window}"] = dom.rolling(
                    window=drift_win, min_periods=min_p
                ).std()
                df[f"Centroid_Drift_{window}"] = cen.rolling(
                    window=drift_win, min_periods=min_p
                ).std()
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        # B4 (audit): Spectral_Entropy / Spectral_Centroid / Dominant_Period demoted —
        # no-power on BTC 1MIN at every horizon×split (max |IC| < 0.01) AND MI ≈ 0
        # (~0.0006 nats), confirmed across window sweep 256/1440/10080. Only Band_Power_Ratio
        # is kept (strongest, cross-split-consistent sign, interpretable trend-vs-noise).
        # compute() still derives all 4 (shared FFT, cheap) so the drift option stays usable.
        # bclass/B4_spectral_demote.md
        drift_on = getattr(hp.data, "enable_spectral_cycle_drift", False)
        cols: list[str] = []
        for window in _windows(hp):
            cols.append(f"Band_Power_Ratio_{window}")
            if drift_on:
                cols.append(f"Cycle_Drift_{window}")
                cols.append(f"Centroid_Drift_{window}")
        return cols
