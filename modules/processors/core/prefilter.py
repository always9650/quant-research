"""Causal price-series denoising filters (pre-feature preprocessing layer).

Motivation
----------
Every previous experiment computed features (RSI / BB / Returns / Hurst / V4
frequency descriptors) directly on the *raw* OHLC stream. This module inserts an
optional denoising step on the price series **before** feature computation — the
hypothesis being that stripping high-frequency jitter (which carries variance but
no forward signal) raises the IC / oracle-MI of the existing features.

This is distinct from the V4 frequency-domain *feature* families (spectral /
wavelet descriptors that are *added* as new columns). Here the filter rewrites
the input price; the downstream feature set is unchanged.

LEAKAGE RED LINE (non-negotiable)
---------------------------------
Every filter here is **strictly causal**: output[t] depends only on input[<=t].
The classic non-causal variants are deliberately replaced:
  * "HP filter"          → one-sided HP via local-linear-trend Kalman *filter*
                           (the smoother is two-sided and leaks; the filter does not).
  * "FFT low-pass"       → trailing-window rFFT, output = last point of the
                           reconstructed window (never reads bars > t).
  * "wavelet denoise"    → causal à-trous (backward-tap) reconstruction, never
                           `pywt.swt` (centered, leaks).
  * centered MA / SG     → not provided; only trailing forms.

`self_test_leakage()` empirically verifies this: perturbing future samples must
not change any past output. Run it as a unit gate before any IC/MI study —
inflated IC from look-ahead is the #1 way a denoising study lies.

The denoised series feeds **features only**. The trade-execution price and the
forward-return target must always stay raw (enforced by the caller).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

try:  # scipy is available in this env (used across feature_diagnostics)
    from scipy.signal import butter, lfilter
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False

_EPS = 1e-12

# Public registry — every method name accepted by `apply_causal_filter`.
FILTER_METHODS = (
    "none",
    "sma",
    "ema",
    "zlema",
    "kama",
    "butter",
    "supersmoother",
    "median",
    "kalman",
    "hp",          # one-sided (causal) Hodrick-Prescott via LLT Kalman filter
    "wavelet",
    "fft",
)


# ── individual causal filters ────────────────────────────────────────────────

def _sma(x: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(x)
    return s.rolling(window=max(2, window), min_periods=1).mean().to_numpy()


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    s = pd.Series(x)
    return s.ewm(span=max(2, span), adjust=False).mean().to_numpy()


def _zlema(x: np.ndarray, span: int) -> np.ndarray:
    """Zero-lag EMA: EMA of (price + (price - price[lag])), lag=(span-1)//2."""
    span = max(2, span)
    lag = (span - 1) // 2
    s = pd.Series(x)
    de_lagged = s + (s - s.shift(lag))
    de_lagged = de_lagged.fillna(s)  # warmup: fall back to raw
    return de_lagged.ewm(span=span, adjust=False).mean().to_numpy()


def _kama(x: np.ndarray, er_window: int, fast: int = 2, slow: int = 30) -> np.ndarray:
    """Kaufman Adaptive MA — smoothing constant scales with efficiency ratio."""
    er_window = max(2, er_window)
    s = pd.Series(x)
    change = (s - s.shift(er_window)).abs()
    volatility = s.diff().abs().rolling(er_window).sum()
    er = (change / (volatility + _EPS)).fillna(0.0).to_numpy()
    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    out = np.empty_like(x, dtype=float)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = out[t - 1] + sc[t] * (x[t] - out[t - 1])
    return out


def _butter(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    """Causal Butterworth low-pass via one-directional lfilter (NOT filtfilt)."""
    if not _HAS_SCIPY:
        return _ema(x, int(round(1.0 / max(cutoff, 1e-3))))
    cutoff = float(min(max(cutoff, 1e-3), 0.95))
    b, a = butter(order, cutoff, btype="low")
    return lfilter(b, a, x)


def _super_smoother(x: np.ndarray, period: float) -> np.ndarray:
    """Ehlers 2-pole SuperSmoother (causal IIR). Mirrors ehlers_features."""
    a1 = np.exp(-1.414 * np.pi / period)
    b1 = 2.0 * a1 * np.cos(1.414 * np.pi / period)
    c2 = b1
    c3 = -a1 * a1
    c1 = 1.0 - c2 - c3
    if _HAS_SCIPY:
        return lfilter([c1 * 0.5, c1 * 0.5], [1.0, -c2, -c3], x)
    out = np.array(x, dtype=float)
    for t in range(2, len(x)):
        out[t] = c1 * 0.5 * (x[t] + x[t - 1]) + c2 * out[t - 1] + c3 * out[t - 2]
    return out


def _median(x: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(x)
    return s.rolling(window=max(2, window), min_periods=1).median().to_numpy()


def _kalman_local_level(x: np.ndarray, qr_ratio: float) -> np.ndarray:
    """1D local-level Kalman *filter* (forward pass = causal).

    qr_ratio = Q/R (process variance / observation variance). Higher = more
    responsive (less smoothing). R fixed to 1.0 (scale-free for the level state).
    """
    q = float(qr_ratio)
    r = 1.0
    n = len(x)
    out = np.empty(n, dtype=float)
    level = x[0]
    p = 1.0
    for t in range(n):
        # predict
        p = p + q
        # update
        k = p / (p + r)
        level = level + k * (x[t] - level)
        p = (1.0 - k) * p
        out[t] = level
    return out


def _hp_onesided(x: np.ndarray, lam: float) -> np.ndarray:
    """One-sided (causal) Hodrick-Prescott trend via local-linear-trend Kalman.

    The standard HP smoother is two-sided (leaks future). The HP problem is
    equivalent to a local-linear-trend state-space model with signal-to-noise
    1/lambda; the *filtered* (one-step) estimate uses only past data and is the
    causal analogue. State = [level, slope]; observation = level + noise.
    """
    lam = float(lam)
    q = 1.0 / max(lam, 1.0)   # trend (slope) innovation variance
    r = 1.0                   # observation noise variance
    n = len(x)
    out = np.empty(n, dtype=float)
    # state x = [level, slope]; F = [[1,1],[0,1]]; H = [1,0]
    s = np.array([x[0], 0.0], dtype=float)
    P = np.eye(2) * 1e3
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = np.array([[0.0, 0.0], [0.0, q]])
    for t in range(n):
        # predict
        s = F @ s
        P = F @ P @ F.T + Q
        # update with observation z = x[t], H=[1,0]
        y = x[t] - s[0]
        S = P[0, 0] + r
        K = P[:, 0] / S
        s = s + K * y
        P = P - np.outer(K, P[0, :])
        out[t] = s[0]
    return out


def _causal_atrous(x: np.ndarray, h: np.ndarray, levels: int):
    """à-trous (stationary) transform with strictly BACKWARD taps (no look-ahead)."""
    h = np.asarray(h, dtype=float)
    h = h / h.sum()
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


def _wavelet_denoise(x: np.ndarray, levels: int, wavelet: str = "db4") -> np.ndarray:
    """Causal à-trous soft-threshold denoise: reconstruct trend + thresholded details.

    Threshold per level = universal threshold σ·sqrt(2·ln N) estimated from a
    trailing-MAD of that level's detail (causal). Reconstruction =
    approximation[J] + Σ soft_threshold(detail_j). Output stays at price scale.
    """
    try:
        import pywt
        h = pywt.Wavelet(wavelet).dec_lo
    except Exception:  # pragma: no cover — fall back to Haar
        h = np.array([0.5, 0.5])
    levels = max(1, int(levels))
    approx, details = _causal_atrous(x.astype(float), h, levels)
    recon = approx[levels].copy()
    n = len(x)
    win = max(64, n // 50)
    for d in details:
        ds = pd.Series(d)
        mad = ds.abs().rolling(window=win, min_periods=8).median().to_numpy()
        sigma = 1.4826 * mad
        thresh = sigma * np.sqrt(2.0 * np.log(max(2, n)))
        thresh = np.nan_to_num(thresh, nan=0.0)
        # soft threshold
        d_th = np.sign(d) * np.maximum(np.abs(d) - thresh, 0.0)
        recon = recon + d_th
    return recon


def _fft_lowpass(x: np.ndarray, window: int, keep_frac: float) -> np.ndarray:
    """Trailing-window rFFT low-pass; output[t] = last point of reconstructed window.

    Causal: window for bar t is x[t-window+1 : t+1] (only bars <= t). First
    window-1 bars fall back to raw.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    window = max(8, int(window))
    keep_frac = float(min(max(keep_frac, 0.01), 1.0))
    n = len(x)
    out = np.array(x, dtype=float)
    if n < window:
        return out
    swv = sliding_window_view(x.astype(float), window)  # (n-window+1, window)
    n_bins = window // 2 + 1
    n_keep = max(1, int(round(n_bins * keep_frac)))
    # process in row-chunks to bound memory
    chunk = max(2000, 50_000_000 // window)
    for start in range(0, swv.shape[0], chunk):
        stop = min(start + chunk, swv.shape[0])
        w = swv[start:stop].astype(np.float64, copy=True)
        # detrend per-row by subtracting the window mean keeps DC sane
        spec = np.fft.rfft(w, axis=1)
        spec[:, n_keep:] = 0.0
        recon = np.fft.irfft(spec, n=window, axis=1)
        out[start + window - 1 : stop + window - 1] = recon[:, -1]
    return out


# ── public API ────────────────────────────────────────────────────────────────

def apply_causal_filter(
    x: np.ndarray,
    method: str,
    window: int = 20,
    param: float = 0.0,
) -> np.ndarray:
    """Denoise a 1D price series with a strictly-causal filter.

    Parameters
    ----------
    method : one of FILTER_METHODS
    window : primary integer parameter (window / span / period / wavelet level / FFT window)
    param  : secondary float parameter, method-specific:
               butter → cutoff (0..1, ×Nyquist); kalman → Q/R ratio;
               hp → lambda; fft → keep_frac (0..1). Ignored otherwise.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("apply_causal_filter expects a 1D array")
    if len(x) < 3 or method == "none":
        return x.copy()

    if method == "sma":
        return _sma(x, window)
    if method == "ema":
        return _ema(x, window)
    if method == "zlema":
        return _zlema(x, window)
    if method == "kama":
        return _kama(x, window)
    if method == "butter":
        return _butter(x, param if param > 0 else 0.1)
    if method == "supersmoother":
        return _super_smoother(x, float(max(2, window)))
    if method == "median":
        return _median(x, window)
    if method == "kalman":
        return _kalman_local_level(x, param if param > 0 else 0.01)
    if method == "hp":
        return _hp_onesided(x, param if param > 0 else 1600.0)
    if method == "wavelet":
        return _wavelet_denoise(x, window)
    if method == "fft":
        return _fft_lowpass(x, window, param if param > 0 else 0.1)
    raise ValueError(f"unknown filter method: {method!r}")


def prefilter_ohlc(
    df: pd.DataFrame,
    method: str,
    window: int = 20,
    param: float = 0.0,
    cols: str = "close",
) -> pd.DataFrame:
    """Return a copy of `df` with denoised price columns.

    cols = "close" → filter Close only (default; most alpha features are
    Close-derived, keeps it surgical).
    cols = "ohlc"  → filter O/H/L/C independently, then re-impose
    High = max, Low = min over the filtered set so bars stay valid (no
    negative wicks).

    Date / Volume / any other columns pass through untouched.
    """
    if method == "none":
        return df.copy()
    out = df.copy()
    if cols == "close":
        out["Close"] = apply_causal_filter(df["Close"].to_numpy(), method, window, param)
        return out
    if cols == "ohlc":
        for c in ("Open", "High", "Low", "Close"):
            if c in out.columns:
                out[c] = apply_causal_filter(df[c].to_numpy(), method, window, param)
        # re-impose OHLC validity on the filtered bars
        ohlc = [c for c in ("Open", "High", "Low", "Close") if c in out.columns]
        if {"High", "Low"} <= set(ohlc):
            stacked = out[ohlc].to_numpy()
            out["High"] = stacked.max(axis=1)
            out["Low"] = stacked.min(axis=1)
        return out
    raise ValueError(f"prefilter cols must be 'close' or 'ohlc', got {cols!r}")


# ── leakage gate ────────────────────────────────────────────────────────────

def self_test_leakage(verbose: bool = True) -> bool:
    """Empirically verify every filter is causal.

    Build a series, record outputs, then perturb a FUTURE chunk and re-filter.
    Outputs strictly before the perturbation index must be byte-identical. Any
    method that reads the future fails here.
    """
    rng = np.random.default_rng(0)
    n = 2000
    base = 100.0 + np.cumsum(rng.standard_normal(n) * 0.5)
    cut = 1000  # perturb everything at/after this index

    configs = [
        ("sma", 20, 0.0), ("ema", 20, 0.0), ("zlema", 20, 0.0), ("kama", 10, 0.0),
        ("butter", 0, 0.1), ("supersmoother", 20, 0.0), ("median", 11, 0.0),
        ("kalman", 0, 0.01), ("hp", 0, 1600.0), ("wavelet", 4, 0.0), ("fft", 256, 0.1),
    ]
    all_ok = True
    for method, w, p in configs:
        y0 = apply_causal_filter(base, method, w, p)
        perturbed = base.copy()
        perturbed[cut:] += rng.standard_normal(n - cut) * 5.0
        y1 = apply_causal_filter(perturbed, method, w, p)
        # outputs before `cut` must be identical (allow tiny float noise)
        max_diff = float(np.max(np.abs(y0[:cut] - y1[:cut]))) if cut else 0.0
        ok = max_diff < 1e-9
        all_ok = all_ok and ok
        if verbose:
            print(f"  {method:>14} w={w:<5} p={p:<8}  past-max-diff={max_diff:.2e}  "
                  f"{'OK causal' if ok else 'LEAK!!'}")
    if verbose:
        print(f"\nleakage self-test: {'ALL CAUSAL' if all_ok else 'FAILURE — non-causal filter detected'}")
    return all_ok


if __name__ == "__main__":
    self_test_leakage()
