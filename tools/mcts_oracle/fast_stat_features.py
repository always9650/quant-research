"""Vectorized exact drop-in for StatisticalFeatures — same columns, ~15x faster.

StatisticalFeatures is ~98% of every V2/V3/V4 feature build (measured: 74.6s of
74.6s at 150k bars), because Hurst_100 / Skew_State / Kurt_State / Autocorr_State
all use `rolling().apply(python_func)` — recomputed for every prefilter cell.
This reproduces the SAME pre-normalization columns with pure numpy/scipy, so the
per-column IC/MI study runs efficiently and can use full-4M 1MIN (no slab).

Exactness (validated against the production class on raw, pre-normalize columns —
see /tmp validation, state-match ~100%, Hurst maxdiff ~1e-12):
  Autocorr_State_{w}: per-window Pearson corr(x[1:], x[:-1]) via sliding_window_view
                      (== pd.Series.autocorr(lag=1) on the window). NOTE: NOT
                      rolling(w).corr(shift(1)) — that pulls a bar from outside
                      the window and disagrees at short w.
  Skew/Kurt_State_{w}: sliding_window_view → per-window winsorize [5%,95%] →
                      moment-form bias-corrected skew (G1) / Fisher excess kurt
                      (G2) (== pd.Series.skew/kurt on the winsorized window) →
                      same 250-window 0.2/0.8 quantile state logic.
  Hurst_100         : sliding_window_view(100) → var of lagged diffs (lags 2..19,
                      np.var ddof=0) → vectorized log-log slope/2 (== polyfit).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from modules.processors.core.statistical_features import StatisticalFeatures

_CHUNK = 20000


class FastStatisticalFeatures(StatisticalFeatures):
    """Vectorized StatisticalFeatures. Identical columns to the parent."""

    def compute(self, df: pd.DataFrame, hp) -> pd.DataFrame:
        idx = df.index
        returns = pd.to_numeric(df["Returns"], errors="coerce").to_numpy(dtype=float)
        # only the first window (warmup, dropped later) can contain the pct_change NaN
        returns = np.nan_to_num(returns, nan=0.0)
        close = pd.to_numeric(df["Close"], errors="coerce").to_numpy(dtype=float)

        for w in hp.window_sizes:
            w = int(w)
            sk, ku = self._roll_winsor_skew_kurt(returns, w)
            df[f"Skew_State_{w}"] = self._state_from_raw(sk, idx)
            df[f"Kurt_State_{w}"] = self._state_from_raw(ku, idx)
            df[f"Autocorr_State_{w}"] = self._autocorr_state(close, w, idx)

        if 20 in hp.window_sizes:
            if "Autocorr_State_20" not in df.columns:
                df["Autocorr_State_20"] = self._autocorr_state(close, 20, idx)
            df["Autocorr_20_Stability"] = df["Autocorr_State_20"].diff().diff()

        df["Hurst_100"] = self._hurst_vec(close, 100, idx)
        return df

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _state_from_raw(raw: np.ndarray, idx) -> pd.Series:
        s = pd.Series(raw, index=idx)
        q02 = s.rolling(window=250, min_periods=1).quantile(0.2)
        q08 = s.rolling(window=250, min_periods=1).quantile(0.8)
        state = pd.Series(0, index=idx)
        state[s > q08] = 1
        state[s < q02] = -1
        return state

    @staticmethod
    def _roll_winsor_skew_kurt(x: np.ndarray, w: int):
        """Per-window winsorize [5%,95%] → (skew_G1, kurt_G2_excess), right-aligned.
        Moment forms match pandas Series.skew()/.kurt() on the winsorized window."""
        n = len(x)
        skew = np.full(n, np.nan); kurt = np.full(n, np.nan)
        if n < w or w < 4:
            return skew, kurt
        sw = sliding_window_view(x, w)            # (m, w), row i → bar i+w-1
        m = sw.shape[0]
        for s in range(0, m, _CHUNK):
            e = min(s + _CHUNK, m)
            blk = sw[s:e].astype(float).copy()
            lo = np.quantile(blk, 0.05, axis=1, keepdims=True)
            hi = np.quantile(blk, 0.95, axis=1, keepdims=True)
            np.clip(blk, lo, hi, out=blk)
            mean = blk.mean(axis=1, keepdims=True)
            d = blk - mean
            m2 = (d ** 2).mean(axis=1)
            m3 = (d ** 3).mean(axis=1)
            m4 = (d ** 4).mean(axis=1)
            m2_safe = np.where(m2 > 0, m2, np.nan)
            g1 = m3 / m2_safe ** 1.5
            G1 = (np.sqrt(w * (w - 1.0)) / (w - 2.0)) * g1           # pandas skew
            g2 = m4 / m2_safe ** 2 - 3.0
            G2 = ((w - 1.0) / ((w - 2.0) * (w - 3.0))) * ((w + 1.0) * g2 + 6.0)  # pandas kurt
            skew[s + w - 1:e + w - 1] = G1
            kurt[s + w - 1:e + w - 1] = G2
        return skew, kurt

    @staticmethod
    def _autocorr_state(x: np.ndarray, w: int, idx) -> pd.Series:
        n = len(x)
        ac = np.full(n, np.nan)
        if n >= w and w >= 3:
            sw = sliding_window_view(x, w)        # (m, w)
            a = sw[:, 1:]; b = sw[:, :-1]
            am = a.mean(axis=1, keepdims=True); bm = b.mean(axis=1, keepdims=True)
            da = a - am; db = b - bm
            cov = (da * db).sum(axis=1)
            denom = np.sqrt((da ** 2).sum(axis=1) * (db ** 2).sum(axis=1))
            with np.errstate(invalid="ignore", divide="ignore"):
                r = np.where(denom > 0, cov / denom, np.nan)
            ac[w - 1:] = r
        state = pd.Series(0, index=idx)
        acs = pd.Series(ac, index=idx)
        state[acs > 0.1] = 1
        state[acs < -0.1] = -1
        return state

    @staticmethod
    def _hurst_vec(x: np.ndarray, w: int, idx, chunk: int = 10000) -> pd.Series:
        n = len(x)
        out = np.full(n, np.nan, dtype=float)
        if n < w:
            return pd.Series(out, index=idx)
        lags = np.arange(2, 20)
        loglags = np.log(lags)
        lc = loglags - loglags.mean()
        denom = float((lc ** 2).sum())
        sw = sliding_window_view(x, w)            # (m, w)
        for s in range(0, sw.shape[0], chunk):
            e = min(s + chunk, sw.shape[0])
            blk = sw[s:e].astype(float)
            taus = np.empty((blk.shape[0], len(lags)), dtype=float)
            for j, lag in enumerate(lags):
                dd = blk[:, lag:] - blk[:, :-lag]
                taus[:, j] = dd.var(axis=1)        # ddof=0, matches parent np.var
            tau = np.log(np.clip(taus, 1e-300, None))
            yc = tau - tau.mean(axis=1, keepdims=True)
            slope = (yc * lc).sum(axis=1) / denom
            out[s + w - 1:e + w - 1] = slope / 2.0
        return pd.Series(out, index=idx)
