"""Leakage unit test for V4 signed + frequency-domain feature groups.

The #1 correctness risk of frequency-domain features is look-ahead: a value
at bar t must depend ONLY on bars <= t. We verify this by the truncation
invariant:

    feature_full[t]  ==  feature_on(series[:t+1])[t]

for several probe points t. If a feature peeks into the future, truncating
the series after t changes its value at t and the assertion fails.

Run:
    uv run python tools/feature_diagnostics/test_v4_frequency_leakage.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.params import Hyperparameters  # noqa: E402
from modules.processors.core.ehlers_features import EhlersFeatures  # noqa: E402
from modules.processors.core.signed_structure_features import (  # noqa: E402
    SignedStructureFeatures,
)
from modules.processors.core.spectral_features import SpectralFeatures  # noqa: E402
from modules.processors.core.wavelet_features import WaveletFeatures  # noqa: E402


def _synthetic_ohlc(n: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.001, n)
    close = 100.0 * np.exp(np.cumsum(ret))
    high = close * (1 + np.abs(rng.normal(0, 0.0008, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.0008, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    vol = rng.lognormal(3.0, 0.5, n)
    dates = pd.date_range("2021-01-01", periods=n, freq="1min")
    return pd.DataFrame(
        {"Date": dates, "Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}
    )


def _check_group(group, hp, df, probes, tol=1e-6) -> list[str]:
    """Return list of (feature) names that LEAK (mismatch on truncation)."""
    full = group.compute(df.copy(), hp)
    feat_cols = group.get_feature_definitions(hp)
    feat_cols = [c for c in feat_cols if c in full.columns]
    leaks: list[str] = []
    for t in probes:
        trunc = group.compute(df.iloc[: t + 1].copy(), hp)
        for col in feat_cols:
            a = full[col].iloc[t]
            b = trunc[col].iloc[t]
            if pd.isna(a) and pd.isna(b):
                continue
            if not np.isfinite(a) or not np.isfinite(b):
                continue
            denom = max(1.0, abs(a), abs(b))
            if abs(a - b) / denom > tol:
                leaks.append(f"{col}@t={t} full={a:.6g} trunc={b:.6g}")
    return leaks


def main() -> int:
    n = 3000
    df = _synthetic_ohlc(n)
    hp = Hyperparameters()
    # keep probes well past the longest lookback (spectral 256, signed 1440 -> use shorter for test)
    hp.data.signed_structure_periods = [5, 30, 240]
    hp.data.spectral_windows = [128]
    hp.data.wavelet_levels = 4
    hp.data.enable_data_volume = True
    probes = [1500, 2000, 2500, 2900]

    groups = {
        "SignedStructure": SignedStructureFeatures(),
        "Ehlers": EhlersFeatures(),
        "Spectral": SpectralFeatures(),
        "Wavelet": WaveletFeatures(),
    }

    all_ok = True
    for name, g in groups.items():
        leaks = _check_group(g, hp, df, probes)
        if leaks:
            all_ok = False
            print(f"[FAIL] {name}: {len(leaks)} leaking value(s)")
            for s in leaks[:8]:
                print(f"        {s}")
        else:
            print(f"[PASS] {name}: causal (no look-ahead at {probes})")

    print("\nRESULT:", "ALL CAUSAL ✅" if all_ok else "LEAKAGE DETECTED ❌")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
