"""Kronos forecast-as-feature (Phase B).

Reads a pre-materialised npy produced by tools/process2npy_kronos.py that stores
per-hour (timestamp, pred_ret_240) predictions from Kronos-mini@1hour.

Alignment: each 1min bar is mapped to the MOST RECENTLY COMPLETED 1-hour bar via
dt.floor("1h"), so predictions are strictly lookahead-safe (no future leakage).
Within each hour the feature is constant (step function); it updates once per hour.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters

_FEATURE_NAME = "Kronos_h240"


class KronosFeatures(BaseFeatureGroup):
    """Emit `Kronos_h240`: predicted 240-bar log-return from Kronos-mini@1hour."""

    def __init__(self):
        self._series: pd.Series | None = None
        self._loaded_path: str | None = None

    def _load(self, path: str) -> pd.Series:
        if path == self._loaded_path and self._series is not None:
            return self._series
        arr = np.load(path, allow_pickle=True)
        df = pd.DataFrame(arr, columns=["Date", "pred_ret_240"])
        df["Date"] = pd.to_datetime(df["Date"])
        df["pred_ret_240"] = pd.to_numeric(df["pred_ret_240"], errors="coerce").astype(float)
        self._series = df.set_index("Date")["pred_ret_240"]
        self._loaded_path = path
        return self._series

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        path = getattr(hp.data, "kronos_npy_path", "Datas/BTCUSDT_kronos_1h240.npy")
        if not os.path.exists(path):
            df[_FEATURE_NAME] = np.nan
            return df
        kronos = self._load(path)
        # Floor each bar's timestamp to its containing hour — strictly no lookahead
        hour_keys = df["Date"].dt.floor("1h")
        df[_FEATURE_NAME] = hour_keys.map(kronos)
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        return [_FEATURE_NAME]
