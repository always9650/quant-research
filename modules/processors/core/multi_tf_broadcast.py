"""Multi-timeframe broadcast feature group.

Resample 1MIN OHLC to higher TF, compute V3 features there, shift(1) to
guarantee leakage protection (bar t only sees the LAST COMPLETED higher-TF
bar), then forward-fill back to 1MIN index.

Output columns named MTF_<feature>_<source_TF> so V3_MTF processor can
skip them in normalize stage (they are pre-normalized at source TF).

Default specs are the 9 winners from Phase 2'(b) MVP (broadcast_mi_D60_valid.tsv).
Specs come from hp.data.mtf_broadcast_specs if set, else use this default.

TF set is fully parameterizable via hp.data.mtf_broadcast_specs — the default 9
specs (1D/12h/6h) are kept for backward-compat, but the v5 analysis 母體 can plug
arbitrary (source_TF, feature) pairs (e.g. 15min/1h × any V3 feature) by overriding
that list; no logic change needed (each spec = (resample_rule, feature_name)).
"""

from __future__ import annotations

import copy
from typing import Iterable

import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters


# (source_TF_pandas, source_feature_name) — output = MTF_<feat>_<TF>
# 2026-07-15: BB_Width_HLC3_20 (B5 audit) 與 Hurst_100 (B2 audit) 已自子 V3
# 輸出退役 → 該兩條 spec 走 fallback 恆 0（確認死欄），逕行剔除不替換；
# 9 條 → 7 條有效 specs（舊 cache 仍含死欄，重建後消失）。
DEFAULT_SPECS: tuple[tuple[str, str], ...] = (
    ("1D",  "Open_Position_vH100"),
    ("1D",  "Skew_State_20"),
    ("1D",  "MS_Range_1440"),
    ("1D",  "Regime_VolHigh_20"),
    ("12h", "MS_Range_240"),
    ("12h", "BB_Width_50"),
    ("6h",  "Skew_HLC3_State_100"),
)


def _output_name(source_tf: str, feat: str) -> str:
    return f"MTF_{feat}_{source_tf}"


class MultiTFBroadcastFeatures(BaseFeatureGroup):
    """Broadcast strong higher-TF features into base TF observation.

    Requires df to contain `Date` column (datetime-coercible).
    """

    def __init__(self, specs: Iterable[tuple[str, str]] | None = None):
        self.specs = tuple(specs) if specs is not None else DEFAULT_SPECS

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        return [_output_name(tf, f) for tf, f in self.specs]

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        # Lazy import to avoid circular dependency with V3 processor
        from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3

        if "Date" not in df.columns:
            raise ValueError("MultiTFBroadcastFeatures requires 'Date' column")

        ts_base = pd.to_datetime(df["Date"])
        df_indexed = df.copy()
        df_indexed.index = pd.DatetimeIndex(ts_base)

        # Group specs by source TF (compute V3 once per source TF)
        by_tf: dict[str, list[str]] = {}
        for tf, feat in self.specs:
            by_tf.setdefault(tf, []).append(feat)

        for source_tf, feats in by_tf.items():
            rs = df_indexed[["Open", "High", "Low", "Close"]].resample(source_tf).agg({
                "Open": "first", "High": "max", "Low": "min", "Close": "last"
            }).dropna()

            # Build child hp: V3 features only, no MTF (avoid recursion), no Volume
            sub_hp = copy.deepcopy(hp)
            sub_hp.data.enable_mtf_broadcast = False
            sub_hp.data.enable_data_volume = False
            sub_hp.data.enable_hour_minute_features = False

            sub_proc = RealTimeDataProcessorV3(sub_hp)
            tf_in = rs.reset_index().rename(columns={"index": "Date"})
            if "ts" in tf_in.columns:
                tf_in = tf_in.rename(columns={"ts": "Date"})
            tf_out = sub_proc.process(tf_in)
            tf_out["Date"] = pd.to_datetime(tf_out["Date"])
            tf_out = tf_out.set_index("Date")

            for feat in feats:
                out_col = _output_name(source_tf, feat)
                if feat not in tf_out.columns:
                    df[out_col] = 0.0
                    continue
                # shift(1): bar t can only see the prior completed higher-TF bar
                shifted = tf_out[feat].shift(1)
                broadcast = shifted.reindex(df_indexed.index, method="ffill")
                df[out_col] = broadcast.fillna(0.0).to_numpy()

        return df
