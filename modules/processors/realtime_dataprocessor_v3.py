"""V3 DataProcessor — V2 + OHL-augmented parallel channels.

對 V2 (RealTimeDataProcessorV2) 的核心改動：
  1. 保留 V2 所有 Close-only 特徵原樣（不影響 baseline 訊號）
  2. 新增 HLC3 typical price = (High + Low + Close) / 3 之平行通道：
       - TechnicalIndicatorsHLC3: BB_Width_HLC3 / BB_Position_HLC3 / RSI_HLC3 / Momentum_HLC3
       - StatisticalFeaturesHLC3: Skew_HLC3_State / Kurt_HLC3_State / Autocorr_HLC3_State
       - SMA / STD / BB_Upper / BB_Lower 在 _precompute_shared_indicators 額外
         產出 *_HLC3_{w} 版本
  3. 新增 MultiScaleRange (HL range / body ratio) 通道，補足 V2 MultiScaleReturns
     只看 Close 的局限，引入 intrabar range 訊息

啟用旗標（DataConfig）：
    enable_hlc3_indicators / enable_hlc3_statistical / enable_hl_range_returns

V2 保留不修改，dispatch 由 hp.data.processor_version='v3' 控制。
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from modules.processors.base_processor import (
    BaseFeatureGroup,
    DataProcessorBase,
    Hyperparameters,
)
from modules.processors.core.microstructure_features import MicrostructureFeatures
from modules.processors.core.multi_scale_range import MultiScaleRange
from modules.processors.core.multi_scale_returns import MultiScaleReturns
from modules.processors.core.price_features import PriceFeatures
from modules.processors.core.regime_features import RegimeFeatures
from modules.processors.core.statistical_features import StatisticalFeatures
from modules.processors.core.statistical_features_hlc3 import StatisticalFeaturesHLC3
from modules.processors.core.technical_indicators import TechnicalIndicators
from modules.processors.core.technical_indicators_hlc3 import TechnicalIndicatorsHLC3
from modules.processors.core.time_features import TimeFeatures
from modules.processors.core.volume_features import VolumeFeatures


# 預設豁免正規化的前綴；可由 hp.data.normalize_skip_prefixes（逗號字串）覆寫，
# 設 "" = 統一正規化（全特徵走 normalize_method + clip_strategy）。
_NORMALIZE_SKIP_PREFIXES = (
    "RSI_",
    "BB_Position_",
    "BB_Width_",
    "Regime_",
)


class RealTimeDataProcessorV3(DataProcessorBase):
    """V3 processor: V2 features + HLC3 parallel + MultiScaleRange."""

    def __init__(self, hp: Hyperparameters = None):
        super().__init__(hp)

        # V2 base groups
        self.feature_groups: List[BaseFeatureGroup] = [
            TechnicalIndicators(),
            PriceFeatures(),
            StatisticalFeatures(),
            TimeFeatures(),
        ]
        if getattr(self.hp.data, "enable_regime_features", True):
            self.feature_groups.append(RegimeFeatures())
        if getattr(self.hp.data, "enable_multi_scale_returns", True):
            self.feature_groups.append(MultiScaleReturns())

        # V3 additions
        if getattr(self.hp.data, "enable_hlc3_indicators", True):
            self.feature_groups.append(TechnicalIndicatorsHLC3())
        if getattr(self.hp.data, "enable_hlc3_statistical", True):
            self.feature_groups.append(StatisticalFeaturesHLC3())
        if getattr(self.hp.data, "enable_hl_range_returns", True):
            self.feature_groups.append(MultiScaleRange())

        self.feature_columns: list[str] = []
        self.warmup_period = (
            max(self.hp.window_sizes) if self.hp.window_sizes else 20
        )
        self._calculate_num_columns()

    # ── Interaction features (preserved from V2) ─────────────────────────────

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        return ["Momentum_x_Hurst", "HL_Gap_x_Hurst", "OC_Gap_x_Hurst"]

    # ── Pipeline orchestration ────────────────────────────────────────────────

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        return self.process(df)

    def _calculate_num_columns(self):
        names: list[str] = []
        for group in self.feature_groups:
            names.extend(group.get_feature_definitions(self.hp))
        names.extend(self.get_feature_definitions(self.hp))
        if getattr(self.hp.data, "enable_data_volume", False):
            names.extend(VolumeFeatures().get_feature_definitions(self.hp))
            if getattr(self.hp.data, "enable_microstructure_features", True):
                names.extend(MicrostructureFeatures().get_feature_definitions(self.hp))
        self.num_columns = len(list(dict.fromkeys(names)))

    def process(
        self, df: pd.DataFrame, feature_list: List[str] = None
    ) -> pd.DataFrame:
        df.columns = [col.capitalize() for col in df.columns]
        required = ["Open", "High", "Low", "Close"]
        if not all(col in df.columns for col in required):
            raise ValueError(f"DataFrame 必須包含以下列: {required}")

        df_processed = df.copy()

        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col in df_processed.columns:
                df_processed[col] = pd.to_numeric(
                    df_processed[col], errors="coerce"
                ).astype(float)

        # Optional causal price denoising before any feature computation (flag-gated).
        df_processed = self._maybe_prefilter(df_processed)

        enable_vol = getattr(self.hp.data, "enable_data_volume", False)
        feature_groups = list(self.feature_groups)
        if "Volume" in df_processed.columns and enable_vol:
            feature_groups.append(VolumeFeatures())
            if getattr(self.hp.data, "enable_microstructure_features", True):
                feature_groups.append(MicrostructureFeatures())

        self._precompute_shared_indicators(df_processed)

        for group in feature_groups:
            df_processed = group.compute(df_processed, self.hp)

        self._process_interaction_features(df_processed)

        df_processed = self._normalize_features(df_processed)

        if getattr(self.hp.data, "diag_skip_tail_fill", False):
            # diagnostic-only path: keep NaN gaps (e.g. MS_BodyRatio zero-range
            # windows) so offline tools can replicate the normalize→fill order
            df_processed = df_processed.iloc[self.warmup_period:]
        else:
            df_processed = (
                df_processed.iloc[self.warmup_period:].ffill().fillna(0)
            )
        df_processed.reset_index(drop=True, inplace=True)

        if "Date" in df.columns:
            df_processed["Date"] = df["Date"].iloc[self.warmup_period:].reset_index(
                drop=True
            )
            cols = df_processed.columns.tolist()
            cols.remove("Date")
            df_processed = df_processed[["Date"] + cols]

        # Build feature_columns list in deterministic order
        ordered: list[str] = []
        for group_class in [
            TechnicalIndicators,
            PriceFeatures,
            StatisticalFeatures,
        ]:
            instance = next(
                (g for g in self.feature_groups if isinstance(g, group_class)), None
            )
            if instance:
                ordered.extend(instance.get_feature_definitions(self.hp))
        ordered.extend(self.get_feature_definitions(self.hp))

        for group_class in [
            RegimeFeatures,
            MultiScaleReturns,
            TechnicalIndicatorsHLC3,
            StatisticalFeaturesHLC3,
            MultiScaleRange,
        ]:
            instance = next(
                (g for g in self.feature_groups if isinstance(g, group_class)), None
            )
            if instance:
                ordered.extend(instance.get_feature_definitions(self.hp))

        if "Volume" in df_processed.columns and enable_vol:
            ordered.extend(VolumeFeatures().get_feature_definitions(self.hp))
            if getattr(self.hp.data, "enable_microstructure_features", True):
                ordered.extend(MicrostructureFeatures().get_feature_definitions(self.hp))

        time_instance = next(
            (g for g in self.feature_groups if isinstance(g, TimeFeatures)), None
        )
        if time_instance:
            ordered.extend(time_instance.get_feature_definitions(self.hp))

        # Generic fallback: include feature groups not in the canonical ordering above
        # (e.g., MultiTFBroadcastFeatures appended by V3_MTF subclass).
        _known = (
            TechnicalIndicators, PriceFeatures, StatisticalFeatures,
            RegimeFeatures, MultiScaleReturns,
            TechnicalIndicatorsHLC3, StatisticalFeaturesHLC3, MultiScaleRange,
            TimeFeatures, VolumeFeatures, MicrostructureFeatures,
        )
        for group in self.feature_groups:
            if not isinstance(group, _known):
                ordered.extend(group.get_feature_definitions(self.hp))

        self.feature_columns = list(dict.fromkeys(ordered))

        keep = ["Date", "Open", "High", "Low", "Close"]
        if "Volume" in df.columns and enable_vol:
            keep.append("Volume")
        keep.extend([c for c in self.feature_columns if c in df_processed.columns])
        keep = [c for c in keep if c in df_processed.columns]

        return df_processed[keep]

    # ── Shared indicator pre-computation (V2 + HLC3 parallel) ────────────────

    def _precompute_shared_indicators(self, df: pd.DataFrame):
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift()).abs()
        low_close = (df["Low"] - df["Close"].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["ATR_14"] = true_range.rolling(window=14).mean()
        df["NATR_14"] = (
            (df["ATR_14"] / df["Close"]).replace([np.inf, -np.inf], np.nan).ffill()
        )
        df["NATR_14_long_term_mean"] = (
            df["NATR_14"].rolling(window=100, min_periods=1).mean().replace(0, 1e-9)
        )
        df["Returns"] = df["Close"].pct_change()

        # V3: HLC3 typical price column + its return
        df["HLC3"] = (df["High"] + df["Low"] + df["Close"]) / 3.0
        df["Returns_HLC3"] = df["HLC3"].pct_change()

        for window in self.hp.window_sizes:
            df[f"SMA_{window}"] = df["Close"].rolling(window=window).mean()
            df[f"STD_{window}"] = df["Close"].rolling(window=window).std()
            df[f"BB_Upper_{window}"] = (
                df[f"SMA_{window}"] + 2 * df[f"STD_{window}"]
            )
            df[f"BB_Lower_{window}"] = (
                df[f"SMA_{window}"] - 2 * df[f"STD_{window}"]
            )

            # V3 parallel HLC3 SMA/BB
            df[f"SMA_HLC3_{window}"] = df["HLC3"].rolling(window=window).mean()
            df[f"STD_HLC3_{window}"] = df["HLC3"].rolling(window=window).std()
            df[f"BB_Upper_HLC3_{window}"] = (
                df[f"SMA_HLC3_{window}"] + 2 * df[f"STD_HLC3_{window}"]
            )
            df[f"BB_Lower_HLC3_{window}"] = (
                df[f"SMA_HLC3_{window}"] - 2 * df[f"STD_HLC3_{window}"]
            )

    def _process_interaction_features(self, df: pd.DataFrame):
        if "Hurst_100" not in df.columns:
            return
        hurst_state = pd.Series(0, index=df.index)
        hurst_state[df["Hurst_100"] > 0.1] = 1
        hurst_state[df["Hurst_100"] < -0.1] = -1

        for src, dst in [
            ("Momentum", "Momentum_x_Hurst"),
            ("HL_Gap", "HL_Gap_x_Hurst"),
            ("OC_Gap", "OC_Gap_x_Hurst"),
        ]:
            if src in df.columns:
                df[dst] = df[src] * hurst_state

    # ── Normalization (identical to V2) ──────────────────────────────────────

    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        price_cols = ["Open", "High", "Low", "Close"]
        out: dict = {}
        for col in price_cols:
            if col in df.columns:
                out[col] = df[col]

        method = getattr(self.hp.data, "normalize_method", "zscore")
        clip_strategy = getattr(self.hp.data, "clip_strategy", "hard")
        rank_window = getattr(self.hp.data, "long_window_rank", 5000)
        zscore_window = (
            max(self.hp.window_sizes) if self.hp.window_sizes else 20
        )

        skip_cfg = getattr(self.hp.data, "normalize_skip_prefixes", None)
        skip_prefixes = (
            _NORMALIZE_SKIP_PREFIXES if skip_cfg is None
            else tuple(p for p in skip_cfg.split(",") if p)
        )

        for col in df.columns:
            if col in price_cols or col in ("Date", "Volume"):
                continue
            if any(col.startswith(p) for p in skip_prefixes):
                out[col] = df[col]
                continue
            normalized = self._normalize_one(
                df[col], method, zscore_window, rank_window
            )
            out[col] = self._apply_clip(normalized, clip_strategy)

        df_out = pd.DataFrame(out, index=df.index)
        if "Date" in df.columns:
            df_out["Date"] = df["Date"]
        if "Volume" in df.columns:
            df_out["Volume"] = df["Volume"]
        return df_out

    @staticmethod
    def _normalize_one(
        s: pd.Series, method: str, zscore_window: int, rank_window: int
    ) -> pd.Series:
        if method == "zscore":
            mean = s.rolling(window=zscore_window).mean()
            std = s.rolling(window=zscore_window).std()
            return (s - mean) / (std + 1e-8)
        if method == "minmax":
            lo = s.rolling(window=zscore_window).min()
            hi = s.rolling(window=zscore_window).max()
            return (s - lo) / (hi - lo + 1e-8)
        if method == "tanh":
            mean = s.rolling(window=zscore_window).mean()
            std = s.rolling(window=zscore_window).std()
            return np.tanh((s - mean) / (std + 1e-8))
        if method == "percentile_rank":
            min_p = max(50, rank_window // 50)
            ranked = s.rolling(window=rank_window, min_periods=min_p).rank(pct=True)
            return ranked * 2.0 - 1.0
        return s

    @staticmethod
    def _apply_clip(s: pd.Series, strategy: str) -> pd.Series:
        if strategy == "hard":
            return s.clip(-3.0, 3.0)
        if strategy == "soft":
            return 3.0 * np.tanh(s / 3.0)
        if strategy == "winsorize":
            return s.clip(-2.5, 2.5)
        if strategy == "none":
            return s
        return s.clip(-3.0, 3.0)

    # ── Public API ───────────────────────────────────────────────────────────

    def get_feature_columns(self) -> List[str]:
        return self.feature_columns

    def get_latest_observation(self, df_processed: pd.DataFrame) -> np.ndarray:
        if df_processed.empty:
            return np.array([])
        feature_cols = [c for c in df_processed.columns if c != "Date"]
        return df_processed[feature_cols].iloc[-1].values
