"""V2 DataProcessor — 突破 V1 的特徵表徵瓶頸（A/B 並列，可 rollback）。

對 V1 (RealTimeDataProcessor) 的核心改動：
  1. warmup_period 動態計算為 max(window_sizes)，移除 V1 hard-coded 20 的 legacy bug
  2. 新增 normalize_method='percentile_rank'：長視窗 rolling percentile rank 取代 z-score
  3. 新增 clip_strategy（hard/soft/winsorize/none）：保留 fat-tail 排序資訊
  4. 新增 RegimeFeatures：per-window MA-trend × ATR-percentile 4 象限分類
  5. 新增 MultiScaleReturns：1/5/30/240/1440 bar 的有號 log return
  6. 新增 MicrostructureFeatures：Volume burst Z、OFI proxy、Kyle Lambda 等

V1 保留為穩定 baseline，本檔不修改 V1。dispatch 由 hp.data.processor_version 控制。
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
from modules.processors.core.kronos_features import KronosFeatures
from modules.processors.core.microstructure_features import MicrostructureFeatures
from modules.processors.core.multi_scale_returns import MultiScaleReturns
from modules.processors.core.price_features import PriceFeatures
from modules.processors.core.regime_features import RegimeFeatures
from modules.processors.core.statistical_features import StatisticalFeatures
from modules.processors.core.technical_indicators import TechnicalIndicators
from modules.processors.core.time_features import TimeFeatures
from modules.processors.core.volume_features import VolumeFeatures


_NORMALIZE_SKIP_PREFIXES = (
    "RSI_",
    "BB_Position_",
    "BB_Width_",
    "Regime_",  # V2 regime tags are categorical; never normalize
)


class RealTimeDataProcessorV2(DataProcessorBase):
    """V2 processor with regime-aware features and improved normalization."""

    def __init__(self, hp: Hyperparameters = None):
        super().__init__(hp)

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
        if getattr(self.hp.data, "enable_kronos_features", False):
            self.feature_groups.append(KronosFeatures())

        self.feature_columns: list[str] = []
        # V2 fix: dynamic warmup, not hard-coded 20
        self.warmup_period = (
            max(self.hp.window_sizes) if self.hp.window_sizes else 20
        )
        self._calculate_num_columns()

    # ── Interaction features (preserved from V1) ─────────────────────────────

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        return ["Momentum_x_Hurst", "HL_Gap_x_Hurst", "OC_Gap_x_Hurst"]

    # ── Pipeline orchestration ────────────────────────────────────────────────

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        return self.process(df)

    def _calculate_num_columns(self):
        """Pre-compute feature count for env observation_space sizing.

        Volume-gated groups (VolumeFeatures, MicrostructureFeatures) are
        included only when enable_data_volume=True, keeping num_columns
        deterministic regardless of whether the data has a Volume column.
        """
        names: list[str] = []
        for group in self.feature_groups:
            names.extend(group.get_feature_definitions(self.hp))
        names.extend(self.get_feature_definitions(self.hp))
        # KronosFeatures counted even when npy absent (column present, filled NaN→0)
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

        # Coerce OHLCV to float — npy load via allow_pickle yields object dtype
        # for mixed-type arrays, which breaks np.log / np.sign in V2 feature groups.
        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col in df_processed.columns:
                df_processed[col] = pd.to_numeric(
                    df_processed[col], errors="coerce"
                ).astype(float)

        # Optional causal price denoising before any feature computation (flag-gated).
        df_processed = self._maybe_prefilter(df_processed)

        # Volume-gated groups: only added when enable_data_volume=True AND Volume column present
        enable_vol = getattr(self.hp.data, "enable_data_volume", False)
        feature_groups = list(self.feature_groups)
        if "Volume" in df_processed.columns and enable_vol:
            feature_groups.append(VolumeFeatures())
            if getattr(self.hp.data, "enable_microstructure_features", True):
                feature_groups.append(MicrostructureFeatures())

        # Pre-compute shared indicators (SMA, STD, BB, ATR, Returns, NATR)
        self._precompute_shared_indicators(df_processed)

        for group in feature_groups:
            df_processed = group.compute(df_processed, self.hp)

        # Cross-group interaction features
        self._process_interaction_features(df_processed)

        # Normalize all features (regime tags & already-scaled features skipped)
        df_processed = self._normalize_features(df_processed)

        # Drop warmup; ffill remaining NaNs; fillna(0) for any leftover holes
        df_processed = (
            df_processed.iloc[self.warmup_period:].ffill().fillna(0)
        )
        df_processed.reset_index(drop=True, inplace=True)

        # Re-attach Date column at front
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
        ordered.extend(self.get_feature_definitions(self.hp))  # interactions

        # V2-new groups (regime, multi-scale, kronos)
        for group_class in [RegimeFeatures, MultiScaleReturns, KronosFeatures]:
            instance = next(
                (g for g in self.feature_groups if isinstance(g, group_class)), None
            )
            if instance:
                ordered.extend(instance.get_feature_definitions(self.hp))

        # Volume-gated (only when enable_data_volume=True and Volume column present)
        if "Volume" in df_processed.columns and enable_vol:
            ordered.extend(VolumeFeatures().get_feature_definitions(self.hp))
            if getattr(self.hp.data, "enable_microstructure_features", True):
                ordered.extend(MicrostructureFeatures().get_feature_definitions(self.hp))

        # Time features last (V1 ordering)
        time_instance = next(
            (g for g in self.feature_groups if isinstance(g, TimeFeatures)), None
        )
        if time_instance:
            ordered.extend(time_instance.get_feature_definitions(self.hp))

        self.feature_columns = list(dict.fromkeys(ordered))

        # Filter df to OHLC(V) + feature_columns (matching V1 output schema)
        keep = ["Date", "Open", "High", "Low", "Close"]
        if "Volume" in df.columns and enable_vol:
            keep.append("Volume")
        keep.extend([c for c in self.feature_columns if c in df_processed.columns])
        keep = [c for c in keep if c in df_processed.columns]

        return df_processed[keep]

    # ── Shared indicator pre-computation (port from V1) ──────────────────────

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

        for window in self.hp.window_sizes:
            df[f"SMA_{window}"] = df["Close"].rolling(window=window).mean()
            df[f"STD_{window}"] = df["Close"].rolling(window=window).std()
            df[f"BB_Upper_{window}"] = (
                df[f"SMA_{window}"] + 2 * df[f"STD_{window}"]
            )
            df[f"BB_Lower_{window}"] = (
                df[f"SMA_{window}"] - 2 * df[f"STD_{window}"]
            )

    def _process_interaction_features(self, df: pd.DataFrame):
        """Hurst-modulated momentum/gap features (port from V1)."""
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

    # ── V2 normalization with selectable method + clip strategy ──────────────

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

        for col in df.columns:
            if col in price_cols or col in ("Date", "Volume"):
                continue

            # Skip features that are already scaled / categorical
            if any(col.startswith(p) for p in _NORMALIZE_SKIP_PREFIXES):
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
            # long-window rolling percentile rank → [-1, 1]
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

    # ── Public API (matches V1) ──────────────────────────────────────────────

    def get_feature_columns(self) -> List[str]:
        return self.feature_columns

    def get_latest_observation(self, df_processed: pd.DataFrame) -> np.ndarray:
        if df_processed.empty:
            return np.array([])
        feature_cols = [c for c in df_processed.columns if c != "Date"]
        return df_processed[feature_cols].iloc[-1].values
