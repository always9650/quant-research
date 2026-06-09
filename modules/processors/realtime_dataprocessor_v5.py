"""V5 DataProcessor — 全特徵聯集（kitchen-sink, 訓練就緒版）。

設計目標（依使用者指示）：**整合所有特徵家族，暫不以 IC/MI 大小做剪除**，
讓下游的「序列聯合預檢」與 RL 訓練自行判斷哪些訊號可用。

對 V4 (RealTimeDataProcessorV4) 的差異：
  - V4 為 Layer-1 IC/MI 研究版，刻意剪除三個被判無增量的群組以減少 obs 稀釋：
      TechnicalIndicatorsHLC3 / StatisticalFeaturesHLC3 / MultiScaleRange
  - V5 **把這三個 V3 群組接回來**，與 V4 的 signed/頻域家族並存，構成真正的全聯集。

V5 特徵群組（聯集）：
  1. V2 strong-test core：TechnicalIndicators / PriceFeatures / StatisticalFeatures / TimeFeatures
  2. Regime / MultiScaleReturns
  3. V3 平行通道（V4 剪掉、此處接回）：TechnicalIndicatorsHLC3 / StatisticalFeaturesHLC3 / MultiScaleRange
  4. V4 有號 / 頻域家族：SignedStructure / Ehlers / Spectral / Wavelet
  5. MTF broadcast（跨 TF，永遠最後）
  6. Volume-gated（VolumeFeatures / MicrostructureFeatures）— 由 enable_data_volume 動態插入
  7. KronosFeatures — 由 enable_kronos_features 控制（預設關，需外部 npy）

正規化、normalize-skip（含 "MTF_"）、確定性欄位排序、generic fallback 全部沿用
V4→V3MTF→V3 的既有邏輯；V5 僅重建 feature_groups 並擴大 warmup。

dispatch 由 hp.data.processor_version='v5' 控制。所有上游既有版本（v1~v4）不受影響。
"""
from __future__ import annotations

from typing import List

from modules.processors.base_processor import BaseFeatureGroup
from modules.processors.core.ehlers_features import EhlersFeatures
from modules.processors.core.kronos_features import KronosFeatures
from modules.processors.core.multi_scale_range import MultiScaleRange
from modules.processors.core.multi_scale_returns import MultiScaleReturns
from modules.processors.core.multi_tf_broadcast import MultiTFBroadcastFeatures
from modules.processors.core.price_features import PriceFeatures
from modules.processors.core.regime_features import RegimeFeatures
from modules.processors.core.residual_features import ResidualFeatures
from modules.processors.core.signed_structure_features import SignedStructureFeatures
from modules.processors.core.spectral_features import SpectralFeatures
from modules.processors.core.statistical_features import StatisticalFeatures
from modules.processors.core.statistical_features_hlc3 import StatisticalFeaturesHLC3
from modules.processors.core.technical_indicators import TechnicalIndicators
from modules.processors.core.technical_indicators_hlc3 import TechnicalIndicatorsHLC3
from modules.processors.core.time_features import TimeFeatures
from modules.processors.core.wavelet_features import WaveletFeatures
from modules.processors.realtime_dataprocessor_v4 import RealTimeDataProcessorV4


class RealTimeDataProcessorV5(RealTimeDataProcessorV4):
    """全特徵聯集 processor：V4 家族 + 接回 V3 HLC3/MultiScaleRange 通道。

    繼承 V4 取得 V3 的 _precompute_shared_indicators（含 HLC3 SMA/BB 平行欄）、
    V3 的 process() 確定性排序 + generic fallback、以及 V3MTF 的 _normalize_features
    （MTF_ skip）。本類別只重建 feature_groups 與 warmup_period。
    """

    def __init__(self, hp=None):
        # V4.__init__ 會建好 V4 版 feature_groups 並設定 warmup（含 spectral/signed）。
        super().__init__(hp)

        d = self.hp.data

        # 從頭重建為全聯集，順序：V2 core → regime/ms-returns → V3 平行通道
        # → V4 家族 → MTF（最後）。實際輸出欄位排序由 V3.process() 決定，與此處
        # list 順序無關；此順序僅為可讀性。
        groups: List[BaseFeatureGroup] = [
            TechnicalIndicators(),
            PriceFeatures(),
            StatisticalFeatures(),
            TimeFeatures(),
        ]
        if getattr(d, "enable_regime_features", True):
            groups.append(RegimeFeatures())
        if getattr(d, "enable_multi_scale_returns", True):
            groups.append(MultiScaleReturns())

        # V3 平行通道（V4 剪掉，V5 接回）。預設開；可單獨關閉做消融。
        if getattr(d, "enable_hlc3_indicators", True):
            groups.append(TechnicalIndicatorsHLC3())
        if getattr(d, "enable_hlc3_statistical", True):
            groups.append(StatisticalFeaturesHLC3())
        if getattr(d, "enable_hl_range_returns", True):
            groups.append(MultiScaleRange())

        # V4 有號 / 頻域家族。
        if getattr(d, "enable_signed_structure", True):
            groups.append(SignedStructureFeatures())
        if getattr(d, "enable_ehlers_features", True):
            groups.append(EhlersFeatures())
        if getattr(d, "enable_spectral_features", True):
            groups.append(SpectralFeatures())
        if getattr(d, "enable_wavelet_features", True):
            groups.append(WaveletFeatures())

        # V5 補洞：殘差能量（vol 幅度）通道，補 v5 只有殘差「方向」的局限。
        if getattr(d, "enable_residual_features", True):
            groups.append(ResidualFeatures())

        # Kronos forecast-as-feature（預設關，需外部 npy）。
        if getattr(d, "enable_kronos_features", False):
            groups.append(KronosFeatures())

        # MTF broadcast 永遠最後（被 V3MTF._normalize_features 以 "MTF_" prefix skip）。
        if getattr(d, "enable_mtf_broadcast", True):
            specs = getattr(d, "mtf_broadcast_specs", None)
            if specs:
                specs = tuple(tuple(s) for s in specs)
            groups.append(MultiTFBroadcastFeatures(specs=specs))

        self.feature_groups = groups

        # warmup 須覆蓋所有 lookback：window_sizes / spectral / signed / multi-scale。
        # MultiScaleReturns 與 MultiScaleRange 的最長週期（預設 1440）也納入，避免
        # 前緣 zero-fill 汙染特徵矩陣。
        candidates = [
            max(self.hp.window_sizes) if self.hp.window_sizes else 20,
        ]
        spectral_windows = getattr(d, "spectral_windows", [256])
        if spectral_windows:
            candidates.append(max(spectral_windows))
        signed_periods = getattr(d, "signed_structure_periods", [5, 30, 240, 1440])
        if signed_periods:
            candidates.append(max(signed_periods))
        ms_periods = getattr(d, "multi_scale_return_periods", [1, 5, 30, 240, 1440])
        if ms_periods:
            candidates.append(max(ms_periods))
        # 殘差通道：warmup 覆蓋最長殘差 rolling 視窗（+ filter 暖機由 apply_causal_filter
        # 自身 fallback 處理；max(residual_windows) 為主導項）。
        if getattr(d, "enable_residual_features", True):
            res_windows = getattr(d, "residual_windows", [30, 240])
            if res_windows:
                candidates.append(max(res_windows))
        self.warmup_period = max(candidates)

        self._calculate_num_columns()
