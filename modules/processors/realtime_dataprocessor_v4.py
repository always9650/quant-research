"""V4 DataProcessor — V3_MTF backbone, dead-feature pruned, new signal families.

對 V3_MTF 的核心改動（依 autoresearch 證據設計）：

  1. 保留 MTF broadcast — 跨 TF 是唯一被驗證能抬升 IC/MI 的槓桿
     （L-MO08/09：best broadcast MI 0.0402, joint +1.43pp vs V3 alone +0.53pp）。

  2. 剪除已證實無增量的特徵群（減少 obs-space 稀釋注意力）：
       - TechnicalIndicatorsHLC3 / StatisticalFeaturesHLC3（與 Close 版共線，IC 差 < 0.001）
       - MultiScaleRange（MS_Range 無向量 → 全 no_power；v2_vs_v3_comparison §3）

  3. 新增四個「有號 / 頻域」特徵家族（v2_vs_v3_comparison §7.3 點名未實作 +
     使用者指定的頻域變換；皆 causal 無 look-ahead）：
       - SignedStructureFeatures：ATR-normalized signed return / wick asymmetry /
         volume-weighted directional momentum
       - EhlersFeatures：因果 IIR SuperSmoother / Roofing band-pass
       - SpectralFeatures：trailing-window rolling FFT 頻譜描述子
       - WaveletFeatures：causal à-trous 小波多解析度分解

定位：Layer-1 IC/MI 研究（不進訓練）。dispatch 由 processor_version='v4' 控制。
"""
from __future__ import annotations

from typing import List

from modules.processors.core.ehlers_features import EhlersFeatures
from modules.processors.core.multi_scale_returns import MultiScaleReturns
from modules.processors.core.multi_tf_broadcast import MultiTFBroadcastFeatures
from modules.processors.core.price_features import PriceFeatures
from modules.processors.core.regime_features import RegimeFeatures
from modules.processors.core.signed_structure_features import SignedStructureFeatures
from modules.processors.core.spectral_features import SpectralFeatures
from modules.processors.core.statistical_features import StatisticalFeatures
from modules.processors.core.technical_indicators import TechnicalIndicators
from modules.processors.core.time_features import TimeFeatures
from modules.processors.core.wavelet_features import WaveletFeatures
from modules.processors.base_processor import BaseFeatureGroup
from modules.processors.realtime_dataprocessor_v3_mtf import RealTimeDataProcessorV3MTF


class RealTimeDataProcessorV4(RealTimeDataProcessorV3MTF):
    """V3_MTF backbone with HLC3/MS_Range pruned and signed/frequency families added."""

    def __init__(self, hp=None):
        super().__init__(hp)

        # Rebuild feature_groups from scratch: keep V2 strong-test core only.
        groups: List[BaseFeatureGroup] = [
            TechnicalIndicators(),
            PriceFeatures(),
            StatisticalFeatures(),
            TimeFeatures(),
        ]
        if getattr(self.hp.data, "enable_regime_features", True):
            groups.append(RegimeFeatures())
        if getattr(self.hp.data, "enable_multi_scale_returns", True):
            groups.append(MultiScaleReturns())

        # V4 new families.
        if getattr(self.hp.data, "enable_signed_structure", True):
            groups.append(SignedStructureFeatures())
        if getattr(self.hp.data, "enable_ehlers_features", True):
            groups.append(EhlersFeatures())
        if getattr(self.hp.data, "enable_spectral_features", True):
            groups.append(SpectralFeatures())
        if getattr(self.hp.data, "enable_wavelet_features", True):
            groups.append(WaveletFeatures())

        # Keep MTF broadcast last (the proven cross-TF lever).
        if getattr(self.hp.data, "enable_mtf_broadcast", True):
            specs = getattr(self.hp.data, "mtf_broadcast_specs", None)
            if specs:
                specs = tuple(tuple(s) for s in specs)
            groups.append(MultiTFBroadcastFeatures(specs=specs))

        self.feature_groups = groups

        # Warmup must cover the longest frequency-domain lookback so leading
        # rows are not zero-filled into the feature matrix.
        spectral_windows = getattr(self.hp.data, "spectral_windows", [256])
        signed_periods = getattr(self.hp.data, "signed_structure_periods", [5, 30, 240, 1440])
        candidates = [self.warmup_period]
        if spectral_windows:
            candidates.append(max(spectral_windows))
        if signed_periods:
            candidates.append(max(signed_periods))
        self.warmup_period = max(candidates)

        self._calculate_num_columns()
