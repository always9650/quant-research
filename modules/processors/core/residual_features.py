"""Residual energy family (causal vol-magnitude channel for the v5 母體).

補 v5 的缺口：v5 已有「殘差的**方向**」通道（Ehlers_SS_Dist、Wavelet detail），但缺
「殘差的**幅度/能量**」通道。該邏輯先前只存在於離線探針
`tools/feature_diagnostics/residual_vol_ic.py`（Block A + Block S），從未做成 feature group。

本群組**直接複用該探針已驗證無洩漏的實作**（`apply_causal_filter` + 同一組 FILTERS +
同一 rolling std / Trailing_RV 公式），確保 processor 輸出與離線 IC 結果一致——不自行重寫公式。

特徵（全部 causal，只用過去/當下 bar）：
  Resid_{f}_Std_{w} = rolling std of  resid = Close - causal_filter(Close)
  Resid_{f}_Abs     = |resid| 瞬時幅度
  Trailing_RV_{w}   = trailing realized vol（最強最便宜的 vol 錨，務必納入）
  filter f ∈ residual_filters（預設 ema60/kalman/hp/butter/supersmoother）
  window w ∈ residual_windows（預設 [30, 240]）

**刻意不產生 Resid_{f}_Mom（有號 rolling mean）**——研究已證對方向/波動皆零增量。

⚠️ 研究 caveat（避免後人誤用）：
  - 殘差能量是「**波動**」訊號（realized-vol IC 0.6–0.8），對「**方向**」是死的（IC≈0.01）。
    這些欄位在方向 IC 上 no_power 屬**正常**，不是 bug。
  - 它**不優於**最樸素的 Trailing_RV（IC_vol 0.798 > 殘差 0.696）；filter 那一步零增量。
    保留殘差版僅為「全特徵聯集分析母體」的完整性。
  - **用途定位 = vol-aware position sizing，不是方向特徵。** 正式訓練/sizing 首選 Trailing_RV。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.processors.base_processor import BaseFeatureGroup, Hyperparameters
from modules.processors.core.prefilter import apply_causal_filter

# label → (method, window, param)，與 residual_vol_ic.py 的 FILTERS 表一致（含 supersmoother 別名）。
# window/param 為 filter 內部常數（非殘差 rolling 視窗，後者由 residual_windows 控制）。
_FILTER_PARAMS: dict[str, tuple[str, int, float]] = {
    "ema60":         ("ema", 60, 0.0),
    "kalman":        ("kalman", 20, 0.01),
    "hp":            ("hp", 20, 1600.0),
    "butter":        ("butter", 20, 0.05),
    "supersmoother": ("supersmoother", 20, 0.0),
    "ssmoother":     ("supersmoother", 20, 0.0),  # 探針舊 label 別名
}

_DEFAULT_FILTERS = ["ema60", "kalman", "hp", "butter", "supersmoother"]
_DEFAULT_WINDOWS = [30, 240]


class ResidualFeatures(BaseFeatureGroup):
    """Causal prefilter-residual energy + trailing realized vol（vol 幅度通道）。"""

    def _cfg(self, hp: Hyperparameters) -> tuple[list[str], list[int]]:
        filters = list(getattr(hp.data, "residual_filters", _DEFAULT_FILTERS))
        windows = list(getattr(hp.data, "residual_windows", _DEFAULT_WINDOWS))
        # 過濾未知 label，避免靜默產錯欄
        filters = [f for f in filters if f in _FILTER_PARAMS]
        return filters, windows

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        filters, windows = self._cfg(hp)
        close = pd.to_numeric(df["Close"], errors="coerce")
        cvals = close.to_numpy(dtype=float)

        # ── Block A: discarded-prefilter residual magnitude（複用探針公式）──────
        for label in filters:
            method, win, param = _FILTER_PARAMS[label]
            filt = pd.Series(apply_causal_filter(cvals, method, win, param), index=df.index)
            resid = close - filt
            df[f"Resid_{label}_Abs"] = resid.abs()
            for w in windows:
                mp = max(2, w // 4)
                df[f"Resid_{label}_Std_{w}"] = resid.rolling(window=w, min_periods=mp).std()

        # ── Block S: trailing realized vol（sanity 最強 vol 錨；複用探針公式）────
        r = np.log(close / close.shift()).replace([np.inf, -np.inf], np.nan)
        r2 = r.pow(2)
        for w in windows:
            mp = max(2, w // 4)
            df[f"Trailing_RV_{w}"] = np.sqrt(r2.rolling(window=w, min_periods=mp).sum())

        for col in self.get_feature_definitions(hp):
            if col in df.columns:
                df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        filters, windows = self._cfg(hp)
        names: list[str] = []
        for label in filters:
            names.append(f"Resid_{label}_Abs")
            for w in windows:
                names.append(f"Resid_{label}_Std_{w}")
        for w in windows:
            names.append(f"Trailing_RV_{w}")
        return names
