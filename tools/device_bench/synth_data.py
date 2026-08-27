"""合成 benchmark 資料集 —— 決定論、零 SCP、不碰 ``Datas/``。

為什麼用合成資料
----------------
效能量測與數值內容無關：``pandas.iloc``、numpy slice、transformer forward 的耗時
只取決於 shape 與 dtype。改用固定 seed 的合成資料換來三個關鍵性質：

1. **新機器零資料搬運** —— clone 專案後直接跑，不需要 SCP 任何 npy。
   這是「未來採購前先評估一台機器」能成立的前提。
2. **跨機逐位相同的輸入** —— 分支走向一致，時間才真的可比。
3. **與 campaign 完全隔離** —— 輸出到 benchmark 自有目錄，不可能覆蓋既有 cache。

欄位清單直接向 processor 索取，因此 V5 特徵集若日後變動，合成資料會自動跟上，
不會出現 npy 寬度與 ``num_columns`` 不一致的錯誤。
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from modules.params import Hyperparameters
from modules.processors.realtime_dataprocessor import RealTimeDataProcessor
from modules.processors.realtime_dataprocessor_v2 import RealTimeDataProcessorV2
from modules.processors.realtime_dataprocessor_v3 import RealTimeDataProcessorV3
from modules.processors.realtime_dataprocessor_v3_mtf import RealTimeDataProcessorV3MTF
from modules.processors.realtime_dataprocessor_v4 import RealTimeDataProcessorV4
from modules.processors.realtime_dataprocessor_v5 import RealTimeDataProcessorV5
from modules.processors.core.volume_features import VolumeFeatures
from tools.device_bench import spec

_PROCESSOR_CLASSES = {
    "v1": RealTimeDataProcessor,
    "v2": RealTimeDataProcessorV2,
    "v3": RealTimeDataProcessorV3,
    "v3_mtf": RealTimeDataProcessorV3MTF,
    "v4": RealTimeDataProcessorV4,
    "v5": RealTimeDataProcessorV5,
}

_PRICE_COLUMNS = ["Date", "Open", "High", "Low", "Close"]
_MANIFEST_NAME = "bench_dataset_manifest.json"


def _build_processor(hp: Hyperparameters, processor_version: str):
    processor_cls = _PROCESSOR_CLASSES.get(processor_version)
    if processor_cls is None:
        raise ValueError(
            f"未知的 processor_version '{processor_version}'；"
            f"支援：{sorted(_PROCESSOR_CLASSES)}"
        )
    return processor_cls(hp)


def resolve_feature_names(hp: Hyperparameters, processor_version: str) -> List[str]:
    """取得 processor 宣告的去重特徵名稱清單。

    邏輯刻意鏡射 ``RealTimeDataProcessorV3._calculate_num_columns()``——它只回傳長度，
    而合成資料需要名稱本身。回傳前會與 ``processor.num_columns`` 交叉驗證，
    若兩者不一致代表 processor 內部邏輯已變動，直接失敗而非產出寬度錯誤的 npy。
    """
    processor = _build_processor(hp, processor_version)

    names: List[str] = []
    for group in getattr(processor, "feature_groups", []):
        names.extend(group.get_feature_definitions(hp))
    own = processor.get_feature_definitions(hp)
    if isinstance(own, dict):          # V1 base class 回傳 dict
        names.extend(own.keys())
    else:
        names.extend(own)

    if getattr(hp.data, "enable_data_volume", False):
        names.extend(VolumeFeatures().get_feature_definitions(hp))

    deduped = list(dict.fromkeys(names))
    expected = getattr(processor, "num_columns", None)
    if expected is not None and len(deduped) != expected:
        raise RuntimeError(
            f"特徵名稱數 ({len(deduped)}) 與 processor.num_columns ({expected}) 不符。"
            "processor 的欄位計算邏輯可能已變動，請同步更新 resolve_feature_names()。"
        )
    return deduped


def _generate_price_series(rng: np.random.Generator, n_bars: int) -> Dict[str, np.ndarray]:
    """幾何布朗運動價格序列 + 由其導出的 OHLC。

    數值只需「像價格」（正值、連續、有 intra-bar range），不需要重現真實市場結構——
    分支走向的跨機一致性由 seed 保證，這才是效能比較需要的性質。
    """
    log_returns = rng.normal(0.0, spec.SYNTH_LOG_VOL, size=n_bars)
    close = spec.SYNTH_INIT_PRICE * np.exp(np.cumsum(log_returns))
    open_ = np.empty_like(close)
    open_[0] = spec.SYNTH_INIT_PRICE
    open_[1:] = close[:-1]

    upper = np.abs(rng.normal(0.0, spec.SYNTH_LOG_VOL, size=n_bars))
    lower = np.abs(rng.normal(0.0, spec.SYNTH_LOG_VOL, size=n_bars))
    high = np.maximum(open_, close) * (1.0 + upper)
    low = np.minimum(open_, close) * (1.0 - lower)

    return {"Open": open_, "High": high, "Low": low, "Close": close}


def _manifest(feature_names: List[str], n_bars: int, processor_version: str) -> Dict[str, object]:
    return {
        "spec_version": spec.SPEC_VERSION,
        "synth_seed": spec.SYNTH_SEED,
        "processor_version": processor_version,
        "n_bars": n_bars,
        "n_features": len(feature_names),
        "n_columns": len(_PRICE_COLUMNS) + len(feature_names),
    }


def _manifest_matches(path: str, expected: Dict[str, object]) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return False
    return existing == expected


def ensure_synth_dataset(
    *,
    data_dir: str,
    hp: Hyperparameters,
    processor_version: str = spec.PROCESSOR_VERSION,
    n_bars: int = spec.N_BARS,
    force: bool = False,
) -> Dict[str, object]:
    """在 ``data_dir`` 產生（或重用）合成 cache，回傳資料集描述。

    產出兩個檔案，命名沿用 ``load_data._load_from_npy`` 的契約：
      - ``{SYMBOL}_{freq}_{pv}.npy``  —— float64 (n_bars, 5 + n_features)
      - ``{SYMBOL}_{freq}_{pv}.txt``  —— 逐行欄位名稱

    Raises
    ------
    ValueError
        ``data_dir`` 指向 ``Datas/`` 時直接拒絕，避免污染真實 cache。
    """
    resolved_dir = os.path.abspath(data_dir)
    if os.path.basename(resolved_dir.rstrip(os.sep)).lower() == "datas":
        raise ValueError(
            f"拒絕寫入 '{resolved_dir}'——benchmark 資料必須與 Datas/ 隔離，"
            "以免覆蓋既有 cache 或影響進行中的 campaign。"
        )
    os.makedirs(resolved_dir, exist_ok=True)

    feature_names = resolve_feature_names(hp, processor_version)
    columns = _PRICE_COLUMNS + feature_names
    expected_manifest = _manifest(feature_names, n_bars, processor_version)

    suffix = "" if processor_version == "v1" else f"_{processor_version}"
    stem = f"{spec.SYMBOL}_{spec.KLINE_FREQ.lower()}{suffix}"
    npy_path = os.path.join(resolved_dir, f"{stem}.npy")
    txt_path = os.path.join(resolved_dir, f"{stem}.txt")
    manifest_path = os.path.join(resolved_dir, _MANIFEST_NAME)

    reusable = (
        not force
        and os.path.exists(npy_path)
        and os.path.exists(txt_path)
        and _manifest_matches(manifest_path, expected_manifest)
    )
    if reusable:
        return {
            **expected_manifest,
            "npy_path": npy_path,
            "txt_path": txt_path,
            "regenerated": False,
        }

    rng = np.random.default_rng(spec.SYNTH_SEED)
    prices = _generate_price_series(rng, n_bars)
    dates = spec.START_UNIX + np.arange(n_bars, dtype=np.int64) * spec.BAR_SECONDS

    table = np.empty((n_bars, len(columns)), dtype=np.float64)
    table[:, 0] = dates.astype(np.float64)
    for idx, name in enumerate(("Open", "High", "Low", "Close"), start=1):
        table[:, idx] = prices[name]
    # 已正規化的特徵：processed cache 的實際分佈就在 N(0,1) 量級。
    table[:, len(_PRICE_COLUMNS):] = rng.standard_normal(
        (n_bars, len(feature_names))
    )

    np.save(npy_path, table)
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(columns) + "\n")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(expected_manifest, fh, indent=2)

    return {
        **expected_manifest,
        "npy_path": npy_path,
        "txt_path": txt_path,
        "regenerated": True,
    }
