"""`Datas/wsat1_cache/{SYM}_1min_ohlcv.npz` 的來源身分防線（HH-119 / HH-108）。

這個 npz 是 `Datas/{SYM}_1min_OHLCV.npy` 的 minute-int 快取。HH-108 用 SQL 重產了來源檔，
既有 npz 卻是重產前建的，內容已與來源不符。**每一個讀這個 npz 的地方都要先確認它是由現行
來源產的**：不確認就用，下游讀數會無聲地對不上來源，而這正是 HH-108 的舊值藏了這麼久的原因。

建檔與讀取走同一組常數與同一套訊息，防線才不會在兩個讀取點之間長出差異
（`w1r1_c6` 會 raise 而 `wts1_common` 仍安靜沿用，就是 HH-120 複驗時點出的不對稱）。

**是否自動重建由呼叫端決定，本模組一律不重建**：`w1r1_c6.load_1min_ohlcv()` 是唯一的建檔者
（npz 不存在時才建）；`wts1_common.load_1min()` 只讀不建。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

#: npz 的六個 payload 陣列（m = open-time minute int）。
PAYLOAD_KEYS = ("m", "o", "h", "l", "c", "v")
#: 記錄來源 `{SYM}_1min_OHLCV.npy` 之 sha256 的 key；缺這個欄位的 npz 一律拒讀。
SRC_SHA_KEY = "src_sha256"
#: 建檔者，寫在錯誤訊息裡讓人知道刪掉 npz 之後由誰重建。
BUILDER = "tools/well_gen/w1r1_c6.py 的 load_1min_ohlcv()"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def npz_path(cache_dir: Path, sym: str) -> Path:
    return cache_dir / f"{sym}_1min_ohlcv.npz"


def src_path(data_dir: Path, sym: str) -> Path:
    return data_dir / f"{sym}_1min_OHLCV.npy"


def load_checked(npz: Path, src: Path) -> dict:
    """驗證 `npz` 的 `src_sha256` 與現行 `src` 相符後回傳六個 payload 陣列。

    不符、或舊 npz 沒有這個欄位 → `raise ValueError`。**不自動重建、不安靜沿用。**
    """
    z = np.load(npz)
    if SRC_SHA_KEY not in z.files:
        raise ValueError(
            f"{npz} 沒有 {SRC_SHA_KEY} 欄位（HH-108 之前建的舊快取），無法確認它是由哪一版 "
            f"{src.name} 產生。刪掉該 npz，再由 {BUILDER} 從現行 OHLCV 重建。")
    cached_sha = str(z[SRC_SHA_KEY])
    src_sha = sha256(src)
    if cached_sha != src_sha:
        raise ValueError(
            f"{npz} 記的來源 sha256 {cached_sha[:12]}… 與現行 {src.name} 的 {src_sha[:12]}… 不符。"
            f"刪掉該 npz，再由 {BUILDER} 從現行 OHLCV 重建。")
    return {k: z[k] for k in PAYLOAD_KEYS}


def save_with_source(npz: Path, src: Path, payload: dict) -> None:
    """寫 npz，並把來源檔的 sha256 一併存進 `src_sha256`。"""
    np.savez(npz, **payload, **{SRC_SHA_KEY: np.array(sha256(src))})
