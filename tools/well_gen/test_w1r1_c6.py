#!/usr/bin/env python
"""w1r1_c6.load_1min_ohlcv 的 npz 來源檢查測試（合成資料，不讀 Datas/、不連 DB）。

涵蓋 HH-119 第 1 項的四件事：
  1. 沒有 npz 時從 {SYM}_1min_OHLCV.npy 建，且新 npz 帶 src_sha256
  2. 來源 sha 相符 → 直接讀快取（不重建）
  3. 來源檔換了內容 → raise，訊息要教人刪 npz
  4. 舊 npz 沒有 src_sha256 欄位 → raise（不自動重建、不安靜沿用）

執行：uv run python tools/well_gen/test_w1r1_c6.py
"""
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]   # tools/<instrument>/ 位於 repo 根下兩層
sys.path.insert(0, str(REPO_ROOT))

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402

from tools.well_gen import ohlcv_npz as Z                  # noqa: E402
from tools.well_gen import w1r1_c6 as W                    # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {label}{f' — {detail}' if detail and not cond else ''}")
    if not cond:
        FAILURES.append(label)


def write_src(path: Path, n: int = 10, close: float = 100.0, volume: float = 7.0) -> None:
    """合成 {SYM}_1min_OHLCV.npy：cols = Date(pd.Timestamp), Open, High, Low, Close, Volume。"""
    dates = pd.date_range("2020-01-01", periods=n, freq="1min")
    arr = np.empty((n, 6), dtype=object)
    arr[:, 0] = list(dates)
    for j in range(1, 5):
        arr[:, j] = close
    arr[:, 5] = volume
    np.save(path, arr)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        W.DATA_DIR = Path(tmp)
        W.CACHE = W.DATA_DIR / "wsat1_cache"
        src = W.DATA_DIR / "BTCUSDT_1min_OHLCV.npy"
        npz = W.CACHE / "BTCUSDT_1min_ohlcv.npz"

        # 1. 沒有 npz → 從來源建，且寫入 src_sha256
        write_src(src, close=100.0, volume=7.0)
        built = W.load_1min_ohlcv("BTCUSDT")
        check("沒有 npz 時會建出 npz", npz.exists())
        stored = np.load(npz)
        check("新 npz 帶 src_sha256 欄位", Z.SRC_SHA_KEY in stored.files, str(stored.files))
        check("src_sha256 等於來源檔的 sha256",
              str(stored[Z.SRC_SHA_KEY]) == Z.sha256(src))
        check("建出的 payload 欄位齊全", all(k in stored.files for k in Z.PAYLOAD_KEYS))
        check("建出的 close 來自來源檔", float(built["c"][-1]) == 100.0)

        # 2. 來源未變 → 讀快取。把快取內容改成可辨識的值，證明回傳的是快取而非重建結果。
        payload = {k: stored[k] for k in Z.PAYLOAD_KEYS}
        payload["c"] = payload["c"] * 0 + 555.0
        np.savez(npz, **payload, **{Z.SRC_SHA_KEY: np.array(Z.sha256(src))})
        cached = W.load_1min_ohlcv("BTCUSDT")
        check("來源 sha 相符時直接讀快取（未重建）", float(cached["c"][-1]) == 555.0)

        # 3. 來源檔換內容 → raise
        write_src(src, close=200.0, volume=9.0)
        try:
            W.load_1min_ohlcv("BTCUSDT")
            check("來源 sha 不符要 raise", False)
        except ValueError as exc:
            check("來源 sha 不符要 raise", True)
            check("不符的訊息要教人刪 npz", "刪掉該 npz" in str(exc), str(exc))
        check("raise 後沒有自動重建（快取仍是舊的）",
              float(np.load(npz)["c"][-1]) == 555.0)

        # 4. 舊 npz 沒有來源欄位 → raise
        np.savez(npz, **payload)
        try:
            W.load_1min_ohlcv("BTCUSDT")
            check("舊 npz 缺 src_sha256 要 raise", False)
        except ValueError as exc:
            check("舊 npz 缺 src_sha256 要 raise", True)
            check("缺欄位的訊息要教人刪 npz", "刪掉該 npz" in str(exc), str(exc))
        check("raise 後舊 npz 未被覆寫",
              Z.SRC_SHA_KEY not in np.load(npz).files)

    print("\n" + ("全部通過" if not FAILURES else f"失敗 {len(FAILURES)}：{FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
