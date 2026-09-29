#!/usr/bin/env python
"""resample_ohlcv.load_1min 的檔名選擇與末日斷言測試（合成資料，不讀 Datas/、不連 DB）。

涵蓋 HH-108 的三件事：
  1. BTCUSDT 讀 BTCUSDT_1min_OHLCV.to20260611.npy，不讀被截斷的正本
  2. 其餘標的仍讀 {SYM}_1min_OHLCV.npy
  3. 末根 bar 不是 2026-06-11 00:00 → ValueError（訊息帶實際末日）

執行：uv run python tools/universal_probe/test_resample_ohlcv.py
"""
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]   # tools/<instrument>/ 位於 repo 根下兩層
sys.path.insert(0, str(REPO_ROOT))

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402

from tools.universal_probe import resample_ohlcv as R     # noqa: E402

FAILURES = []


def check(label, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {label}")
    if not cond:
        FAILURES.append(label)


def write_cache(path: Path, end: pd.Timestamp, n: int = 5, close: float = 1.0) -> None:
    dates = pd.date_range(end=end, periods=n, freq="1min")
    arr = np.empty((n, 6), dtype=object)
    arr[:, 0] = list(dates)
    for j in range(1, 5):
        arr[:, j] = close
    arr[:, 5] = 7.0
    np.save(path, arr)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        R.DATA_DIR = Path(tmp)

        # 正本被截斷、延伸版完好：BTCUSDT 必須挑到延伸版
        write_cache(R.DATA_DIR / "BTCUSDT_1min_OHLCV.npy",
                    pd.Timestamp("2025-05-02 00:00:00"), close=111.0)
        write_cache(R.DATA_DIR / "BTCUSDT_1min_OHLCV.to20260611.npy",
                    R.EXPECTED_1MIN_END, close=222.0)
        btc = R.load_1min("BTCUSDT")
        check("BTCUSDT 讀到延伸版（末日 2026-06-11）", btc.index[-1] == R.EXPECTED_1MIN_END)
        check("BTCUSDT 讀的不是截斷正本", float(btc["Close"].iloc[-1]) == 222.0)

        # 其餘標的沿用原檔名
        write_cache(R.DATA_DIR / "ETHUSDT_1min_OHLCV.npy", R.EXPECTED_1MIN_END, close=333.0)
        eth = R.load_1min("ETHUSDT")
        check("ETHUSDT 仍讀 {SYM}_1min_OHLCV.npy", float(eth["Close"].iloc[-1]) == 333.0)

        # 末日不符 → raise，且訊息要指出實際末日
        write_cache(R.DATA_DIR / "ADAUSDT_1min_OHLCV.npy", pd.Timestamp("2025-05-02 00:00:00"))
        try:
            R.load_1min("ADAUSDT")
            check("末日不符要 raise ValueError", False)
        except ValueError as exc:
            check("末日不符要 raise ValueError", True)
            check("錯誤訊息帶實際末日", "2025-05-02" in str(exc))

    print("\n" + ("全部通過" if not FAILURES else f"失敗 {len(FAILURES)}：{FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
