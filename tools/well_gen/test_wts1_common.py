#!/usr/bin/env python
"""wts1_common.load_1min 的 npz 來源檢查測試（合成資料，不讀 Datas/、不連 DB）。

使用者 2026-09-30 指示「同一道防線推到 wts1_common」；HH-120 複驗時點出的不對稱是
同一個 npz 在 `w1r1_c6` 會 raise、在這裡卻安靜沿用。涵蓋：

  1. 來源 sha 相符 → 正常讀，且 LOAD_START / DEV_END 的切窗語義不變
  2. 來源檔換了內容 → raise
  3. 舊 npz 沒有 src_sha256 欄位 → raise
  4. 只讀不建：raise 之後不會生出或覆寫 npz（建檔者只有 w1r1_c6）
  5. 與 w1r1_c6 共用同一套常數與檢查（兩邊行為一致，不會一個 raise 一個放行）

執行：uv run python tools/well_gen/test_wts1_common.py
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
from tools.well_gen import wts1_common as T                # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {label}{f' — {detail}' if detail and not cond else ''}")
    if not cond:
        FAILURES.append(label)


def write_src(path: Path, start, end, close: float) -> pd.DatetimeIndex:
    """合成 {SYM}_1min_OHLCV.npy（`end` 為含），跨過 LOAD_START 與 DEV_END 兩個邊界。"""
    idx = pd.date_range(start, end, freq="1min")
    arr = np.empty((len(idx), 6), dtype=object)
    arr[:, 0] = list(idx)
    for j in range(1, 5):
        arr[:, j] = close
    arr[:, 5] = 7.0
    np.save(path, arr)
    return idx


def main():
    check("DEV_END 是 well_trendsess1 spec 的 2024-12-11",
          T.DEV_END == pd.Timestamp("2024-12-11"), str(T.DEV_END))
    check("與 w1r1_c6 共用同一個 npz 檔名",
          Z.npz_path(T.CACHE, "BTCUSDT").name == "BTCUSDT_1min_ohlcv.npz")

    with tempfile.TemporaryDirectory() as tmp:
        T.DATA_DIR = W.DATA_DIR = Path(tmp)
        T.CACHE = W.CACHE = T.DATA_DIR / "wsat1_cache"
        src = Z.src_path(T.DATA_DIR, "BTCUSDT")
        npz = Z.npz_path(T.CACHE, "BTCUSDT")

        # 來源跨過 LOAD_START(2019-09-01) 與 DEV_END(2024-12-11)；每 bar 都在，但只取窗內
        idx = write_src(src, T.LOAD_START - pd.Timedelta(days=2),
                        T.DEV_END + pd.Timedelta(days=2), close=100.0)
        # 由唯一的建檔者建出帶 src_sha256 的 npz
        W.load_1min_ohlcv("BTCUSDT")
        check("w1r1_c6 建出的 npz 帶 src_sha256", Z.SRC_SHA_KEY in np.load(npz).files)

        # 1. sha 相符 → 正常讀，切窗語義不變
        p = T.load_1min("BTCUSDT")
        check("回傳六個 payload 欄位", tuple(p) == Z.PAYLOAD_KEYS, str(tuple(p)))
        lo = int(T.LOAD_START.value // 60_000_000_000)
        hi = int(T.DEV_END.value // 60_000_000_000)
        check("切窗下界 = LOAD_START（含）", int(p["m"].min()) == lo)
        check("切窗上界不含 DEV_END", int(p["m"].max()) == hi - 1)
        check("窗外的 bar 都被切掉",
              len(p["m"]) == int(((idx >= T.LOAD_START) & (idx < T.DEV_END)).sum()))

        # 2. 來源檔換內容 → raise
        write_src(src, T.LOAD_START - pd.Timedelta(days=2),
                  T.DEV_END + pd.Timedelta(days=2), close=200.0)
        try:
            T.load_1min("BTCUSDT")
            check("來源 sha 不符要 raise", False)
        except ValueError as exc:
            check("來源 sha 不符要 raise", True)
            check("訊息要說明刪掉 npz 後由誰重建",
                  "刪掉該 npz" in str(exc) and "w1r1_c6" in str(exc), str(exc))
        check("raise 後沒有自動重建（npz 仍是舊 sha）",
              str(np.load(npz)[Z.SRC_SHA_KEY]) != Z.sha256(src))

        # 3. 舊 npz 缺 src_sha256 → raise
        payload = {k: np.load(npz)[k] for k in Z.PAYLOAD_KEYS}
        np.savez(npz, **payload)
        try:
            T.load_1min("BTCUSDT")
            check("舊 npz 缺 src_sha256 要 raise", False)
        except ValueError as exc:
            check("舊 npz 缺 src_sha256 要 raise", True)
            check("缺欄位的訊息要教人刪 npz", "刪掉該 npz" in str(exc), str(exc))
        check("raise 後舊 npz 未被覆寫", Z.SRC_SHA_KEY not in np.load(npz).files)

        # 4. 只讀不建：npz 不存在時不會生出來（建檔仍只由 w1r1_c6 負責）
        npz.unlink()
        try:
            T.load_1min("BTCUSDT")
            check("npz 不存在時不該靜靜建一份", False)
        except FileNotFoundError:
            check("npz 不存在時不該靜靜建一份", True)
        check("wts1_common 沒有建出 npz", not npz.exists())

        # 5. 兩邊對同一份壞 npz 的判定一致
        W.load_1min_ohlcv("BTCUSDT")                      # 建一份與現行來源相符的
        write_src(src, T.LOAD_START, T.DEV_END, close=300.0)   # 再把來源換掉
        raised = []
        for name, fn in (("w1r1_c6", lambda: W.load_1min_ohlcv("BTCUSDT")),
                         ("wts1_common", lambda: T.load_1min("BTCUSDT"))):
            try:
                fn()
            except ValueError:
                raised.append(name)
        check("同一份來源不符的 npz，兩個讀取點都 raise",
              raised == ["w1r1_c6", "wts1_common"], str(raised))

    print("\n" + ("全部通過" if not FAILURES else f"失敗 {len(FAILURES)}：{FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
