#!/usr/bin/env python
"""kline_signal_accuracy.split_train_valid_test 的 test 段上界測試（合成資料，不讀 Datas/、不連 DB）。

涵蓋 HH-119 第 3 項：
  1. test 段預設止於 TEST_END = 2025-05-02 00:00（含），之後的 bar 不進 test
  2. test_end 可覆寫
  3. train / valid 不受 test_end 影響（train_end / test_start 語義不動）

執行：uv run python tools/feature_diagnostics/test_kline_signal_accuracy.py
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]   # tools/<instrument>/ 位於 repo 根下兩層
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd                                            # noqa: E402

from tools.feature_diagnostics import kline_signal_accuracy as K  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {label}{f' — {detail}' if detail and not cond else ''}")
    if not cond:
        FAILURES.append(label)


def synth() -> pd.DataFrame:
    """每日一根，跨過 train_end（2022-01-01）與 TEST_END（2025-05-02），並延伸到 2026-06。"""
    dates = pd.date_range("2020-01-01", "2026-06-11", freq="1D")
    return pd.DataFrame({"Date": dates, "Close": range(len(dates))})


def main():
    df = synth()
    test_end_ts = pd.to_datetime(K.TEST_END)
    sp = K.split_train_valid_test(df)

    check("TEST_END 是凍結 test 終點 2025-05-02 00:00",
          K.TEST_END == "2025-05-02 00:00:00", K.TEST_END)
    check("test 段不含 TEST_END 之後的 bar", sp["test"]["Date"].max() <= test_end_ts,
          str(sp["test"]["Date"].max()))
    check("TEST_END 本身算在 test 內（上界含）",
          (sp["test"]["Date"] == test_end_ts).any())
    check("延伸尾端確實被擋掉（來源有 2026 的 bar）",
          df["Date"].max() > test_end_ts and len(sp["test"]) < (df["Date"] >= "2022-01-01").sum())

    # train / valid 的語義不變：合起來就是 Date < train_end 的全部
    train_full = df[df["Date"] < pd.to_datetime("2022-01-01")]
    check("train + valid = Date < train_end 的全部",
          len(sp["train"]) + len(sp["valid"]) == len(train_full))
    check("train 佔 rate=0.7", len(sp["train"]) == int(len(train_full) * 0.7))
    check("valid 尾端仍止於 train_end 之前",
          sp["valid"]["Date"].max() < pd.to_datetime("2022-01-01"))

    # test_end 可覆寫
    narrow = K.split_train_valid_test(df, test_end="2023-01-01")
    check("test_end 可覆寫", narrow["test"]["Date"].max() == pd.to_datetime("2023-01-01"))
    check("覆寫後 train / valid 不變",
          len(narrow["train"]) == len(sp["train"]) and len(narrow["valid"]) == len(sp["valid"]))

    print("\n" + ("全部通過" if not FAILURES else f"失敗 {len(FAILURES)}：{FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
