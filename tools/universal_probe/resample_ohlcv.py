"""crypto_universal Phase A0 — universe9 1min OHLCV → 1H/4H/1D resample.

資料來源（2026-06-11 私有雲 SQL 更新後由 process2npy 重建，迄 2026-06-11）：
  universe9：Datas/{SYM}_1min_OHLCV.npy
      cols = Date(pd.Timestamp), Open, High, Low, Close, Volume
  例外 BTCUSDT：Datas/BTCUSDT_1min_OHLCV.to20260611.npy
      HH-108 把 BTCUSDT 的正本截斷到 2025-05-02（與 raw／v5 家族對齊），延伸到
      2026-06-11 的那份改名保留。本工具的最終 OOS 要跑到 2026-06-11，故讀延伸版。

歷史備註：更新前 alts4 只有 V1 cache（cols 0-4 = raw OHLC、無 Volume；col5 為 hard-clip
特徵非 Volume——tools/mcts_oracle/pooled_multisymbol_probe.py docstring 有誤，見 uni_001）。

輸出：Datas/universal/{SYM}_{freq}.npy + 同名 .txt 欄位清單
  freq ∈ {1hour, 4hour, 1day}；cols = Date(epoch sec), O, H, L, C, Volume
  聚合：O=first / H=max / L=min / C=last / V=sum，UTC 左閉左標；無 bar 的窗直接略過（不補 0）。

QA：每 (symbol, freq) 報 bar 數、起迄、相對連續網格的缺口率、缺口最長段。

執行：uv run python tools/universal_probe/resample_ohlcv.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "Datas"
OUT_DIR = DATA_DIR / "universal"

CORE5 = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "XRPUSDT"]
ALTS4 = ["TRXUSDT", "DOGEUSDT", "SOLUSDT", "AVAXUSDT"]
UNIVERSE9 = CORE5 + ALTS4

FREQS = {"1hour": "1h", "4hour": "4h", "1day": "1D"}

# BTCUSDT 的正本自 HH-108 起止於 2025-05-02；延伸版另存此名。
OHLCV_FILENAME = {"BTCUSDT": "BTCUSDT_1min_OHLCV.to20260611.npy"}

EXPECTED_1MIN_END = pd.Timestamp("2026-06-11 00:00:00")


def load_1min(symbol: str) -> pd.DataFrame:
    """回傳 DataFrame[Date index(UTC-naive), Open, High, Low, Close, Volume]。

    末根 bar 必須落在 EXPECTED_1MIN_END，否則 raise：讀到被截斷的快取時要立刻
    停住，而不是安靜地少算最後一年多的 OOS。
    """
    arr = np.load(
        DATA_DIR / OHLCV_FILENAME.get(symbol, f"{symbol}_1min_OHLCV.npy"),
        allow_pickle=True,
    )
    df = pd.DataFrame({
        "Date": pd.to_datetime(arr[:, 0]),
        "Open": arr[:, 1].astype(np.float64),
        "High": arr[:, 2].astype(np.float64),
        "Low": arr[:, 3].astype(np.float64),
        "Close": arr[:, 4].astype(np.float64),
        "Volume": arr[:, 5].astype(np.float64),
    })
    df = df.dropna(subset=["Close"]).sort_values("Date")
    df = df[~df["Date"].duplicated(keep="last")]
    df = df.set_index("Date")
    end = df.index[-1]
    if end != EXPECTED_1MIN_END:
        raise ValueError(
            f"{symbol} 1min 快取止於 {end}，期望 {EXPECTED_1MIN_END}。"
            "快取可能被換成截斷版；請確認讀的是哪一個檔案再重跑。"
        )
    return df


def resample(df: pd.DataFrame, pdfreq: str) -> pd.DataFrame:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg["Volume"] = "sum"
    rs = df.resample(pdfreq, label="left", closed="left").agg(agg)
    return rs.dropna(subset=["Close"])


def qa_row(symbol: str, freq: str, rs: pd.DataFrame) -> dict:
    idx = rs.index
    full = pd.date_range(idx[0], idx[-1], freq=FREQS[freq])
    missing = len(full) - len(idx)
    # 最長連續缺口（bar 數）
    step = (full[1] - full[0]) if len(full) > 1 else pd.Timedelta(0)
    diffs = idx.to_series().diff().dropna()
    max_gap = int((diffs.max() / step) - 1) if len(diffs) and step > pd.Timedelta(0) else 0
    return {
        "symbol": symbol, "freq": freq, "bars": len(rs),
        "start": str(idx[0])[:10], "end": str(idx[-1])[:10],
        "gap_pct": round(100.0 * missing / max(len(full), 1), 3),
        "max_gap_bars": max_gap,
        "has_volume": "Volume" in rs.columns,
    }


def save(symbol: str, freq: str, rs: pd.DataFrame) -> None:
    cols = ["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in rs.columns else [])
    epoch = rs.index.view("int64") // 10**9
    out = np.column_stack([epoch.astype(np.float64)] + [rs[c].to_numpy(np.float64) for c in cols])
    stem = OUT_DIR / f"{symbol}_{freq}"
    np.save(f"{stem}.npy", out)
    (Path(f"{stem}.txt")).write_text("\n".join(["Date"] + cols) + "\n")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    rows = []
    for symbol in UNIVERSE9:
        df = load_1min(symbol)
        for freq, pdfreq in FREQS.items():
            rs = resample(df, pdfreq)
            save(symbol, freq, rs)
            rows.append(qa_row(symbol, freq, rs))
            print(f"{symbol:>9s} {freq:>5s}: {rows[-1]['bars']:>6d} bars  "
                  f"{rows[-1]['start']} → {rows[-1]['end']}  gap={rows[-1]['gap_pct']}%  "
                  f"max_gap={rows[-1]['max_gap_bars']}")
    qa = pd.DataFrame(rows)
    qa_path = OUT_DIR / "resample_qa.tsv"
    qa.to_csv(qa_path, sep="\t", index=False)
    print(f"\nQA → {qa_path}")


if __name__ == "__main__":
    main()
