"""crypto_universal Phase A0 — universe9 1min OHLC(V) → 1H/4H/1D resample.

資料來源（皆已落地，無需下載；2026-06-11 盤點）：
  core5 (BTC/ETH/BNB/ADA/XRP)：Datas/{SYM}_1min_OHLCV.npy
      cols = Date(pd.Timestamp), Open, High, Low, Close, Volume
  alts4 (TRX/DOGE/SOL/AVAX)  ：Datas/{SYM}_1min.npy（V1-processed cache）
      cols 0-4 = Date(epoch sec), Open, High, Low, Close（raw 價格）
      ⚠️ col5 不是 Volume——已驗證為 hard-clip [0,3] 的 V1 特徵（74% 飽和於 3.0）。
      （tools/mcts_oracle/pooled_multisymbol_probe.py docstring 宣稱 col5=Volume 有誤。）

輸出：Datas/universal/{SYM}_{freq}.npy + 同名 .txt 欄位清單
  freq ∈ {1hour, 4hour, 1day}；cols = Date(epoch sec), O, H, L, C[, Volume core5 限定]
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


def load_1min(symbol: str) -> pd.DataFrame:
    """回傳 DataFrame[Date index(UTC-naive), Open, High, Low, Close, (Volume)]。"""
    if symbol in CORE5:
        arr = np.load(DATA_DIR / f"{symbol}_1min_OHLCV.npy", allow_pickle=True)
        df = pd.DataFrame({
            "Date": pd.to_datetime(arr[:, 0]),
            "Open": arr[:, 1].astype(np.float64),
            "High": arr[:, 2].astype(np.float64),
            "Low": arr[:, 3].astype(np.float64),
            "Close": arr[:, 4].astype(np.float64),
            "Volume": arr[:, 5].astype(np.float64),
        })
    else:
        arr = np.load(DATA_DIR / f"{symbol}_1min.npy", allow_pickle=True)
        df = pd.DataFrame({
            "Date": pd.to_datetime(np.asarray(arr[:, 0], dtype=np.float64), unit="s"),
            "Open": np.asarray(arr[:, 1], dtype=np.float64),
            "High": np.asarray(arr[:, 2], dtype=np.float64),
            "Low": np.asarray(arr[:, 3], dtype=np.float64),
            "Close": np.asarray(arr[:, 4], dtype=np.float64),
        })
    df = df.dropna(subset=["Close"]).sort_values("Date")
    df = df[~df["Date"].duplicated(keep="last")]
    return df.set_index("Date")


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
