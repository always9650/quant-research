"""Step 0 — yfinance 1h macro 資料落地（P-METHO-03：先落地真實序列、禁 proxy）。

下載 7 個非加密 macro ticker 的 1h K 線 → `Datas/external/macro/{safe}_1h.parquet`，
並輸出 `fetch_log.tsv`（期間 / bar 數 / 缺漏比例 / 時區）供報告引用。

注意：
  - yfinance intraday 1h 只回溯 ~730 天（Yahoo 非官方端點硬上限）。
  - 回傳 index 為 exchange-tz aware → 一律轉 UTC 再存（與 BTC UTC epoch 對齊）。
  - bar 戳記為 bar **open** time；期貨延遲 ~15min、FX 為 indicative mid。

執行：
  uv run python tools/macro_xasset/fetch_yfinance_1h.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "Datas" / "external" / "macro"

TICKERS = {
    "NQ=F": "NQ",            # Nasdaq-100 期貨
    "ES=F": "ES",            # S&P500 期貨
    "GC=F": "GC",            # 黃金期貨
    "DX-Y.NYB": "DXY",       # 美元指數
    "EURUSD=X": "EURUSD",    # 歐元（indicative mid）
    "^IXIC": "IXIC",         # Nasdaq Composite 現貨指數
    "^TNX": "TNX",           # 10Y 殖利率
}


def fetch_one(ticker: str, safe: str) -> dict:
    df = yf.download(ticker, period="730d", interval="1h",
                     auto_adjust=False, progress=False, threads=False)
    if df is None or df.empty:
        return {"ticker": ticker, "safe": safe, "status": "EMPTY"}
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename_axis("Datetime").reset_index()
    dt = pd.to_datetime(df["Datetime"])
    dt = dt.dt.tz_convert("UTC") if dt.dt.tz is not None else dt.dt.tz_localize("UTC")
    df["Datetime"] = dt
    df = df[["Datetime", "Open", "High", "Low", "Close", "Volume"]].dropna(
        subset=["Close"]).sort_values("Datetime").reset_index(drop=True)
    # 缺漏比例：以該資產自身的 hourly 網格（首尾之間每小時）為分母，僅供 session 結構參考
    full_hours = pd.date_range(df["Datetime"].iloc[0], df["Datetime"].iloc[-1], freq="1h")
    out = OUT_DIR / f"{safe}_1h.parquet"
    df.to_parquet(out, index=False)
    return {
        "ticker": ticker, "safe": safe, "status": "OK", "bars": len(df),
        "start": str(df["Datetime"].iloc[0]), "end": str(df["Datetime"].iloc[-1]),
        "grid_hours": len(full_hours),
        "missing_ratio": round(1 - len(df) / max(len(full_hours), 1), 4),
        "file": str(out.relative_to(REPO_ROOT)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for ticker, safe in TICKERS.items():
        print(f"fetching {ticker} ({safe}) ...", flush=True)
        try:
            rows.append(fetch_one(ticker, safe))
        except Exception as e:  # 非官方 API，單一 ticker 失敗不擋其他
            rows.append({"ticker": ticker, "safe": safe, "status": f"ERROR: {e}"})
        print(f"  -> {rows[-1]}")
    log = pd.DataFrame(rows)
    log_path = OUT_DIR / "fetch_log.tsv"
    log.to_csv(log_path, sep="\t", index=False)
    print(f"\nwrote {log_path}")
    n_ok = (log["status"] == "OK").sum()
    print(f"OK {n_ok}/{len(TICKERS)}")
    if n_ok == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
