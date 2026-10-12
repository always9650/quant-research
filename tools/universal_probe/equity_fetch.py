"""cross_asset_equity Phase 0 — 美股日線（NetGetStocks `us_daily.bars`）→ universal npy（drop-in）。

目的：把固定廣集合美股科技股下載為與 crypto universal 完全同格式的日線 cache，
供 tsmom_scan / loso_probe / g3_breadth 直接讀（load_close(SYMBOL, "1day")）。

格式（對齊 Datas/universal/{SYM}_1day.npy）：
  npy shape [N, 6] = [epoch_sec, Open, High, Low, Close, Volume]，epoch = 當日 00:00:00 UTC。
  配對 {SYM}_1day.txt 六行欄名：Date/Open/High/Low/Close/Volume。

關鍵協定：
  - 全還原（等同舊 yfinance auto_adjust=True）：分割/股利還原，避免 TSMOM 在 split 日出現假翻倉訊號。
    HH-670 起不再自抓 yfinance，改讀 `us_daily.bars` 並由 `modules/us_daily.py` 以
    `adj_close / close` 還原 OHLC；Volume 為上游原樣（已含 split 還原）。
  - survivorship caveat：此為「今日存活集合」，未含已下市/被併購標的（SUNW/NT…）→ 偏誤未完全消除，
    僅以「贏家+輸家混裝（INTC/IBM/CSCO/ORCL/HPQ vs AAPL/NVDA…）」緩解，明記於 design.md。
  - 標的依上市時間動態進出池（下游 pooled 已 skipna 處理錯開起點）。

執行：uv run python tools/universal_probe/equity_fetch.py --end 2026-10-09 --out-dir <dir>
輸出：<out-dir>/{SYM}_1day.npy + .txt；QA 摘要印 console。
  `--end` 必帶（上游會續抓，不固定截止日就不可重現）；`--out-dir` 也必帶、沒有預設——
  本機鏡像（Datas/universal）只由 sync_mirror.py 寫入，正式更新 cache 走資料處理 job 寫 share，不要直接覆蓋鏡像。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.us_daily import load_adjusted  # noqa: E402


# 25 檔：20 檔 pre-2005 長歷史為主 + 5 檔較新補廣度（GOOGL/CRM 2004、AVGO 2009、META/NOW 2012）
# 贏家+輸家混裝控 survivorship（INTC/IBM/CSCO/ORCL/HPQ = 相對輸家）
EQUITY_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "ADBE", "ORCL", "CSCO", "INTC", "IBM",
    "QCOM", "TXN", "AMD", "AMAT", "MU", "HPQ", "AMZN", "GOOGL",
    "INTU", "ADI", "LRCX", "KLAC", "NFLX", "CRM", "AVGO", "META", "NOW",
]

START = "2000-01-01"
COLS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def to_universal_npy(df: pd.DataFrame) -> np.ndarray:
    """OHLCV DataFrame（DatetimeIndex）→ [N,6] epoch@00:00:00UTC + OHLCV。"""
    idx = pd.to_datetime(df.index).tz_localize(None).normalize()
    epoch = idx.astype("int64").to_numpy() // 1_000_000_000  # ns → s，當日 00:00:00 UTC
    out = np.column_stack([
        epoch.astype("float64"),
        df["Open"].to_numpy(dtype="float64"),
        df["High"].to_numpy(dtype="float64"),
        df["Low"].to_numpy(dtype="float64"),
        df["Close"].to_numpy(dtype="float64"),
        df["Volume"].to_numpy(dtype="float64"),
    ])
    return out


def to_ohlcv_frame(adjusted: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """`modules.us_daily.load_adjusted` 長表 → 單檔 OHLCV（DatetimeIndex），清理規則同舊 yfinance 版。"""
    g = adjusted[adjusted["symbol"] == symbol].set_index("date").sort_index()
    raw = g.rename(columns=str.capitalize)[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return raw[(raw[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]


def fetch_one(symbol: str, adjusted: pd.DataFrame, out_dir: Path) -> dict:
    raw = to_ohlcv_frame(adjusted, symbol)
    if len(raw) == 0:
        return {"symbol": symbol, "ok": False, "reason": "empty"}
    if len(raw) < 250:
        return {"symbol": symbol, "ok": False, "reason": f"too_short({len(raw)})"}
    arr = to_universal_npy(raw)
    np.save(out_dir / f"{symbol}_1day.npy", arr)
    (out_dir / f"{symbol}_1day.txt").write_text("\n".join(COLS) + "\n")
    # QA：缺口（交易日間隔中位數的倍數）、年數
    d = np.diff(arr[:, 0]) / 86400.0
    return {
        "symbol": symbol, "ok": True, "rows": len(arr),
        "start": pd.to_datetime(arr[0, 0], unit="s").date().isoformat(),
        "end": pd.to_datetime(arr[-1, 0], unit="s").date().isoformat(),
        "years": round((arr[-1, 0] - arr[0, 0]) / 86400 / 365.25, 1),
        "max_gap_days": int(d.max()),
        "n_gap_gt7d": int((d > 7).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--end", required=True, help="含端點的截止日 YYYY-MM-DD")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="輸出目錄；不要指向本機鏡像（鏡像只由 sync_mirror.py 寫）")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    adjusted = load_adjusted(EQUITY_UNIVERSE, start=START, end=a.end)
    rows = []
    for sym in EQUITY_UNIVERSE:
        r = fetch_one(sym, adjusted, a.out_dir)
        rows.append(r)
        tag = "OK " if r.get("ok") else "FAIL"
        if r.get("ok"):
            print(f"[{tag}] {sym:6s} {r['rows']:5d} rows  {r['start']}→{r['end']}  "
                  f"{r['years']:5.1f}y  max_gap={r['max_gap_days']}d  gaps>7d={r['n_gap_gt7d']}")
        else:
            print(f"[{tag}] {sym:6s} {r.get('reason')}")
    ok = [r for r in rows if r.get("ok")]
    print(f"\n=== {len(ok)}/{len(rows)} OK；min_years={min(r['years'] for r in ok):.1f}, "
          f"max_years={max(r['years'] for r in ok):.1f} ===")
    if len(ok) < len(rows):
        print("FAILED:", [r["symbol"] for r in rows if not r.get("ok")])


if __name__ == "__main__":
    main()
