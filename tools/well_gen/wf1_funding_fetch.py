"""wf1_funding_supp — Binance USDT-M 永續歷史資金費率抓取（UNIVERSE9）。

用途：live-forward 前置成本校準（用戶 2026-09-01 裁決：資金費率可先行實算，
不留給 live 實測；滑價留 live、容量/衝擊不計）。

來源：GET https://fapi.binance.com/fapi/v1/fundingRate（公開端點，1000 筆/頁分頁）。
輸出：Datas/universal/funding_{SYMBOL}.csv（欄位 funding_time_utc, rate；gitignored 快取）。
已存在快取時跳過（--force 重抓）。

執行：uv run python tools/well_gen/wf1_funding_fetch.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import DATA_DIR, UNIVERSE9  # noqa: E402

API = "https://fapi.binance.com/fapi/v1/fundingRate"
START_MS = int(pd.Timestamp("2019-09-01").timestamp() * 1000)
END_MS = int(pd.Timestamp("2026-06-12").timestamp() * 1000)  # frozen 資料端 +1d


def fetch_symbol(symbol: str) -> pd.DataFrame:
    rows, start = [], START_MS
    while True:
        url = f"{API}?symbol={symbol}&startTime={start}&endTime={END_MS}&limit=1000"
        with urllib.request.urlopen(url, timeout=30) as r:
            batch = json.loads(r.read())
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < 1000:
            break
        start = int(batch[-1]["fundingTime"]) + 1
        time.sleep(0.3)
    df = pd.DataFrame(rows)
    df["funding_time_utc"] = pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms")
    df["rate"] = df["fundingRate"].astype(float)
    return df[["funding_time_utc", "rate"]].drop_duplicates("funding_time_utc")


def main():
    force = "--force" in sys.argv
    for s in UNIVERSE9:
        out = DATA_DIR / f"funding_{s}.csv"
        if out.exists() and not force:
            print(f"{s}: cache 存在，跳過")
            continue
        df = fetch_symbol(s)
        df.to_csv(out, index=False)
        print(f"{s}: {len(df)} 筆  {df.funding_time_utc.iloc[0]} -> {df.funding_time_utc.iloc[-1]}  "
              f"mean {df.rate.mean()*1e4:+.3f}bp/8h")


if __name__ == "__main__":
    main()
