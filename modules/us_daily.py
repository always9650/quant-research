"""美股日線讀取：NetGetStocks `us_daily.bars` → 全還原 OHLC（HH-670）。

架構硬規則：NetGetStocks 是唯一呼叫 yfinance／Alpaca 的程序，下游只讀資料庫。
本模組取代 `tools/universal_probe/equity_fetch.py`（yfinance）與
`tools/tw_xsec/us_probe.py`（Alpaca）原本各自的取數。

上游口徑（NetGetStocks `docs/DATABASE.md`「us_daily.bars」、`docs/price-basis.md`）：

    open high low close volume   `price_basis='raw'` 的 OHLCV
    adj_close                    該列 `ingested_at` **當時**的還原收盤價（as-of，舊列永不更新）

下游要的是等同 yfinance `auto_adjust=True` 的序列（分割／股利還原，避免 TSMOM 在
split 日出現假翻倉），所以還原在這裡做：`factor = adj_close / close` 乘到 OHLC。
`volume` 原樣傳出、不乘 factor（factor 含股利，股利不該改量）。

已知的兩件事（HH-670 實測，2026-10-12）：

  * 這張表標 `'raw'` 的 `close`／`volume` **已含 split 還原**（Yahoo `auto_adjust=False`
    的口徑，例：NVDA 2024-06-07 `close=120.89`，10:1 split 前的真實成交價約 1208）。
    對 `adj_close / close` 無影響——兩欄同一 split 尺度，比值只剩股利——但
    `close` 不能當成「真實成交價」用
  * as-of 的後果：某檔在兩次擷取之間發生 split，舊列停在舊尺度、新列在新尺度，
    兩邊各自的 factor 都 ≈ 1，還原序列會在擷取交界出現假跳空。
    `check_asof_continuity` 在交界處擋下 ≥ 約 1.5 倍的跳空（2:1 以上的 split）
    （目前每檔只有一批擷取，不會觸發；P4 排程續抓後才可能出現）。
    **擋不到的**：3:2、5:4 這類小比例 split（|log| ≤ ln 1.5 ≈ 0.405，當天價格逆向就放過），
    以及除息日落在新批次時舊列沒被往下調的股利（約 0.5～2% 的未還原跌幅）。
    這兩種由上游在公司行動時重寫該檔歷史負責（HH-670 已開 [DataPlatform]）；
    `tests/test_us_daily.py` 以 ratio=1.25 不 raise 釘住這個限制

查詢一律帶 `close IS NOT NULL`：每檔另有一列 `date=2000-01-01` 的種子列（全 NULL）。
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sqlalchemy import bindparam, text

RAW = "raw"
#: 交界處還原日報酬超過此值即視為 as-of 斷點。只擋 ≥ 約 1.5 倍的公司行動（2:1 split ＝ |log| 0.69）；
#: 3:2／5:4 split 與跨批次股利**不擋**，由上游重寫歷史負責（見模組 docstring）
ASOF_MAX_ABS_LOGRET = float(np.log(1.5))

BAR_COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume",
               "adj_close", "price_basis", "ingested_at"]

_SQL = (
    "SELECT symbol, date, open, high, low, close, volume, adj_close, price_basis, ingested_at "
    "FROM us_daily.bars "
    "WHERE symbol IN :syms AND close IS NOT NULL"
)


class UsDailyError(RuntimeError):
    """讀到的列不符合本模組的口徑假設（不是 raw、缺 adj_close、as-of 斷點）。"""


def build_query(start: str | None = None, end: str | None = None):
    """組查詢；種子列由 `close IS NOT NULL` 排除，`end` 為含端點的右界。"""
    sql = _SQL
    if start is not None:
        sql += " AND date >= :start"
    if end is not None:
        sql += " AND date <= :end"
    sql += " ORDER BY symbol, date"
    return text(sql).bindparams(bindparam("syms", expanding=True))


def read_bars(symbols: Sequence[str], start: str | None = None, end: str | None = None,
              engine=None) -> pd.DataFrame:
    """唯讀查 `us_daily.bars`，回傳長表（`BAR_COLUMNS`），`date` 為 naive Timestamp。

    `end` 請固定（上游 P4 前無排程，之後會續抓）；不帶就是「讀到哪算哪」，結果不可重現。
    """
    if engine is None:
        from tools.tw_xsec.common import get_engine
        engine = get_engine()
    params = {"syms": [s.upper() for s in symbols]}
    if start is not None:
        params["start"] = start
    if end is not None:
        params["end"] = end
    df = pd.read_sql(build_query(start, end), engine, params=params)
    df["date"] = pd.to_datetime(df["date"])
    missing = sorted(set(params["syms"]) - set(df["symbol"]))
    if missing:
        raise UsDailyError(f"us_daily.bars 沒有這些 symbol：{missing}"
                           "（要新標的走 [DataPlatform] 資料需求，不要自抓）")
    return df[BAR_COLUMNS]


def check_asof_continuity(bars: pd.DataFrame,
                          max_abs_logret: float = ASOF_MAX_ABS_LOGRET) -> None:
    """擷取批次交界（`ingested_at` 換值的那一列）的還原日報酬不得超過 `max_abs_logret`。

    同一批擷取內 split 已由 `adj_close` 吸收；跨批次則沒有——舊列的 as-of 值不會更新。
    交界處大跳空 ≈ 兩批之間發生了公司行動，該由上游重寫歷史，不是下游猜 split 比例。
    這是**粗篩**：小比例 split 與跨批次股利落在門檻內，不會 raise（見模組 docstring）。
    """
    bad = []
    for sym, g in bars.sort_values(["symbol", "date"]).groupby("symbol", sort=False):
        adj = g["adj_close"].to_numpy(dtype="float64")
        ing = g["ingested_at"].to_numpy()
        if len(g) < 2:
            continue
        boundary = ing[1:] != ing[:-1]
        lr = np.abs(np.diff(np.log(adj)))
        hit = boundary & (lr > max_abs_logret)
        bad += [(sym, g["date"].iloc[i + 1].date().isoformat(), round(float(lr[i]), 4))
                for i in np.flatnonzero(hit)]
    if bad:
        raise UsDailyError(
            f"as-of 斷點：擷取批次交界的還原日報酬 |log| > {max_abs_logret:.3f}：{bad[:10]}"
            "——疑似兩批擷取之間有 split，請開 [DataPlatform] 請上游重寫該檔歷史")


def adjust_ohlc(bars: pd.DataFrame) -> pd.DataFrame:
    """`factor = adj_close / close` 乘到 OHLC，得到等同 yfinance `auto_adjust=True` 的序列。

    回傳長表：symbol, date, open, high, low, close（皆已還原）, volume（原樣）, factor。
    不是 `'raw'` 的列、缺 `adj_close` 的列一律 raise——混口徑的序列不能還原。
    """
    if bars.empty:
        raise UsDailyError("沒有列可還原（區間或 symbol 錯？）")
    basis = bars["price_basis"].fillna("NULL")
    if (basis != RAW).any():
        raise UsDailyError(f"非 raw 口徑的列：{basis[basis != RAW].value_counts().to_dict()}")
    if bars["adj_close"].isna().any() or (bars["close"] <= 0).any():
        raise UsDailyError("adj_close 缺值或 close ≤ 0，無法計算還原係數")
    check_asof_continuity(bars)
    out = bars[["symbol", "date"]].copy()
    factor = bars["adj_close"].to_numpy(dtype="float64") / bars["close"].to_numpy(dtype="float64")
    for c in ("open", "high", "low", "close"):
        out[c] = bars[c].to_numpy(dtype="float64") * factor
    out["volume"] = bars["volume"].to_numpy(dtype="float64")
    out["factor"] = factor
    return out.reset_index(drop=True)


def load_adjusted(symbols: Sequence[str], start: str | None = None, end: str | None = None,
                  engine=None) -> pd.DataFrame:
    """`read_bars` + `adjust_ohlc`。"""
    return adjust_ohlc(read_bars(symbols, start, end, engine))


def close_panel(adjusted: pd.DataFrame) -> pd.DataFrame:
    """長表 → 寬表（index=`d` 日期，columns=`sym`），值為還原收盤價。

    索引與欄名沿用舊 `Datas/us_daily.pkl`（`fetch_alpaca_daily` 的 pivot）以免下游改動。
    """
    out = adjusted.pivot(index="date", columns="symbol", values="close").sort_index()
    out.index.name, out.columns.name = "d", "sym"
    return out
