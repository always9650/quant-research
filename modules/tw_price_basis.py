"""`tw_daily.bars` 的價格口徑（HH-132 / HH-290）。

這張表的 OHLC **不保證是原始成交價**。擷取端一直沒有明寫 `yf.download(auto_adjust=...)`，
而該參數的預設值在 yfinance 1.x 變成 `True`（＝還原價），所以不同時期寫進來的列可能是
不同口徑、而且**逐列分辨不出來**。NetGetStocks HH-132 因此加了兩個欄位：

    price_basis   'raw' ＝原始成交價 ／ 'adjusted' ＝已被除權息還原 ／ NULL ＝不知道
    adj_close     該列 `ingested_at` **當時**的還原收盤價（as-of 值，不是今天的還原價）

`NULL` 不是「大概是 raw」——bug (a)（`instrument_fixes.yaml` `2b3e341`、L-OP07）就是把它
讀成「大概是 raw」的後果。舊列要有口徑只有一條路：使用者在正式環境跑 NetGetStocks 的
`scripts/rebuild_tw_daily_raw.py`。在那之前絕大多數歷史列仍是 `NULL`。

本模組不替任何呼叫點猜口徑，只做兩件事：讓查詢**一定選得到**這兩欄
（`select_list()`），以及讓呼叫點**明寫**它接受哪幾種值（`enforce_basis()`）。

完整契約見 NetGetStocks `docs/DATABASE.md` §2「價格口徑」。
"""
from __future__ import annotations

import sys
from collections.abc import Iterable, Sequence

import pandas as pd
from sqlalchemy import text

RAW = "raw"
ADJUSTED = "adjusted"
UNKNOWN = None          # SQL NULL：口徑不明

BASIS_COLUMN = "price_basis"
ADJ_CLOSE_COLUMN = "adj_close"

#: 只接受已確認的原始價。重建跑完之前，這組在絕大多數區間會讀到空結果。
ACCEPT_RAW_ONLY: tuple = (RAW,)
#: 原始價 ＋ 口徑不明。`adjusted` 會被擋下——已還原的序列不可以再被 back-adjust 一次。
ACCEPT_RAW_OR_UNKNOWN: tuple = (RAW, UNKNOWN)


class PriceBasisError(RuntimeError):
    """查詢的價格口徑不符合呼叫點宣告的 `accept`。"""


_columns_cache: dict = {}


def columns_available(engine) -> bool:
    """正式環境的 `tw_daily.bars` 是否已經有 HH-132 的兩個欄位。

    PR merge 之後要等下一次擷取跑 `init_schema()` 欄位才會出現，所以讀取端必須同時
    能跑在加欄位前後——直接 `SELECT price_basis` 在加欄位前會 `UndefinedColumn`。
    """
    try:
        key = str(engine.url)   # 已遮蔽密碼，當 cache 鍵用；連線一律走傳進來的 engine
        if key not in _columns_cache:
            with engine.connect() as conn:
                rows = conn.execute(text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'tw_daily' AND table_name = 'bars'"
                )).fetchall()
            _columns_cache[key] = frozenset(r[0] for r in rows)
    except Exception:   # noqa: BLE001 -- 探測失敗就當成還沒加欄位，讓 SQL 自己報錯
        return False
    return {BASIS_COLUMN, ADJ_CLOSE_COLUMN} <= _columns_cache[key]


def select_list(engine, *, with_adj_close: bool = True) -> str:
    """回傳可直接拼進 SELECT 的欄位片段，欄名在加欄位前後都一樣。

    欄位還不存在時代換成 `NULL` 常數：呼叫端因此永遠拿得到 `price_basis` 欄，而
    「欄位不存在」與「舊列沒有口徑」本來就是同一件事（都是不知道）。
    """
    have = columns_available(engine)
    parts = []
    if with_adj_close:
        parts.append(ADJ_CLOSE_COLUMN if have
                     else f"NULL::double precision AS {ADJ_CLOSE_COLUMN}")
    parts.append(BASIS_COLUMN if have else f"NULL::text AS {BASIS_COLUMN}")
    return ",".join(parts)


def _normalize(series: pd.Series) -> pd.Series:
    """把 NaN / None / 空字串統一成 `UNKNOWN`，其餘保持原字串（大小寫不正規化）。

    刻意不做 `.lower()`：NetGetStocks 的 CHECK 只允許小寫兩值，拼錯的值必須被當成
    「不是我接受的口徑」擋下來，而不是被我們洗乾淨。
    """
    s = series.astype(object).where(series.notna(), UNKNOWN)
    return s.where(s != "", UNKNOWN)


def summarize(df: pd.DataFrame, column: str = BASIS_COLUMN) -> dict:
    """`{口徑: 列數}`；`UNKNOWN` 以 `'unknown'` 為鍵，方便寫進 yaml / json。"""
    if column not in df.columns:
        return {"unknown": int(len(df))}
    counts = _normalize(df[column]).value_counts(dropna=False).to_dict()
    return {("unknown" if k is UNKNOWN else str(k)): int(v) for k, v in counts.items()}


_announced: set = set()


def _announce(site: str, counts: dict, accept: Sequence) -> None:
    """同一個 (site, 出現過的口徑, accept) 每個行程只印一行。

    `get_tw_daily_kline` 是逐標的呼叫（全宇宙 1443 檔），逐次印會把 1443 行同樣的話
    灌進 run log；但完全不印，宣告就只存在於程式碼裡、run log 上看不出當天讀到什麼。
    鍵刻意只取口徑的**集合**、不含列數——否則每檔列數不同，等於沒有去重。
    """
    key = (site, tuple(sorted(counts)), tuple(accept))
    if key in _announced:
        return
    _announced.add(key)
    shown = ["unknown" if a is UNKNOWN else a for a in accept]
    print(f"[price_basis] {site}: {counts} (accept={shown})", file=sys.stderr, flush=True)


def enforce_basis(df: pd.DataFrame, *, accept: Iterable, site: str,
                  column: str = BASIS_COLUMN) -> pd.DataFrame:
    """丟掉 `price_basis` 不在 `accept` 內的列，並把口徑分布記進 `df.attrs`。

    `accept` 必須明寫，`UNKNOWN`（NULL）要算一種值：三種值各自是接受還是拒絕，由
    呼叫點負責決定，本函式不給預設值。

    整個查詢都被丟掉時 raise `PriceBasisError` 而不是回空表——空表會一路往下游變成
    「這段期間沒有資料」，那正是這兩個欄位要消滅的那種靜默錯誤。
    """
    accept = tuple(accept)
    counts = summarize(df, column)
    _announce(site, counts, accept)

    if column in df.columns:
        keep = _normalize(df[column]).isin(accept).to_numpy()
        kept = df.loc[keep].drop(columns=[column])
    else:   # 欄位不存在＝每一列都是 UNKNOWN
        keep = None
        if UNKNOWN not in accept:
            kept = df.iloc[:0]
        else:
            kept = df

    n_dropped = len(df) - len(kept)
    if len(df) and not len(kept):
        raise PriceBasisError(
            f"{site}: {len(df)} 列全部被價格口徑擋下（分布 {counts}，accept="
            f"{['unknown' if a is UNKNOWN else a for a in accept]}）。"
            "NULL 的列要先由使用者在正式環境跑 NetGetStocks "
            "scripts/rebuild_tw_daily_raw.py 才會有口徑；或改讀 tw_min.klines（原始價）。"
        )

    kept = kept.copy()
    kept.attrs[BASIS_COLUMN] = {
        "site": site,
        "accept": ["unknown" if a is UNKNOWN else a for a in accept],
        "counts": counts,
        "rows_dropped": int(n_dropped),
    }
    return kept
