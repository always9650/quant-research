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
#: 原始價 ＋ 口徑不明。`adjusted` 會讓 `enforce_basis` raise（不是逐列丟掉）——
#: 已還原的序列不可以再被 back-adjust 一次，剩下的列也湊不出一條完整的 raw 序列。
ACCEPT_RAW_OR_UNKNOWN: tuple = (RAW, UNKNOWN)


class PriceBasisError(RuntimeError):
    """查詢的價格口徑不符合呼叫點宣告的 `accept`。"""


_columns_cache: dict = {}
_probe_failures: set = set()


def _announce_probe_failure(key: str, exc: Exception) -> None:
    """探測失敗每個 (engine, 錯誤型別) 只印一行。

    完全靜默的話，「探測不到欄位」與「欄位還沒加」在 run log 上長得一模一樣：
    連線池耗盡／`information_schema` 權限不足／暫時性錯誤都會讓整批列被讀成
    `unknown`，`ACCEPT_RAW_OR_UNKNOWN` 一列不丟——`'adjusted'` 就這樣通關了，
    而那正是本模組要消滅的靜默。

    「一行」要靠 `splitlines()[0]` 取得，不是內插 `{exc}` 就有：真實 DBAPI 例外是
    多行的（psycopg2 的 `OperationalError` 連 hint 與 sqlalche.me 連結共四行），
    而第一行就帶原因，所以截斷不損診斷價值。本函式不內插 `engine.url`，但例外自己
    的第一行**可能帶 host／port**（認證失敗還會帶 user 名）——那不是機密外洩
    （psycopg2 不回顯密碼），但也不是「訊息不含連線資訊」。
    """
    fingerprint = (key, type(exc).__name__)
    if fingerprint in _probe_failures:
        return
    _probe_failures.add(fingerprint)
    detail = next(iter(str(exc).splitlines()), "")
    print(f"[price_basis] 探測不到口徑欄位（{type(exc).__name__}: {detail}）："
          "本輪一律當 unknown，不代表欄位還沒加", file=sys.stderr, flush=True)


def columns_available(engine) -> bool:
    """正式環境的 `tw_daily.bars` 是否已經有 HH-132 的兩個欄位。

    PR merge 之後要等下一次擷取跑 `init_schema()` 欄位才會出現，所以讀取端必須同時
    能跑在加欄位前後——直接 `SELECT price_basis` 在加欄位前會 `UndefinedColumn`。
    """
    key = str(engine.url)   # 已遮蔽密碼，當 cache 鍵用；連線一律走傳進來的 engine
    if key not in _columns_cache:
        try:
            with engine.connect() as conn:
                rows = conn.execute(text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'tw_daily' AND table_name = 'bars'"
                )).fetchall()
        except Exception as exc:   # noqa: BLE001 -- 探測失敗就當成還沒加欄位，讓 SQL 自己報錯
            _announce_probe_failure(key, exc)
            return False
        _columns_cache[key] = frozenset(r[0] for r in rows)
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

    兩種情形 raise `PriceBasisError` 而不是回一張看起來正常的表：

      * 整個查詢都被擋下——空表會一路往下游變成「這段期間沒有資料」
      * 出現 `'adjusted'` 而 `accept` 不收它——已還原的列**不能用「丟掉」處理**：
        剩下的序列不是一條完整的 raw 序列，而是中間被挖洞（或被截頭）的混口徑序列，
        而 `get_tw_daily_kline` 的結果接著會被寫成 canonical npy，之後
        `--skip-existing` 與 `load_stocks` 的 npy-first 永遠沿用那份殘缺 cache

    兩者都是同一個理由：靜默的殘缺比大聲的失敗貴。

    **只有 `'adjusted'` 吃這條 raise，NULL 與拼錯的值仍然逐列丟掉——這個不對稱是刻意的。**
    「挖洞」的後果對三者一樣成立（下游 `back_adjust_ohlcv` 用相鄰兩根的報酬認公司行動，
    被挖掉的列會讓不相鄰的兩根變相鄰、跨洞的價差被當成公司行動），界線在於**那一列是什麼**：
    `'adjusted'` 是**另一個單位**的價格，無論收或丟，拼出來的序列必然跨過口徑斷點；
    NULL 是「不知道」，而 `ACCEPT_RAW_ONLY` 的語意本來就是「只要已確認 raw 的列」——
    逐列丟掉正是它的設計用途（重建完成前那條路多半是整批被擋下 → 走上面第一種 raise）。
    拼錯的值同理（見 `_normalize`：不洗乾淨，但也不升級成 raise）。
    要改這個不對稱得連既有呼叫點的宣告一起改，不是本函式單方面能決定的。
    """
    accept = tuple(accept)
    counts = summarize(df, column)
    _announce(site, counts, accept)

    n_adjusted = counts.get(ADJUSTED, 0)
    if n_adjusted and ADJUSTED not in accept:
        raise PriceBasisError(
            f"{site}: {n_adjusted} 列標為 '{ADJUSTED}'（分布 {counts}，accept="
            f"{['unknown' if a is UNKNOWN else a for a in accept]}）。"
            "已還原的列不能靠丟掉處理——剩下的序列會是被挖洞的混口徑序列，"
            "而下游（back_adjust_ohlcv、還原係數）都假設拿到的是原始價。"
            "改讀 tw_min.klines（券商 API，一直都是原始價），"
            "或從 close（raw）＋公司行動自行重算還原序列。"
        )

    if column in df.columns:
        kept = df.loc[_normalize(df[column]).isin(accept).to_numpy()].drop(columns=[column])
    elif UNKNOWN not in accept:   # 欄位不存在＝每一列都是 UNKNOWN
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
