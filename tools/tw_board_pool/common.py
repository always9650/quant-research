"""Published-leaderboard pools: `rank.snapshots_twse` as the universe.

Why this exists. `tw_stock_xsec_daily` design §2 decision 5 REBUILT every board
from `tw_daily.bars` because the snapshot tables were 227/265 days long and
could not serve as a universe. That table has since been backfilled to
**2018-12-07 .. 2026-08-31 (1,704 days)**, which covers DEV and FROZEN whole.
So the rebuild is no longer forced, and the second of the two reasons G1 §8
retired the gainer arm ("the rebuilt gainer board systematically misses 57% of
OTC small caps", board_recon §3) can be tested directly instead of argued.

The first reason -- buyability -- is untouched by this and is measured here.

Three invariants, inherited from tools/tw_xsec/common.py §7 red lines:

1. **No lookahead.** A board for day t is published AFTER close(t). A pool used
   for a pm buy on day t is therefore board(t-1), shifted on the TRADING-day
   axis, never on the calendar. `board_members` does the shift; nothing else
   should.
2. **The mask is the measurement.** Published names that we cannot execute
   (no pm-VWAP in the exec cache, fails hygiene, locked at 13:00) are dropped
   -- and the drop rate IS the selection bias this study is about, so it is
   reported per pool, never silently applied.
3. **Boards on RAW quotes, returns on back-adjusted prices.** Published boards
   are already RAW by construction (they are what the exchange printed).
"""
from __future__ import annotations

import os
import sys

import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.tw_xsec.common import Panels, get_engine, norm_symbol  # noqa: E402

TABLE = "rank.snapshots_twse"

# label -> published rank_type. The four the user named plus the two controls
# already in the table; `turnover` is the incumbent pool's own board.
BOARDS = {
    "turnover":  "turnoverK",           # 成交金額排行 = 現行主池的榜
    "gain":      "changePercent_up",    # 漲幅榜
    "pricediff": "dayHighLowDiff",      # 價差榜（當日最高-最低，絕對台幣）
    "price":     "price",               # 股價榜（控制臂）
    "volume":    "volume",              # 成交量榜（控制臂）
    "loss":      "changePercent_down",  # 跌幅榜（控制臂）
}


def load_published(engine=None, table: str = TABLE) -> pd.DataFrame:
    """Long frame: date x rank_type x rank -> sym, plus the ETF/OTC tags.

    `otc` comes from the published suffix, not from our own data -- the point
    of this study is what the exchange's own board said.
    """
    engine = engine or get_engine()
    df = pd.read_sql(
        text(f"SELECT snapshot_date, rank_type, rank, symbol FROM {table}"), engine)
    df["date"] = pd.to_datetime(df.snapshot_date)
    df["sym"] = df.symbol.map(norm_symbol)
    df["otc"] = df.symbol.str.upper().str.contains(".TWO", regex=False)
    df["etf"] = df.sym.str.startswith("00")
    return df.drop(columns=["snapshot_date", "symbol"])


def board_members(pub: pd.DataFrame, board: str, p: Panels, n_top: int = 100,
                  exclude_etf: bool = True, shift: int = 1
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(members, raw_counts) for one board, aligned to the panel grid.

    `members[t, s]` is True when s was in the published top-`n_top` of `board`
    on the previous TRADING day -- i.e. the last board an investor could have
    read before the pm window of day t opened.

    `raw_counts` keeps the pre-alignment head count per day so the caller can
    separate "the board was short" from "we cannot represent these names":
    columns `published`, `in_panel`, and (when excluding) `etf`.
    """
    rt = BOARDS[board]
    b = pub[(pub.rank_type == rt) & (pub["rank"] <= n_top)]
    counts = b.groupby("date").size().rename("published").to_frame()
    if exclude_etf:
        counts["etf"] = b.groupby("date").etf.sum()
        b = b[~b.etf]

    cols = p.adj_close.columns
    b = b[b.sym.isin(cols)]
    counts["in_panel"] = b.groupby("date").size()

    m = (b.assign(v=True).pivot_table(index="date", columns="sym", values="v",
                                      aggfunc="any", fill_value=False)
         .reindex(index=p.adj_close.index, columns=cols, fill_value=False))
    # shift on the trading-day axis: the board of the previous SESSION, and
    # never a calendar day (a Monday pool must read Friday's board).
    # shift=0 is the leakage tripwire only (same-session board, published after
    # the close we bought into); production callers must leave it at 1.
    m = m.astype(bool).shift(shift).fillna(False).infer_objects(copy=False)
    return m, counts.reindex(p.adj_close.index)
