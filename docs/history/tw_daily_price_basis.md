# `tw_daily.bars` 價格口徑為何混掉（HH-132／HH-290／HH-302）

> 已結案的來龍去脈。現行契約（`modules/tw_price_basis.py` 的 `select_list` / `enforce_basis`）
> 在 [`../data_sources.md`](../data_sources.md)，以該檔為準。

擷取端一直沒有明寫 `yf.download(auto_adjust=…)`，而該參數的預設值在 yfinance 1.x 變成 `True`
（＝還原價），所以不同時期寫進來的列可能是不同口徑、而且逐列分辨不出來。
上游（NetGetStocks HH-132）因此加了 `price_basis` 與 `adj_close` 兩欄，並提供
`scripts/rebuild_tw_daily_raw.py` 讓使用者在正式環境重建舊列的口徑。
在重建跑過之前，絕大多數歷史列的 `price_basis` 仍是 `NULL`。

踩過的坑：

- **把 `NULL` 讀成「大概是 raw」** — bug (a)（`instrument_fixes.yaml` `2b3e341`、L-OP07）就是這個後果；
  修法是現行契約要求呼叫點明寫 `accept=…`，不給「預設當 raw」的空間
- **把 `'adjusted'` 的列逐列丟掉**（修於 1.6.1／HH-302）— 丟掉之後剩下的不是一條完整的 raw 序列，
  而是被挖洞的混口徑序列，而它接著會被寫成 canonical npy、被 npy-first 永遠沿用；
  因此 `enforce_basis` 改為 raise
- **把 `adj_close` 當成今天的還原價** — 它是 as-of 值（寫入當時的還原收盤價）：去重走
  `ON CONFLICT DO NOTHING`、舊列永不更新，而每次除權息都會改寫整段歷史的還原價

完整契約見 NetGetStocks `docs/DATABASE.md` §2「價格口徑」。
