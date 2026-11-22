# 資料來源與 SQL Schema

> 文中以反引號標示的路徑一律以 repo 根為基準。總覽見 [`../README.md`](../README.md)。

## 資料來源

- **SQL**（預設）：PostgreSQL，**四個資料源共用同一個 DB**（名稱由 `.env` 的 `psql_db` 指定，必填、沒有預設值；1.14.10 前有內建預設庫名），以 **schema 區分資料源**，每個 schema 一張**寬表**（symbol 為欄位、非表名，以 `(symbol, 時間)` 為主鍵）。連線參數設定於 `.env`（`psql_ip`、`psql_port`、`psql_user`、`psql_psword`、`psql_db`，五個皆必填，缺任一即 raise 並列出缺的變數名）
- **npy**：預處理的 numpy 陣列，存放於 `Datas/`
- 日期分割：由 `train_end_date` / `test_start_date` 參數控制訓練/驗證/測試分區

**SQL Schema / 寬表對應**（DDL 真實來源：`stock_crawler/database/schema.sql`，欄位皆小寫）：

| schema.寬表 | 時間欄 | 主鍵 | 欄位（小寫） | 用途 |
|-------------|--------|------|--------------|------|
| `tw_daily.bars` | `date`（DATE） | `(symbol, date)` | `symbol, date, open, high, low, close, volume` ＋ `adj_close, price_basis, ingested_at`（上游 HH-132 新增，見下） | 台股日K（`kline_freq=1DAY`，symbol 含 `.tw`） |
| `us_daily.bars` | `date`（DATE） | `(symbol, date)` | 同 `tw_daily.bars`（逐欄相同） | 美股日K，30 檔（`EQUITY_UNIVERSE` 25 檔＋SPY QQQ SOXX SMH TSM），代號大寫無後綴；**一律經 `modules/us_daily.py`**（見下） |
| `tw_min.klines` | `ts`（TIMESTAMPTZ） | `(symbol, ts)` | `symbol, ts, open, high, low, close, volume, amount` | 台股 1 分K（`kline_freq=1MIN`，symbol 不含 `.tw`） |
| `crypto.klines` | `ts`（TIMESTAMPTZ） | `(symbol, ts)` | `symbol, ts, open, high, low, close, volume, quote_volume, trades` | 加密貨幣分鐘（symbol 如 `btcusdt`） |
| `rank.snapshots` | `snapshot_date` | `(snapshot_date, rank_type, rank)` | Yahoo 排行快照（RL 訓練未使用） |

`DataLoader.load_stocks()` 依 symbol / `kline_freq` 自動分派寬表查詢（皆走主鍵 `WHERE symbol = :symbol`、不掃全表）：symbol 以 `usdt` 結尾 → `crypto.klines`（非 1MIN 以 epoch floor 重採樣）；`1DAY` → `tw_daily.bars`；`1MIN` → `tw_min.klines`（symbol 去除 `.tw`）；其他值 raise `ValueError`。查詢時於 SQL 將小寫欄位 alias 回 `Date, Open, High, Low, Close, Volume`，`Date` 統一轉為 tz-naive。

## `tw_daily.bars` 的價格口徑（HH-132／HH-290／HH-302，PLATFORM_VERSION 1.6.1）

這張表的 OHLC **不保證是原始成交價**，而且**逐列分辨不出來**；上游因此加了 `price_basis`
（`'raw'` ／ `'adjusted'` ／ `NULL` ＝不知道）與 `adj_close`。
口徑為何會混掉的來龍去脈見 [`history/tw_daily_price_basis.md`](history/tw_daily_price_basis.md)。

- **`NULL` 不是「大概是 raw」**——bug (a)（`instrument_fixes.yaml` `2b3e341`、L-OP07）就是
  把它讀成「大概是 raw」的後果。舊列要有口徑只有一條路：使用者在正式環境跑上游的
  `scripts/rebuild_tw_daily_raw.py`。在那之前絕大多數歷史列仍是 `NULL`
- **`adj_close` 是 as-of 值**（寫入當時的還原收盤價），不是今天的還原價：去重走
  `ON CONFLICT DO NOTHING`、舊列永不更新，而每次除權息都會改寫整段歷史的還原價。
  要一條對得起今天的還原序列，從 `close`（raw）＋公司行動自己重算
- **任何從這張表取價格的新查詢，一律經 `modules/tw_price_basis.py`**：`select_list(engine)`
  讓查詢在加欄位前後都合法（欄位不存在時代換 `NULL` 常數），`enforce_basis(df,
  accept=…, site=…)` 要求呼叫點**明寫**三種值各自收不收。重建完成之前，橫斷面的價格／
  成交額篩選改用 `tw_min.klines`（券商 API，一直都是原始價）
- **`'adjusted'` 的列會讓 `enforce_basis` raise，不是被逐列丟掉**（1.6.1／HH-302）：
  丟掉之後剩下的不是一條完整的 raw 序列，而是被挖洞的混口徑序列，而它接著會被寫成
  canonical npy、被 npy-first 永遠沿用。要收它必須明寫 `accept=(RAW, ADJUSTED, UNKNOWN)`
- 完整契約見 NetGetStocks `docs/DATABASE.md` §2「價格口徑」

## `us_daily.bars` 的讀法（HH-670，PLATFORM_VERSION 1.7.0）

美股日線只讀 NetGetStocks 的 `us_daily.bars`，**RLHF_Quant 不再呼叫 yfinance／Alpaca**
（`tools/universal_probe/equity_fetch.py`、`tools/tw_xsec/us_probe.py` 已改寫）。一律經 `modules/us_daily.py`：

- `read_bars(symbols, start, end)`：查詢帶 `close IS NOT NULL`（每檔有一列 `date=2000-01-01` 的全 NULL 種子列）；
  缺 symbol raise（要新標的開 `[DataPlatform]` 宣告資料需求）。**`end` 請固定**——P4 排程上線後表會續抓
- `adjust_ohlc(bars)`：`factor = adj_close / close` 乘到 OHLC，等同 yfinance `auto_adjust=True`；volume 原樣
- 標 `price_basis='raw'` 的 `close`／`volume` 實測**已含 split 還原**（Yahoo `auto_adjust=False` 口徑），
  不是真實成交價；比值 `adj_close / close` 不受影響
- `adj_close` 是 as-of 值：兩批擷取之間若有 split，交界會出現假跳空——`check_asof_continuity` 在那裡 raise，不要繞過
- 對照工具：`tools/universal_probe/us_daily_compare.py`（新路徑 vs 舊 npy／舊 pkl，分開比）
