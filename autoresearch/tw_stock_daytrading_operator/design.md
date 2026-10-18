# tw_stock_daytrading_operator — design（第二輪：空方執行層量測，2026-09-11 凍結）

> 上一輪（情報化：pilot 3 部 + y0000 10 部、字幕優先管線、claims_ledger、L-OP01）已合併 `tw-daily`。
> 本輪只做 **執行成本結構的量測**，不是 alpha 搜尋。所有結果寫成「成本結構」，不寫成「策略」。
> 執行前凍結本檔 §3–§5 的定義與 kill criterion；跑出數字後不得改動（可補記 §7）。

## 0. 定位與紀律

| 項 | 約束 | 來源 |
|---|---|---|
| 測試面 | DEV 2019-01-29..2024-12-31 **已花**；FROZEN 2025-01-02..2026-08-06 **已花**（2026-09-09 census 消費）；2026-09-03 之後才乾淨 | strong_move closure §6、L-FT01、L-TWX09 |
| 歷史面地位 | **只量測不宣稱**。任何正讀數只能寫成「值得前向量測」，不得寫成「有 edge」 | plan §H-EVENT 註 |
| 不重開 | L-TSM09/10（當沖多方、三大指標）、L-TWX06（漲幅榜）不重跑 | baseline §B |
| 滑價 | 空方不得繞過 L-TSM11：**零滑價與帶滑價（0.5·rs30 + 0.5·rspc，census 慣例）兩線都報** | census §1 |
| 法規數字 | 影片來的費率／規章一律 `needs_regulatory_check`，不進 kill criterion；**kill criterion 只用交易所公告的實際資料**（§2） | ledger §3 |
| 價軌 | exec cache 與日線 panel 是兩條還原價軌（per-symbol 常數比值中位 1.017）；**同軌相除**。本輪新工具自行從 `tw_min.klines` 拉 raw 分 K，日內比值全在 raw 同軌；跨日（t→t+1）比值用日線 adj 軌或確認無除權息後用 raw | L-TSM12 |
| 時間窗 | `tw_min.klines.ts` 是台北 wall clock 貼 UTC 標籤，**一律 `ts::time` 過濾，禁 bar 序號、禁時區轉換**（2025 前無成交分鐘未回補） | tw_xsec common 不變量 3 |
| 池層鎖死 | 漲停／跌停剔除在**池層雙邊**（09:30 前已鎖漲停或鎖跌停者不進池），13:00 快照不可用於早盤決策 | L-TWX02、census `am_pool` |

## 1. 三套制度（來自 pilot_intel §1，本輪對照交易所資料後定稿）

| 制度 | 方向 | 成本 | 觸發 | 交易所資料 |
|---|---|---|---|---|
| 融資 | 多方 | 利息年利率 5~7%（`needs_regulatory_check`） | 信用戶開倉 | — |
| 融券（資券當沖＝路線 B） | 空方 | 證交稅 **不減半** 0.3% → 來回 **58.5 bps**；融券費 + 保證金 90% | 先借到券才能賣 | 融券差額 → 證金公司**標借**（`BFIB8U`，2005-01 起，元/股/日，上限 7%×收盤）——**是路線 B 的尾部，不是路線 A 的** |
| 現股當沖放空（路線 A） | 空方 | 來回 43.5 bps（稅減半） | 無券放空、當日必須買回 | 鎖死買不回 → 券商「**應付現股當日沖銷券差借券**」（TWSE `BFIF8U` 2014-05 起、TPEx `intraday/fee` 2015-06 起）：**費率 = 當日收盤價 × 股數 × 費率/日，上限 7%**；隔日強制回補 |

> 兩個公開序列都可回補到 2019 之前，所以 P-OP-01 (b') **用實際費率**，[0, 7%] 兩端另列為敏感度欄（§3.3）。
> 影片說的「借券每天 3~7%」對應的是 `BFIF8U` 的高費率端（2025-02-19 南亞科鎖死日有 16,000 股成交在 7.000%）；影片沒錯，但那是尾部不是中位。

## 2. 資料

| 資料 | 來源 | 用途 |
|---|---|---|
| 日線 | `tw_daily.bars` → `Panels`（raw/adj 兩軌） | 池衛生、gap 訊號、前日漲停旗標、隔夜跳空 (b) |
| 執行窗 | `Datas/tw_strong_move_intraday.pkl`（census 同一份 cache：`vw30/vwpc/rs30/rspc/v_day/...`） | 重現 census §2.5 基準、滑價尺度、池 |
| 分 K | `tw_min.klines`（只拉觸發名單 + 每日 20 檔隨機池名；wall clock） | 鎖死判定、末 N 分鐘、lo30、breakdown 觸發分鐘、raw vwpc/vw30 |
| 券差借券費率 | TWSE `rwd/zh/dayTrading/BFIF8U?date=YYYYMM01`、TPEx `www/zh-tw/intraday/fee?date=YYYY/MM/01`（逐月）→ `Datas/tw_daytrade_borrow_fee.pkl` | (b') 實際費率（股數加權） |

漲停價 = `floor(前收 × 1.1 / tick) × tick`，tick 依結果價位（<10:0.01、<50:0.05、<100:0.1、<500:0.5、<1000:1、≥1000:5）。

## 3. P-OP-01 — gap top-10 空方（路線 A）鎖死尾部

### 3.1 對象
- 日：DEV 可評分日（census 同：池 ≥ 20 檔）。
- 池：census `am_pool`（衛生 floor + 20 日 1min 完備 + `vw30/vwpc(t−1) − 1 < +9.5%`）**再加** `> −9.5%`（雙邊）。
- 籃子 S_t：池內 `adj_open(t)/adj_close(t−1) − 1` 前 10 名（= census §2.5 `gap k=10`）。
- 基準腿：空 `vw30`（09:01–09:30 VWAP）→ 補 `vwpc`（13:00–13:25 VWAP），毛利 G = `vw30/vwpc − 1`（raw 同軌）。**先重現 census 零滑價 +42.9 bps 才往下走**（容差 ±2 bps）。

### 3.2 定義（凍結）
- **lock**（收盤鎖死）：`last_print(13:30 bar close) == LU(t)` **且** 末 N=15 分（`ts::time ≥ 13:15`，volume>0 的 bar）`min(low) ≥ LU(t)`。並報寬鬆版 `close == LU`（loose）與 `high == LU`（touch）供對照，但 (c) 只用 lock。
- **(a)** `p_lock = #lock / #籃子格`。
- **(b)** 強制回補額外損失 `extra = cover(t+1) / vwpc_raw(t) − 1`，cover 兩版：`open(t+1)`（raw 日線，主）與 `vw30_raw(t+1)`（副）；跨日有除權息（adj/raw 因子 t 與 t+1 不同）者剔除並報剔除數。
- **(b')** `fee = 股數加權平均費率(sym, t)`（TWSE ∪ TPEx）；該 (sym,t) 無公告筆 → 用當日全市場股數加權中位補、並報覆蓋率。敏感度：`fee=0` 與 `fee=7%` 兩端各算一次 (c)。
- **(c)** 路線 A 真實期望（bps/場）：`c = G_med − 43.5 − p_lock × E[extra + fee | lock]`，G_med = 四折逐折日均的中位（census 同會計）。帶滑價版：`c_slip = c − median(0.5·rs30 + 0.5·rspc | S_t)`。

### 3.3 kill criterion（凍結）
- **`c ≤ 0`（零滑價、實際費率）→ 路線 A 死**。空方軸只剩路線 B，須以 58.5 bps 重跑 census §2.5 十二格（零滑價 + 帶滑價兩線）。
- `c > 0` 但 `c_slip ≤ 0` → 與 L-TSM11 同結論（全落在滑價），路線 A 標「未死但無法宣稱」，同樣重跑 58.5 作對照。
- 兩端敏感度（fee=0 / fee=7%）只作報表，不改判定。

## 4. H-OP-02 — 盤中 breakdown 空方（R06/R14/E9）

### 4.1 觸發（凍結）
- 候選名單 T_t = {前日收盤鎖漲停（日線代理：`raw_ret(t−1) ≥ 9.5%` 且 `close(t−1) ≥ high(t−1)×0.999`）} ∪ {gap top-10(t)}，且 ∈ 池(t)（§3.1 雙邊池）。
- `lo30 = min(low | 09:01 ≤ ts::time ≤ 09:30, volume>0)`。
- 觸發 = 第一根 `09:30 < ts::time ≤ 12:30` 且 `low < lo30` 的 bar；進場價 = 該 bar `close`（保守；另報 `lo30` 觸價成交的樂觀版）。12:30 後才跌破不進（無持有時間）。
- 出場 = `vwpc_raw(t)`（13:00–13:25 VWAP）。空方毛利 `g = entry/exit − 1`。

### 4.2 成本
- 路線 A：43.5 + `p_lock|trig × E[extra + fee | lock, trig]`（在觸發交易集上重算鎖死尾部）。
- 路線 B：58.5（融券可得性、平盤下放空限制**不建模**，報表註明）。
- 兩條路線各報零滑價與帶滑價（0.5·rs30 + 0.5·rspc）。

### 4.3 必報
- 觸發頻率：每檔每月觸發次數（在有觸發的檔上），與全池 symbol-month 的觸發率；H-EVENT (a) 判準 **< 3 次/檔/月**。
- 條件期望與勝率、逐年、四折。
- **Null 1**（同名同日、隨機分鐘）：同一 (t,sym) 集合，進場分鐘 ~ U(09:31..12:30)，同會計，200 draws，p95。→ 測「breakdown 時點」是否有訊息（名字選擇已由 census 量過）。
- **Null 2**（隨機池名、隨機分鐘）：每日抽同數量 n_t 的池名（每日固定 20 檔隨機池 cache），隨機分鐘，200 draws，p95。

### 4.4 kill criterion（凍結）
- 兩條路線零滑價淨值皆 ≤ 0 → **H-OP-02 死**，併入 L-TSM11（空方軸關閉）。
- 任一路線零滑價淨值 > 0，但 ≤ Null 1 p95 **或** ≤ Null 2 p95 → 死（時點無訊息）。
- 通過以上但帶滑價 ≤ 0 → 「未死、全落在滑價」（同 L-TSM11 形狀），只准寫進前向量測候選。
- 頻率 ≥ 3 次/檔/月 → 不算事件式（H-EVENT (a) 敗），結果只是 census 重跑，不得另立。

## 5. H-OP-03 — census 全池按價位分箱（R29）

- 對象：census `am_pool` 全池、DEV 可評分日，腿 = am（`vwpc/vw30 − 1`，多方日內腿，毛利）。
- 分箱依 `raw_close(t−1)`：<10、10–35、35–100、100–350、>350。
- 每箱報：n、毛利 mean/median、%>0、`tick_bps` 中位（tick/價 × 1e4）、tick/成本比（成本 23.0 與 43.5 兩檔）。
- Null：每箱每日從全池抽同樣本數，200 draws，日均的 p95。
- **kill**：無任何箱 `mean > +23 bps` 且 `> null p95` → **R29 死**（tick/價位條件不能救日內腿），H-OP-01 不開。

## 6. 工具與輸出

| 工具（`tools/tw_daytrading_operator/`，主 repo；worktree 內 symlink） | 輸出 |
|---|---|
| `fetch_daytrade_borrow_fee.py` | `Datas/tw_daytrade_borrow_fee.pkl` |
| `short_exec.py`（P-OP-01 + H-OP-02，一次拉分 K） | `reports/p_op_01.tsv`、`reports/h_op_02.tsv`、分 K 衍生 cache `Datas/tw_operator_short_exec.pkl` |
| `short_census.py`（census §2.5 以任意 `--cost-bps` 重跑，零滑價 + 帶滑價） | `reports/short_census_{cost}.tsv` |
| `price_bucket_census.py`（H-OP-03） | `reports/h_op_03.tsv` |

報告：`reports/short_exec_measurement.md`（P-OP-01 / H-OP-02 / 路線 A/B 成本結構表）、`reports/h_op_03_price_bucket.md`。
TSV 依 `_common.md` §0.2；`decision` 只用 `GateFail` / `Noise` / `Keep`（Keep 在本輪語意 = 「進前向量測候選」，非採用）。

## 7. 執行後補記（不得改 §3–§5；2026-09-11 填）

- census 基準重現：DEV 空方毛利四折中位 +86.2 → 零滑價淨 +42.7（census +42.9，容差內）。第一版把空方毛利寫成 `vw30/vwpc − 1`（+97.6，重現失敗），改為正確的 `1 − vwpc/vw30`（相對進場名目）後通過；尾部與費用同樣改以進場名目為分母。
- 費率回補：TWSE 逐月 JSON 有 `'-'` 佔位列（無成交日）與個別數值欄 `'-'`（2024-05），皆跳過；TPEx 憑證鏈缺 SKI 被 Python 3.13 拒絕，改走 `curl` 子行程（驗證保留）。
- 鎖死格中 30.6%（DEV）/ 32.3%（2025–26）無券差借券公告筆，以當日加權中位補（285 / 214 bps），fee=0 欄為下界。
- 跨日除權息剔除：DEV 2 格、2025–26 2 格。
- 分 K 尾端：13:26–13:29 為零量填充 bar，13:30 為收盤集合競價 bar；鎖死判定只看 volume>0 的 bar。
- 2025–26 面可評分日止於 2026-09-03（20 日完備條件），含乾淨面邊界一日。
- 判定：P-OP-01 DEV pooled 走 §3.3 第二支（c>0、c_slip≤0 → 未死不可宣稱）；2025–26 面走第一支 KILL；T002 已跑；H-OP-02 依 §4.4 第一與第二條皆觸發 → 死；H-OP-03 依 §5 → R29 死。
- §6 所列 `reports/h_op_03_price_bucket.md` 併入 `reports/short_exec_measurement.md` §5，不另立檔。

### 7.1 同日修正（第二版數字為準）
- **發現 `tw_daily.bars` close 為除權息還原價**（2019 與分 K 比值中位 1.205，2024 起 1.0）。第一版以它當前收算漲停價、當隔日開盤 → 2019–2023 鎖死漏判（p_lock 4.6% → 修正 **18.3%**）、E[extra] 早年失真（2019 −420 → +164）。修法：前收改用 exec cache `px_last`（`Datas/tw_min_close_panel.pkl`），隔日回補改用隔日首根成交 bar open，除權息偵測改為日線 adj 隔夜報酬 vs 分 K 隔夜報酬相差 >1%。§3.2 的定義文字不變，只是「raw 日線」在資料上不存在、改為同義的分 K 同軌值。
- 修正後判定：P-OP-01 兩面皆走 §3.3 **第一支 KILL**（DEV c −67.0、2025–26 −79.7；fee=0 仍 −14 / −22）；H-OP-02 淨 A −29.2（原 −21.9），判定不變；H-OP-03 分箱價改分 K 軌，五箱仍全負。
- 第一版報的「鎖死率 0.4% → 26% 的 regime 趨勢」**撤回**：修正後八個年度鎖死率 7–34%、c 全負，2021 最差。
- 跨 campaign 影響（L-OP07）：`tw_xsec.common.locked_at_1300` 亦跨軌，2019 誤標 8.2%；列 open thread，本輪不重跑已結案 campaign。

## 8. 重跑：gap 前視修正 v3（HH-1213，2026-10-18 凍結；本節先於任何 v3 讀數 commit）

> 依 GateFail 硬規則的「可證明的儀器 bug」重跑：**§3–§5 判準、成本、池、切法一字不改，只換 gap 定義**。出處 HH-1201／HH-1186／使用者裁決 2026-10-18。

### 8.1 bug（儀器層，可證明）
- 日線還原軌由 `back_adjust_ohlcv`（10.5% 啟發式）產生：`|close[t]/close[t−1] − 1| > 10.5%` 時，t 之前的價格乘上 `close[t]/close[t−1]`。
- 於是事件日 t 的 `adj_close(t−1) = raw_close(t)·fac(t)`，§3.1 的 v1 訊號 `adj_open(t)/adj_close(t−1) − 1` 退化成 **`raw_open(t)/raw_close(t) − 1`**——09:00 決策時 `close[t]` 不存在，且它與空方腿的出場 `vwpc(t)` 高度相關（訊號混入本筆交易的結果）。

### 8.2 v3 定義（凍結）
- `gap_v3 = raw_open(t)/raw_close(t−1) − 1`，兩者皆原始價。快取 `Panels` 無 `raw_open` 欄；因啟發式同日對 O/H/L/C 乘同一因子，取 `raw_open = adj_open × raw_close / adj_close`（同日、同因子，精確還原，無跨日資訊）。
- **開盤偵測不交易**：`|gap_v3| > 10.5%` 的 (sym, t) 先剔除、再取 top-k。只用 09:00 前已知的資料。
- 平常日（無事件）`gap_v3 ≡ gap_v1`（同軌、因子相消）；差異只在事件日。
- 對照 v1 照舊可切換（`--gap v1|v3`）；另報 `v3_noexcl`（原始 gap、不剔除）作拆解，**不參與判讀**。

### 8.3 輸入與判準（不改）
- 輸入：`Datas/tw_strong_move_intraday.pkl`（sha256 `8b8693776295410705556e00006467ba584bf38a09f014d953c72e04a1be914f`，與 4a803e1 凍結讀數同一份；v1 須逐位重現 `reports/short_census_pool_census.tsv` 的 gap 列，容差 0.01 bps，否則停）。
- 池：census `am_pool`（主）＋ §3.1 雙邊池；DEV 可評分日、四折、PURGE 41、fold-median 會計同 `short_census.py`。
- 成本：43.5（census kill line）／58.5（路線 B）；零滑價與帶滑價（0.5·rs30 + 0.5·rspc）兩線。
- 判讀：E6＝路線 B gap k=10。**gate = 58.5 零滑價四折中位 > 0**（census kill line 的空方等價式；同 L-OP03 的「零滑價為正」）；帶滑價 ≤ 0 → 照舊「不可宣稱、只准前向量測」。43.5 線同列。路線 A（P-OP-01 鎖死尾部）已於 §7.1 KILL（c −67.0），本次不重跑 `short_exec.py`，只報 ΔG 對 c 的算術上限。

### 8.4 凍結預測（跑之前寫下）
1. v1 逐位重現凍結 TSV（58.5 零滑價 census 池 +27.914、雙邊池 +27.691）。
2. v3 的 58.5 零滑價 gap k=10 **低於** v1（前視讓讀數偏高），降幅落在 **1–15 bps/場**。
3. v3 的 58.5 零滑價 gap k=10 **仍 > 0**（gate 仍過）；最差折可能翻負。
4. 帶滑價四條（43.5／58.5 × 兩池）在 v3 仍全 ≤ 0。
5. v1 top-10 中落在事件日的持倉，空方毛利均值 **高於** 同期非事件持倉（偏向大贏家），且其 |gap_v3| 多數 > 10.5%（會被開盤偵測剔除）。
6. k=50 的 58.5 零滑價在 v3 ≤ 0（v1 已只有 +0.5）。

### 8.5 執行後補記（不得改 §8.1–8.4；2026-10-18，HH-1217）
- 讀數、預測對照、卡片 7–9 見 `reports/short_exec_measurement.md` §10 與 `reports/gap_v3/T1.md`。
- 儀器修正一處：c0d5685 未 pin 舊池（HH-947 起 `am_pool` 預設修正池），0c66dea 加上 `fixes=LEGACY_POOL` 後，v1 逐位重現閘通過。判準、成本、池、折都沒改。
- 一句話：v3 58.5 零滑價 census k=10 **+27.54**（v1 +27.91），gate 仍過；帶滑價仍 ≤ 0；預測 1／3／4 命中，2／6 未命中，5 半中。
- **第 2 輪補記（2026-10-18，HH-1219，回應 HH-1218 finding 1／3）**：
  - 第 1 輪的 v3 沒有照 §8.2 的「兩者皆原始價」：`raw_close` 取自 `tw_daily` Close，那是 yfinance 式 auto-adjust，不是原始價（§9、repo `CLAUDE.md`）。這是儀器沒照凍結定義實作，不是判準變更。該讀數改名 **`v3_daily`**，只作拆解、不參與判讀。
  - 改用 1min 原始軌：`raw_open(t)` = `tw_min.klines` 當日第一根 bar（09:01–09:30 之內）的 open（`tools/raw_open.py`），`raw_close(t−1)` = `px_last(t−1)`（`same_track_prev_close`，`Datas/tw_min_close_panel.pkl` 凍結 sha `a0f70b2e…`）。開盤偵測、池、折、成本、判讀一字不改。
  - 為什麼不是「只取 09:01 那根」：跳空大的名字常被證交所延後撮合，第一筆成交落在 09:02–09:15（98.9% 在 09:05 前）。只取 09:01 會把 top-10 的 1331／14330 筆持倉（正好是大跳空尾部）丟掉，讀數掉到 +14.27。這只是儀器選錯，沒有拿來判讀（32ce1f5 改正）。改正後 v3 top-10 有 1271 筆是延後開盤；它們的開盤價 09:01 之後才看得到，落在 09:01–09:30 買窗之內。v1 用的 `tw_daily` Open（當日第一筆成交）也是同一個資訊時點，所以這不是新增的前視；但前向的 E6 如果要在 09:00 整點下單，就要另外處理，列為 open thread。
  - `LEGACY_POOL`（finding 3）：凍結的舊池有兩個同日項，價格下限讀 `raw_close(t)`、流動性中位數含 `turnover(t)`，`am_pool` docstring 的「早盤可決定」對舊池並不完全成立。這是凍結池本來的性質，本次為了重現凍結讀數照用。審查端把兩項都改成 t−1 後重算，v3_daily 中位 +27.76（舊池 +27.54），影響可以忽略。
  - 一句話：v3（原始軌）58.5 零滑價 census k=10 **+27.84**（v1 +27.91、v3_daily +27.54），gate 仍過；帶滑價仍 ≤ 0；預測 2／5／6 以新讀數重新對照，結果與第 1 輪相同（2、6 未命中，5 半中）。
