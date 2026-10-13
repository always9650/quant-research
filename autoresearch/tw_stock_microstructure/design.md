# tw_stock_microstructure — design（台股微結構：成本牆的替代載體、制度性自然實驗、Layer 1 特徵地圖、監督式上界；2026-09-17 立案）

> 分支 `worktree/tw-futures-w1`（base = `tw-daily`）。全離線、無 RL、無 GPU。
> 繼承 [tw_stock_tristate](../tw_stock_tristate/closure.md)（L-TRI01~09）、[tw_stock_daytrading_operator](../tw_stock_daytrading_operator/closure.md)（L-OP01~07）、[tw_stock_strong_move](../tw_stock_strong_move/closure.md)（L-TSM01~16）、[tw_stock_board_pool](../tw_stock_board_pool/closure.md)（L-BP01~06）、[tw_stock_xsec_daily](../tw_stock_xsec_daily/closure.md)（L-TWX01~09）的儀器、快取與 Lesson。
> **§3–§5 逐項寫完即凍結**（W1 = §3；W3 = §4；W2 / W4 = §5）；跑出數字後不得改動定義與 kill criterion，只可補記 §9。

## 0. 定位與紀律

| 項 | 約束 | 來源 |
|---|---|---|
| 定位 | 四個彼此獨立的**量測 / 設計**項目 W1–W4，**不重開** tristate 的任何臂（A1–A4、日層擇日、gainer-1300 跨軌重讀、F001 前向）。每項一個 report、research_tree 一列、TSV 一列 | 使用者本輪範圍 |
| 測試面 | DEV 2019-01-29..2024-12-31 與 2025-01-02..2026-08-06 **皆已花** → 所有讀數只能寫「exploratory / 值得前向量測」；2026-08-06 之後不觸碰；不事後加臂、不事後改判準、不在 test 面選點；探索性變體一律標「非預註冊」 | L-TWX09、L-FT01、tristate §0 |
| 帶著走的結論（不重算，直接引用） | (1) 日內／隔夜鏡像：衛生池日內腿 −30.6 bps/日、隔夜腿 +38.0、24h +7.8；名字層 ρ(日內, 隔夜) = −0.73；0050 日內 +1.97 / 隔夜 +5.47。(2) 負漂移是整體位移不是尾部：均值 −27.5、中位 −28.8、勝率 41.7%、打平需 50.4%。(3) 名字排序可預測但不夠：split-half Spearman +0.57，最佳十分位樣本外仍 −6.8；驅動 = dt_share(t−1) ρ −0.59、實現振幅 ρ −0.65。(4) **成本牆**：隔日沖 58.5（稅 30 + 手續費 14.25×2）、當沖 43.5（稅 15 + 14.25×2）、隔夜多＋日內空雙邊 ≈ 102 bps/日；隔夜腿毛利 34.1 中證交稅 30 佔 88%；零成本時日內多方腿仍 −27.5。(5) 反向操作全死：只做隔夜多 −24.4（58.5）/ −3.9（38.0）；全池日內空 ≈ −20.8；雙邊 ≈ −45；鏡像最極端十分位 split-half 後 ≈ −13 且 p_lock 31.9%。 | tristate M000 / T001–T004、operator |
| 方法紅線 | L-TRI04（null 必須配對曝險、design 要指定「置換什麼」）、L-TRI06（日層 null = 同棄權天數、隨機日）、L-TRI08（日層旗標不能用分鐘級 null）、L-S3-01（突正讀數先過洩漏審計） | baseline §C |
| 價軌 | 前收與漲跌停一律 `Datas/tw_min_close_panel.pkl`（L-OP07）；同軌相除（L-TSM12）；1 分 K `ts::time` 過濾、禁 bar 序號、禁時區轉換；分鐘級規則只在 volume>0 bar 上定義；期貨價為期交所報價（未還原）→ 只與 1min 軌成交價相除 | tristate §0 |
| 法規數字 | kill criterion 只引用交易所／主管機關資料；影片或非官方來源的費率與規章數字標 `needs_regulatory_check`，不得進 kill | operator §0 |
| 工具 | `tools/tw_futures/`（W1）、`tools/feature_diagnostics/tw_*`（W2）、`tools/tw_microstructure/`（W4）；`tools/` gitignored → `git add -f`；報告表格用 `tools.tw_tristate.common.md`，不裝 tabulate | 硬性紀律 |
| 文件治理 | 四層分離（[microstructure_results.tsv](microstructure_results.tsv) / [research_tree.md](research_tree.md) / reports / closure）；`decision` ∈ {Keep, Noise, GateFail} | `_common.md` §0 |

### 0.1 使用者裁決表

| # | 日期 | 裁決 |
|---|---|---|
| 1 | 2026-09-17 | 本輪四項 W1 → W3 → W2 → W4 順序執行；每項完成 STOP 回報並問是否合併 |
| 2 | 2026-09-17 | W1 若判定個股期路徑關閉，W2 / W3 / W4 照跑 |
| 3 | 2026-09-17 | 暫停：gainer-1300 跨軌重讀、F001 前向與前置爬蟲（TWTBAU1 / BFIF8U）、A1–A4、日層擇日軸；未明講不動 |
| 4 | 2026-09-17 | W1 只產出覆蓋率與流動性事實，**不得產生任何報酬宣稱**；期貨價差未實測前不得宣稱成本優勢 |

## 1. 這是哪四個新格子

| 項 | 攻擊的隱藏假設 | 既有結論 | 本輪的差異 |
|---|---|---|---|
| **W1 個股期可行性清點** | 「載體 = 現股」→ 成本牆 102 bps 是現股的稅與手續費，個股期貨的期交稅為十萬分之二／邊（`needs_regulatory_check`，見 §3.5）且無證交稅 | tristate design 裁決 6 明確排除股期（D5 不實施）、從未量過覆蓋率 | 只做資料工作：契約存在性 × 流動性 × 高漂移名字交集；價差代理；契約事實整理 |
| **W3 制度性自然實驗** | 「負漂移是無結構的市場常數」→ 制度變更（集合競價、漲跌幅、當沖稅、零股、處置分盤、結算日…）是外生衝擊，可做 diff-in-diff 型量測 | 各 campaign 只在固定池固定窗量均值 | 只寫設計與事件表（§4），不跑 |
| **W2 Layer 1 特徵地圖** | 「特徵只在 RL 內被評價」→ 先做 (特徵 × horizon × regime) 的 IC / IR / MI 地圖 | BTC 線有 `tools/feature_diagnostics/`；TW 線只有 tw_1min_featfilter 等局部 | 移植到 30 分檢查點 + 分鐘網格 + 四組資料層 + 美股前夜；四條 horizon；決策時點標記 |
| **W4 監督式上界** | 「零參數規則 = 上界」→ 用 LightGBM 尾部分類器 + junk 臂 + 經濟上界一次回答「有沒有可學的東西」 | strong_move G2（H=20 動能尾部）ML 輸零參數；tw_supervised_* 針對 1min | 兩條腿（日內 / 隔夜）各自對應成本檔；特徵集 = W2 strong_test 清單 |

## 2. 資料

### 2.1 既有（主 repo `Datas/`，皆 1min 軌或標明軌別）

| 快取 | 內容 | 用於 |
|---|---|---|
| `tw_tristate_exec.pkl` / `tw_tristate_panels.pkl` | 每檔每日 10 個 30 分檢查點 c01..c10（vwap/v/amt/n/hi/lo/rs/px/cumv/cumamt）+ svwap1300 / p1300 / hi1300 / lo1300 / hi1130 / lo1130 / v5_0930 / v5_1300 / lo_1245 / hi_1245 + hi / lo / px_first / px_last / v_day / amt_day / fac；2,154,135 列、pivot 至 2026-09-15 | W1 (b)(c)、W2、W4 |
| `tw_tristate_pools.pkl` | hygiene / hygiene_ex_att / amp / hsA / hsB / new_face / group_rally / daytrade / overnight / S / locked_* / LU / LD / prev / gain0930 / gain1300 / dt_share_t1 / attention13_t1（idx 2019-01-02..2026-09-03 × 1,189 檔） | W1 (b)、W2、W4 |
| `tw_tristate_intraday_{dev,spent2025}.pkl` | cell × 265 分鐘網格（09:01–13:25 close/high/low/volume；無 open） | W2 分鐘 horizon、W4（如需） |
| `tw_operator_short_exec_{dev,spent2025}.pkl` | 09:31–12:30 收盤路徑 + 日層 lock（含 open） | W2 鎖死旗標 |
| `tw_min_close_panel.pkl` | 1min 軌前收（`last` / `first`），**唯一合法前收來源** | 全部 |
| `tw_industry.pkl`、`tw_us_prevnight.pkl` | 產業別、美股前夜族群報酬 | W2 |
| `tw_tristate_leader.pkl`、`tw_tristate_t001_masks.pkl` | 領頭羊、T001 十條選擇 mask | W2（池條件特徵） |
| NetGetStocks `flags.*` / `daytrade.*` / `margin.*` / `theme.*` | Phase 0 四組資料層（2018-11 起、cron 22:40–23:10） | W2（一律 t−1） |

exec cache 止於 2026-09-04（panels 至 09-15 但池 idx 止於 09-03）、strong_move panels 止於 2026-09-03；本輪讀數一律截到 **2026-08-06**。

### 2.2 W1 新資料層（NetGetStocks 端，分支 `worktree/tw-futures`）

| 表 | 來源（2026-09-17 實測 **verified**） | 內容 | 時序 |
|---|---|---|---|
| `futures.daily` | TAIFEX `POST /cht/3/futDataDown`（down_type=1、commodity_id=all、區間 ≤ 1 個月；2018-11-01 可回） | **所有期貨商品**逐契約逐日：open/high/low/close/chg/chg_pct/volume/settle/oi/best_bid/best_ask/hist_high/hist_low/halted/spread_volume；session ∈ {regular, after_hours}；到期月份含價差列 `'202401/202402'` | 盤後（約 15:00 後）→ 只能進次日決策 |
| `futures.stock_contracts` | TAIFEX `GET /cht/2/stockLists` | 兩碼商品代碼 + 'F' = 期貨代碼；標的代號、標準型股數（2,000 / 100 / 10,000 / 1,000）、上市/上櫃/ETF、交易時段；`first_seen` / `last_seen` 由 `futures.daily` 回填 | 現況快照（存續期以 daily 首末出現日補） |
| `futures.margin_snapshot` | TAIFEX `GET /cht/5/stockMargining` | 個股期貨級距 × 結算／維持／原始保證金比例；ETF 期貨固定金額 | 現況快照（無歷史） |

回補：`backfill_futures.py`（2018-11-01 起逐月）；cron 每日 23:20 台北（`--recent-days 10`，接在 `backfill_theme` 23:10 之後）。

### 2.3 不使用 / 不存在

- 期貨分 K 與委託簿（券商 API 期貨 kbars 未驗）：本輪不拉；價差只能用「最後最佳買賣價」與「(high−low)/settle」當代理，**不是實測價差**。
- 歷史保證金級距、歷史部位限制：期交所只公布現況 → 報告只列現況並標 `snapshot`。
- 契約調整（除權／增資）歷史表：本輪不拉；基差分佈中的除息季節性只描述、不校正。

## 3. W1 — 個股期可行性清點（凍結 2026-09-17；純資料工作，無回測、無報酬宣稱）

### 3.1 問題

本研究量到的高漂移名字（多方日內腿最負的名字），有沒有個股期貨合約、合約有沒有足夠流動性？這是唯一能把 102 bps/日 的雙邊成本牆換成個位數 bps 的路徑（現股證交稅 30 bps／隔日沖、15 bps／當沖 vs 股期期交稅 0.2 bps／邊，`needs_regulatory_check`）。

### 3.2 定義（全部凍結）

| 名詞 | 定義 |
|---|---|
| 年 y | 日曆年 2019..2026；2026 截到 2026-08-06 |
| 日內腿 | `L(t, s) = vwap_c10(t, s) / vwap_c01(t, s) − 1`（09:01–09:15 VWAP → 13:00–13:25 VWAP，`tw_tristate_panels.pkl`，同日同軌免 fac） |
| 池 | `hygiene(t, s)`（`tw_tristate_pools.pkl`，§3.1 衛生池含 D1 三條件） |
| 名字層年均漂移 | `D_y(s) = mean_t{ L(t,s) : t ∈ y, hygiene(t,s) }`，只算該年入池日 ≥ 60 的名字 |
| **高漂移名字（主定義，in-sample）** | 年 y 內以 `D_y(s)` 橫斷面十分位（`qcut` 10 等分，最負 = D1），`W3_y = {s : decile ∈ {D1, D2, D3}}` |
| 高漂移名字（決策可知版，副定義） | `W3_y^{lag} = W3_{y−1}`（用前一年的十分位；2019 無） |
| 有合約 | `has_contract(t, u)`：`futures.daily` 於日 t、session = regular、`contract_month` 不含 `'/'`、任一契約 code 對回標的 u（`stock_contracts.underlying`；標準型與小型**合併**為同一標的） |
| 契約日成交 | `fv(t, u) = Σ_{code→u, 單月契約, regular} volume(t, code, month)`（口） |
| 日均成交 ≥ 100 口（年層） | `liq_y(u) = mean_{t∈y, has_contract} fv(t,u) ≥ 100` |
| 日層流動 | `liq(t, u) = fv(t, u) ≥ 100` |
| 近月契約 | 該日該 code 中 `contract_month` 最小且 volume > 0 的單月契約；若近月當日無成交則取次月 |
| 價差代理 1 | `quoted(t,u) = (best_ask − best_bid) / settle`，近月契約、best_bid/best_ask 皆非 NaN 且 ask ≥ bid（**收盤最後一筆最佳買賣價，不是日內平均價差**） |
| 價差代理 2 | `range(t,u) = (high − low) / settle`，近月契約、volume > 0 |
| 基差 | `basis(t,u) = settle_near(t,u) / px_last(t,u) − 1`（期貨結算價 ÷ 1min 軌當日最後成交價；兩者皆未還原、同軌）；另報到期日 DTE 分箱 |

### 3.3 必報表（reports/w001_futures_census.md）

- (a) 逐年：有合約的標的數（該年 ≥ 1 日 has_contract）、`liq_y ≥ 100` 的標的數；附 ≥ 500 / ≥ 1,000 口兩檔；分 上市普通股 / 上櫃普通股 / ETF。
- (b) 逐年：`|W3_y|`、`|W3_y ∩ has_contract_y|`、`|W3_y ∩ liq_y|`（名字數）；**逐日** `N(t) = |{s ∈ hygiene(t) ∩ W3_y ∩ has_contract(t) ∩ liq(t)}|` 的年均值 / p10 / p50；同表再報 `W3_y^{lag}` 版。同時報 D1–D10 每個十分位的覆蓋率（有合約 % / 有量 %），看流動性是否本身就跟漂移十分位相關。
- (c) 逐年：`quoted`、`range` 的 p25 / p50 / p75（全體有合約標的 vs `W3_y ∩ liq_y` 子集）；`basis` 逐年 p10 / p50 / p90 與 DTE 分箱（≤ 5 / 6–15 / > 15 交易日）；期貨 volume 與現貨 v_day 的比值（口 × unit ÷ 股）。
- (d) 契約事實：契約單位、到期／最後結算價規則、每日結算價、漲跌幅、最小升降單位、部位限制、保證金級距（snapshot）、期交稅（`needs_regulatory_check`）、轉倉（連續兩個月 + 三個季月；新月份於最後交易日次一營業日開始交易）。

### 3.4 凍結判準（kill）

**若任一年 y ∈ {2019..2026} 的 `mean_t N(t)`（主定義 `W3_y`，逐日交集）< 20 檔/日 → 個股期路徑關閉、記 Lesson、不做任何回測。**
副定義 `W3_y^{lag}` 只作補充，不進 kill。2026 年以 2026-01-02..2026-08-06 計。
判準通過（每年 ≥ 20）**不代表**路徑可用，只代表「可以進入下一步實測價差」；本項不得寫任何報酬數字。

### 3.5 紅線

1. 本項不得產生任何報酬宣稱、不得把「成本較低」寫成結論（價差未實測）。
2. 期貨價只與 1min 軌成交價相除（同軌）；不得用 `tw_daily.bars`。
3. 期交稅率、保證金成數、部位限制等法規數字：期交所官方頁面（`/cht/2/sTF`、`/cht/5/stockMargining`）可引用；其他一律 `needs_regulatory_check`。
4. `W3_y` 是 in-sample 排序（year y 的資料排 year y 的名字）：只用於覆蓋率清點，**不得**當成可交易名單。

### 3.6 預註冊預測（執行前寫）

- P-W1-01：有合約標的數逐年 200–330 檔；`liq_y ≥ 100` 的標的數逐年 40–120 檔（多數股期成交量集中在前 30 檔）。
- P-W1-02：`W3_y ∩ liq_y` 逐年 10–40 檔；逐日 `mean N(t)` 在 2019–2021 < 20，2024–2026 可能 ≥ 20（股期成交量隨當沖熱度上升）→ **預期 kill 觸發**（至少一年 < 20）。
- P-W1-03：高漂移十分位（D1–D3）的「有合約 %」**高於** D8–D10（高振幅名字更常被掛牌），但「有量 %」相近或更低。
- P-W1-04：`quoted` p50 在 2–6 tick、換算 10–40 bps；`range` p50 2–4%；`basis` p50 −10 ~ +10 bps、Q2–Q3 除息季偏負。

## 4. W3 — 制度性自然實驗事件表（凍結 2026-09-17；**只設計、不跑**；全文見 [reports/w003_event_table.md](reports/w003_event_table.md)）

### 4.1 准入規則

一條事件只有在四項齊備時才登記：(a) 制度內容與官方生效日（附來源；非官方來源標 `needs_verification`，法規數字標 `needs_regulatory_check`）；(b) 可算的量測腿（哪個 cache、哪兩個時點、哪個池）；(c) 機制假說（誰在對面、為什麼沒被套利掉）；(d) null 設計（**指定置換什麼**：日期／規則存在／標籤／名字；日層 null = 同數量隨機日；日層旗標不得用分鐘級 null）。

### 4.2 事件登記表（凍結；先驗區間為預註冊）

| ID | 事件 | 生效日 | 樣本型態 | 主腿 | 先驗（區間） | 優先 |
|---|---|---|---|---|---|---|
| E01 | 盤中逐筆交易上線 | 2020-03-23（官方） | 市場級斷點 | `L_intra` / `L_close` / `L_over` ±60 日 | Δ`L_intra` ∈ [−10, +10]；**與 E11a、COVID 底部混淆** | 低 |
| E02 | 漲跌幅 7% → 10% | 2015-06-01（官方） | 市場級斷點（日線軌） | \|日報酬\| ≥ 6.9% 頻率 | 鎖停頻率 −30% 以上；無日內腿 | 低 |
| E03 | 當沖稅減半起訖與三次展延 | 2017-04-28；展延三讀日 `needs_verification` | 展延斷點（負對照） | 市場 `dt_share`、`L_intra` ±40 日 | Δ ≈ 0 | 低 |
| E04 | 盤中零股上線／1 分撮合／5 秒揭示 | 2020-10-26 / 2022-12-19 / 2023-11-27（官方） | 斷點 × 價位分箱 DiD | `L_intra` / `L_over` 高價 vs 低價箱 | 高價箱改善 ∈ [0, +8] | 中 |
| E05 | 處置股分盤撮合（5 / 20 分） | 逐檔逐段（`flags.disposal` 3,700+） | 面板事件 | 段內 vs 段前後 ±10 日 `L_intra` / `L_over` / `L_close` | 段內 `L_intra` Δ ∈ [+10, +40]（L-TRI01 機制檢定） | **最高** |
| E06 | 期貨結算日（第三個週三；TX 最後結算價 = 收盤前 30 分鐘均價） | 規則日（官方） | 週期性日層 | `L_close` / `V_1330` / `L_over` vs 其他週三 | \|Δ`L_close`\| 上升、`V_1330` +20%；方向不預註冊 | 中 |
| E07 | MSCI / FTSE 台灣 50 調整生效日 | 規則日（`needs_verification`）；名單 `needs_data` | 日層 + 名字層 | 生效日 `L_close` / `V_1330`；t+1 反轉 | `V_1330` ≥ 3×；t+1 ∈ [−30, 0] | 中 |
| E08 | 除權息日 | `fac` 跳變日（同軌） | 面板事件 | t−5..t+5 `L_over`（fac 後）/ `L_intra` | t 日 `L_intra` ∈ [−10, +20]；t−1 `L_over` ∈ [−20, 0] | 高 |
| E09 | 月營收公告 | 逐檔逐月（MOPS，已入庫） | 面板 × 驚喜分位 | `L_over(t)` 跳空、t+1 `L_intra` | 跳空 \|Δ\| ∈ [20, 80] 單調；正驚喜組 t+1 `L_intra` ∈ [−60, −20] | 高 |
| E10 | 融資追繳／斷頭 | 0050 日報酬 ≤ −3% 的日（規則：130% / 2 日 / 次日處分） | 日層 × fin_util 三分位 | t+2 / t+3 早盤腿 `vw15→c03` | 高 − 低 fin_util Δ ∈ [−40, −10]；當日反彈 [0, +30] | 中 |
| E11 | 限空令三段 + 3.5% 門檻 RD | 2020-03-19..06-19；2022-10-21..（`needs_verification`）；2025-04-07..（`needs_verification`） | 政策期 × RD | 跌幅 [−5, −3.5] vs [−3.5, −2) 的 t+1 `L_intra` / `L_over` | 規則期 Δ ∈ [0, +15]；無規則期 Δ ≈ 0 | 高 |

符號：`L_intra = vwap_c10/vwap_c01 − 1`、`L_over = vw15(t+1)/vwpc(t) − 1`（fac 同軌）、`L_close = vwap_c10/vwap_c09 − 1`、`V_1330` = 13:30 bar 量占比（需新 cache）。

### 4.3 判準與紅線

1. 本項不產生任何讀數；執行要另立 trial（每事件一列 TSV、一份 report），執行前把 §4.2 與 reports 對應條目原樣抄進該 trial 的凍結段，不得改動腿與 null。
2. 「機制成立」的最低門檻（以 E05 為例）：段內腿對「同名同長度假段」null p95 為正、對「同日注意未處置」對照為正、四折 Q1 > 0；仍為 exploratory。
3. 混淆事件（E01 ↔ E11a ↔ COVID）不得單獨宣稱。
4. 0050 同腿並列；1min 軌前收；同軌 fac；`ts::time`；盤後公布資料 t−1。

## 5. W2 / W4 判準

### 5.1 W2 — 台股 Layer 1 特徵地圖（凍結 2026-09-17；輸出候選清單，不做報酬宣稱）

| 項 | 定義（凍結） |
|---|---|
| 母體 / 池 | `tw_tristate_pools.pkl` 的 idx × cols（1,189 檔），IC 只在 `hygiene(t,s)` 格子上算；讀數截 2026-08-06 |
| IC | **逐日橫斷面 Spearman**：`IC_t = ρ_s(feature(t,·), target(t,·))` over hygiene 名字（≥ 30 檔才算）；`IC = mean_t IC_t`、`IR = IC / std_t(IC_t)`、`t = IR·√N_days`；p 值由 t 統計量、BH-FDR 跨全部 (feature × target × 面) 格子 |
| MI | 池化 (t,s) 格子上，feature 與 target 各自**日內 rank-pct** 後的直方圖 MI（20 bins；`_lib.mutual_information`） |
| 四折 | DEV 2019-01-29..2024-12-31 切成 4 個**連續等長區塊**（不是 tw_xsec 的 rolling fold；此處只問符號穩定）；已花面 2025-01-02..2026-08-06 另列一欄，**不進判準** |
| regime | 市場層：0050（1min 軌 px_last / hi / lo）套 `compute_regime_metadata`，window ∈ {20, 60} 日、ATR 百分位視窗 250 日、高波動門檻 0.66 → 每日一個象限（BullHigh / BullLow / BearHigh / BearLow）；象限 IC = 該象限日子的 IC_t 均值（≥ 60 日才報）；`regime_unstable` = 任一 window 下象限 IC 有 > +0.005 與 < −0.005 並存 |
| horizon（target） | `intra_0915` = vwap_c10/vwap_c01 − 1（τ 09:15）；`intra_1000` = vwap_c10/vwap_c03 − 1（τ 10:00）；`over` = vwap_c01(t+1)/vwap_c10(t) − 1（τ 13:00）；`h24` = vwap_c01(t+1)/vwap_c01(t) − 1（τ 09:15）；`h5` / `h20` = adj_close(t+H)/adj_close(t) − 1（`tw_strong_move_panels` 日線還原軌、同軌比值；τ 13:30） |
| 決策時點 | 每個特徵標 τ ∈ {t−1, 09:15, 09:30, 10:00, 13:00, 13:30}；盤後公布資料（注意、當沖比重、融資券、借券、月營收、期貨 OI）一律 t−1；cnyes 新聞截 09:00；美股前夜 = 開盤前已知。**只在 τ_feature ≤ τ_target 的格子計算**，其他格子不存在（不是 NaN，是不列） |
| 標記 | `no_power`：DEV \|IC\| < 0.005；`regime_flipped`：四折中出現符號相反且兩側 \|IC\| > 0.005；**`strong_test`：DEV \|IC\| ≥ 0.02 且四折同號且 q < 0.05**；另標 `regime_unstable`（象限） |
| 紅線 | 不讀已處理 cache（只讀 exec/pools/panels 原始面板與 DB 表，比照 `force_raw`）；同軌相除；跨日目標 `over` / `h24` 用 1min 軌（除權息日的機械跳空未剔除，report 標註）；不做任何報酬宣稱、不選 k、不算 net |
| 輸出 | `autoresearch/feature_diag/tw_stock/feature_diag_report.md` + `ic_map.tsv`（feature × target × 面 × 象限）+ `strong_test.tsv`（W4 輸入） |
| 預註冊 | P-W2-01：`dt_share_t1` 與 `amp30` 對 `intra_0915` 為 strong_test（負號；名字層 ρ −0.59 / −0.65 的逐日版預期 IC ∈ [−0.10, −0.03]）。P-W2-02：`over` 面 strong_test 數 ≥ `intra` 面（隔夜腿有訊號，L-TWX01）。P-W2-03：`h20` 面動能（ret20 / ret60）IC ∈ [+0.01, +0.04]、四折不全同號（regime 依賴，L-TSM）。P-W2-04：盤後公布資料在 `over` 面的 IC 大於在 `intra` 面（L-BP02：資訊在跳空）。P-W2-05：strong_test 總數 ≤ 15 個 (feature × target)。 |

### 5.2 W4 — 監督式上界 probe（凍結 2026-09-17；一次性回答「有沒有可學的東西」；全部 exploratory）

| 項 | 定義（凍結） |
|---|---|
| 作法 | 沿用 `tools/tw_strong_move/g2_tail_clf.py`：LightGBM 二元尾部分類器 + junk 臂 + 正對照 + label-shuffle + 隨機 k null + 循環滾動 null；**所有讀數在 inner-val**（`tools/tw_xsec/folds.py` 四折，purge = 41 = 幾何允許的最大值，DEV 自 2019-01-02 起 1,452 日；H = 1 的 label 只需 purge ≥ 2，特徵視窗重疊不是 label 洩漏），四個 DEV test 面與已花面不觸碰、不選模型、不選 k |
| 兩條腿 | **日內腿**：決策 10:00 前（τ ≤ 09:30 特徵），進 `vwap_c03`（09:30–10:00）、出 `vwap_c10`（13:00–13:25），成本 43.5（附 32.1 / 23.0）；池 = `hygiene ∧ ¬locked_am_up`。**隔夜腿**：決策 13:00（τ ≤ 13:00 特徵），進 `vwap_c10`（13:00–13:25）、出 `vwap_c01(t+1)`（09:01–09:15），成本 58.5 與 38.0 並列；池 = `hygiene ∧ ¬locked_1300_up`。皆為 1min 軌、同日或跨日同軌；滑價線 = 0.5·(rs_進場窗 + rs_出場窗) |
| 特徵集 | **直接用 W2 `strong_test.tsv`**：日內腿 = `intra_1000` 面的 strong_test（23 個；overlap 格已排除）；隔夜腿 = `over` 面的 strong_test 剔除 `locked_1300_up` / `locked_am_up`（不可成交）→ 28 個。所有特徵日內橫斷面 rank-pct（池內）；不加任何新特徵 |
| label | `y = 1` iff 該腿的池相對報酬（減當日池均值）≥ 當日池 98 百分位（q = 2%）；消融臂 q = 5% |
| k | **固定 k = 10**（主）；k ∈ {5, 20} 只作形狀（非預註冊、不進判準） |
| 對照臂 | junk（同維度均勻隨機特徵，20 draws → 逐折 p95 的 precision 與 net）；positive control（用兩個 X 欄合成的 label，管線 sanity）；label-shuffle（訓練日內置換 y，洩漏 tripwire）；隨機 k null（同池同日隨機 10 檔，200 draws → p50 / p95）；循環滾動 null（分數在 DEV 內滾動 20 個 offset，p95）；0050 同腿未遮罩 |
| 零參數規則（econ 的 bar） | 日內腿 = **隨機進場續抱**（同池隨機 10 檔在 c03 進、c10 出）= 隨機 k null 的 p50；隔夜腿 = **同池隨機 k** = 隨機 k null 的 p50 |
| 判準（凍結，先 precision 後 econ） | (1) **precision@10**（對 q = 2% 尾部）四折中位 > junk 臂 p95 四折中位，否則「無可學結構」、ML 軸關閉、記 Lesson，**不看 econ**。(2) 過 (1) 後：**econ 上界** = 主成本檔下四折 net 中位（bps/日）必須 > 同腿零參數規則（隨機 k p50 中位）**且** 四折 Q1 > 隨機 k p50 對應折；否則 ML 軸關閉、記 Lesson。(3) 過 (1)(2) 但 net 中位 ≤ 0 → 只能寫「可學但不可變現」，不得寫 edge。(4) 任一腿 precision 對 carrier 的 lift > +50% 或 label-shuffle 臂 precision 接近主臂 → 先過洩漏審計（L-S3-01）再寫 |
| 紅線 | 兩個歷史面已花 → 全部 exploratory；不得在 test 面選模型或選 k；特徵集只從 W2 清單來；隔夜腿 58.5 與 38.0 並列；0050 未遮罩 |
| 輸出 | `autoresearch/tw_stock_microstructure/reports/w004_supervised_bound.md` + `w004_supervised_bound.tsv` |
| 預註冊 | P-W4-01：兩條腿 precision@10 皆過 junk p95（W2 的鏡像家族 IC 0.11–0.15 足以讓分類器有 lift；預期 lift 1.5–3×）。P-W4-02：日內腿 econ 上界 net@43.5 ∈ [−60, −20] bps/日、> 隨機 k p50（≈ −64）但 < 0 → 「可學但不可變現」（負漂移是整體位移，最好的十分位樣本外仍 −6.8）。P-W4-03：隔夜腿 net@58.5 ∈ [−20, +10]、net@38.0 ∈ [0, +30]，> 隨機 k p50（≈ −24 / −4）；Q1 在 58.5 下 < 0。P-W4-04：label-shuffle precision ≈ base rate（0.02），positive control precision ≥ 0.3。P-W4-05：兩腿 feature gain 前三名皆落在鏡像家族（amp30 / dt_share / vol20 / fin_util / rs）。 |

## 6. 工具鏈

| 檔 | 用途 |
|---|---|
| NetGetStocks `stock_crawler/taifex_futures.py` + `backfill_futures.py` | §2.2 三端點、逐月回補、cron |
| `tools/tw_futures/census.py` | §3.3 (a)–(c) 全部表格 + TSV；(d) 由報告手寫引官方頁 |

## 7. 紅線（整 campaign；違反即報告作廢）

1. 不重開 A1–A4 / 日層擇日 / gainer-1300 跨軌重讀 / F001。
2. 全部讀數 exploratory；2026-08-06 之後不觸碰。
3. 價格分母一律 1min 軌；同軌相除；`ts::time`。
4. 盤後公布資料一律 t−1；每個特徵標決策時點。
5. kill 只引用交易所／主管機關資料。
6. 不事後加臂、不事後改判準；探索性變體標「非預註冊」。

## 8. 已知的誠實邊界

- 兩個歷史面皆已花；W1 的 `W3_y` 是 in-sample 排序。
- 價差代理是收盤最後最佳買賣價與日內 range，不是逐筆量測；期貨分 K 未拉。
- 保證金、部位限制只有現況快照。
- 倖存者偏誤同 tristate（約 7 檔下市、4 檔無 券商 API 合約）。

## 9. 執行後補記（不得改 §3–§5）

- **2026-09-17 W003 資料補記（不改 §4）**：W2 檢查 exec cache `fac` 後發現它幾乎恆為 1（只有 0.04% 的格子跳變、每名字每年 0.1 次，2330 2024-06-13 除息日無跳變）——它來自 `tw_daily.bars` adj/raw 比值，而 `tw_daily.bars` 本身已是還原價（L-OP07），所以 **§4.2 E08 以「`fac` 跳變日」辨識除權息日不可行**；執行 E08 前須改以證交所／櫃買除權息預告表或 `theme.material_news` 重建除權息日（`needs_data`），此為 (b) 資料來源補記，腿與 null 不變。
- **2026-09-17 W004（W4 監督式上界）**：`tools/tw_microstructure/w4_supervised_bound.py` 落地（§5.2 實作；purge 41 為幾何允許最大值、DEV 自 2019-01-02 起）；判準 (2) 的「四折 Q1 > 隨機 k p50 對應折」實作為 ≥ 3/4 折過。讀數（inner-val，exploratory）：**日內腿 GateFail**——precision 0.076 vs junk 0.029 過、但 net@43.5 中位 −91.5 vs 隨機 k p50 −59.8（4/4 折更差；gross 本身 −38 ~ −81 < 池 −20.7），分類器買最高波動名字，L-TSM02 於一日腿重現 → 日內腿 ML 軸關閉。**隔夜腿過門檻**——precision 0.093（4.2×）、gross +65.8 vs 池 +30.6、net@58.5 +31.3 / −14.8 / +3.3 / +9.4（中位 +6.3、Q1 +3.3）> 隨機 −28.6 且過滾動 p95（4/4）、net@38.0 中位 +26.9；但帶滑價 4/4 負（−35 ~ −71）、2022 / 2024 為負、對 0050 24h 2/4 → 與 L-TWX01 同格子、不開新臂、不寫 edge。P-W4-01 命中、02 未命中（更差而非介於）、03 部分（Q1 +3.3 > 0）、04 命中、05 部分。詳見 [reports/w004_supervised_bound.md](reports/w004_supervised_bound.md)。
- **2026-09-17 W002（W2 Layer 1 特徵地圖）**：`tools/feature_diagnostics/tw_layer1.py` 落地（§5.1 實作）；實作補記兩項：(i) 新增 `entry_overlap` 旗標——特徵算在 target 進場 VWAP 同一視窗者（`pos_c01` / `rs_c01` / `v_c01_ratio` / `gap_0915` 對 c01 進場、`ret_0915_1000` / `cumv_c03_ratio` 對 c03 進場）其 IC 含機械項，過門檻者改標 `strong_test_overlap`、不進 W4；(ii) 池條件特徵（attention / in_list / disposal）在衛生池內為常數、無 IC。讀數：267 格、strong_test 107（P-W2-05 未命中）；鏡像結構（同一 t−1 波動／散戶家族在 intra −0.11~−0.14、over +0.12~+0.15、四折四象限全同號、h24 ≈ −0.03）；`has_fut` 反面；衛生池 20/60 日動能對 h5/h20 弱反轉（P-W2-03 反向）；純資訊類盤後資料全 no_power。W4 特徵集 = strong_test − overlap − locked_*。詳見 [reports/w002_tw_layer1.md](reports/w002_tw_layer1.md)。
- **2026-09-17 W001（W1 個股期清點）**：NetGetStocks `futures.daily`（TAIFEX futDataDown、94 個月份 0 失敗、3,537,392 列）、`futures.stock_contracts`（stockLists 320 + `getFutcontract.do` 每月抽樣補 31 張已下市，**唯一能回歷史的契約清單**，unit 依名稱推得）、`futures.margin_snapshot` 落地，cron 23:20。§2.2 三端點 + getFutcontract 全部 `verified`。**凍結 kill 觸發**：`mean N(t)` 6.3 / 10.4 / 9.0 / 6.7 / 6.6 / 8.8 / 8.8 / 17.5（2019→2026），8/8 年 < 20 → 個股期路徑關閉、記 L-MIC01、不做任何回測。補記事實：漂移十分位與掛牌覆蓋率**單調反向**（D1 有合約 2.5–20%、D10 48–84%）、股期市場本身在長大（有合約 201→272、≥100 口 110→205、2024 起成交量放大）、收盤最後報價價差 p50 40–55 bps（13:45 最後報價、非日內實測）、基差 p50 0 ~ +32 bps 分佈寬（p10/p90 ±45–130）。P-W1-01/02 命中、03 反向、04 部分。詳見 [reports/w001_futures_census.md](reports/w001_futures_census.md)。

## 前向凍結裁決紀錄（HH-774，append-only）

> 只追加、不改寫。每筆寫明日期與 issue；本節 commit 早於第一筆重建／重訓讀數。

### F1 — E5a W004 隔夜腿（LightGBM，q=2% 尾部分類，k=10）凍結設定（2026-10-13，HH-785）

**研究讀數（對帳目標）**：`reports/w004_supervised_bound.tsv` 的 `over`／`main` 列（inner-val 四折，seed 0，early-stop 50，`n_jobs=-1`）：

| 量 | 折 1 / 2 / 3 / 4 | 中位 | Q1（`np.percentile(…, 25)`） |
|---|---|---:|---:|
| **net@38.0（判準）** | +51.82 / +5.68 / +23.83 / +29.86 | +26.85 | +19.29 |
| net@58.5（只列、不判） | +31.32 / −14.82 / +3.33 / +9.36 | +6.35 | −1.21 |
| best_iter | 119 / 77 / 62 / 63 | 70 | — |

以 net@38.0 為判準：母 issue 與草稿 §6′ 的前向條件就是「38.0 成本檔＋零滑價」（報告 §6）。

| 項 | 凍結值 | 理由 |
|---|---|---|
| 模型 | `LGBMClassifier(**LGB_PARAMS)`（`w4_supervised_bound.py` 逐字：binary、lr 0.05、num_leaves 31、max_depth 5、min_child_samples 200、subsample 0.8／freq 1、colsample 0.8、λ 1.0），`n_estimators = n_trees` | 研究配方 |
| 樹數 | **70**＝四折 best_iter 中位 70（.5 進位規則，同 E1／E3） | 前向沒有 inner-val 可停 |
| seed | 0 | 研究只跑 seed 0 |
| determinism | `deterministic=True`、`force_row_wise=True`、`n_jobs=4`，環境 `OMP_NUM_THREADS=4` | 研究 `n_jobs=-1`、執行機器未記錄 → 非決定性；凍結版要逐位元可重現（同 E3） |
| 函式庫 | lightgbm 4.7.0（W004 commit 895de4d 的 `uv.lock` 即此版） | S1 pin |
| label | 池相對報酬 ≥ 當日池 98 百分位（q=2%） | 研究主臂 |
| 特徵 | `strong_test.tsv` 中 target=`over`、flag=`strong_test` 的特徵，扣 `locked_1300_up`／`locked_am_up`（研究 28 欄）；池內逐日 rank-pct；列序＝`stack_all` 的 (date, sym) 排序，含 NaN 的列剔除 | 研究 `feature_lists()`＋`rank_in_pool`＋`stack_all` |
| 前向訓練窗 | DEV 最後 **495** 天（＝研究 inner-train 長度），**剔除 DEV 最後一天 2024-12-31**（label 用 t+1 的 vwap_c01）：`dev[-496:-1]` = **2022-12-12 → 2024-12-30** | 研究讀數的模型都在 495 天 inner-train 上擬合；不碰 DEV 之後的面（2025–26 已花） |
| 重訓頻率 | none（單次凍結；前向期間模型固定，重訓另開 issue） | 研究沒有重訓協定 |
| 特徵碼 pin | `code_hash` 涵蓋 `tw_layer1.py`、`w4_supervised_bound.py`、`tw_tristate/common.py`、`tw_tristate/handbook_pool.py`、`tw_strong_move/common.py`、`tw_xsec/{common,folds}.py`、`strong_test.tsv`、本段 entrypoint；895de4d 之後只有 `tw_xsec/common.py` 變過（`load_daily_panels` 的 price_basis 契約），W004 的 `adj` 走 `tw_strong_move_panels.pkl` 快取、不讀 `tw_daily` | 草稿 §4「特徵碼 pin 缺」 |

**近似重建（特徵沒有當年快取）**：`forward_freeze_e5a.py rebuild` 以研究碼現算，產物 `tw_e5a_over_stack.pkl`（DEV 列的 rank 特徵＋label，及 R／slip／ok 面板）記 sha 進快照。

- 快取輸入（草稿 §11.3 sha）：`tw_tristate_pools.pkl` `0a32d57b…`、`tw_tristate_panels.pkl` `fd2315a9…`、`tw_strong_move_panels.pkl` `47848904…`、`tw_us_prevnight.pkl` `ed5310f3…`、`tw_industry.pkl` `061e4550…`。
- DB 現況（重建當天）：`margin.daily`（fin_util／dfin5／short_ratio／sbl_ratio）、`flags.{disposal,attention,daytrade_list}`、`theme.monthly_revenue`（rev_yoy）、`futures.daily`＋`stock_contracts`（has_fut）、`theme.news`。這些表 09-17 之後若有回補，特徵就和當年不同——這是重建差距的唯一來源（快取輸入與碼都對得上）。

**儀器復現＝重建差距（先於凍結對帳，判準一併凍結）**：在重建產物上跑**當年配方逐字**（early-stop 50、seed 0、`n_jobs=-1`）→ 逐折 net@38 對研究讀數。
**重建容差**：逐折 |差| ≤ **15**、|中位差| ≤ **6**、|Q1 差| ≤ **6**；另列 best_iter 與 net@58.5（不判）。

**凍結對帳**：同 fold（inner-train 擬合 → inner-val 打分；inner-val 只留池 ≥ 30 檔的日子）、同成本檔（38.0，零滑價）、同 k=10，凍結配方（70 棵、deterministic、4 執行緒）。
前向模型的訓練窗涵蓋折 4 的 inner-val 之後，對四折都是不同窗，所以對帳驗**配方**；讀回的前向模型只驗 `current_iteration()` 與主要超參數（同 E1／E3）。
**對帳容差（net@38，bps／日）**：逐折 |差| ≤ **15**、|中位差| ≤ **6**、|Q1 差| ≤ **6**。依據：研究 fixed-tree 200 棵臂對 ES 的逐折差 −5.9 / +4.1 / +0.4 / +3.7（@58.5），樹數本身會移動 ~6 bps；與 E3 同值。

**判可用＝重建容差與對帳容差都過。** 任一不過＝不可用，如實記錄，不改容差、不調樹數。

**前向會計（研究沒寫死的參數，草稿 §4；只約束 ForwardLedger，不進對帳）**：

| 參數 | 凍結值 |
|---|---|
| 池 | `hygiene(t−1) ∧ ¬locked_1300_up(t)`，且 13:00 有成交；研究用當日全日量的 `hygiene(t)`（盤中不可知），前向改**前一日的 hygiene 成員資格**。對帳仍用研究的 `hygiene(t)`，`hygiene(t−1)` 的差另列一欄（不判） |
| 池內不足 | 池 < 30 檔 → 當日不交易（研究 inner-val 的 `ok.sum ≥ 30` 規則）；池 ≥ 30 一律取 top 10 |
| 可買性 | 只有研究的條件：13:00 未鎖漲停（`¬locked_1300_up`）。不加 E5b 的「漲幅 ≥ −7%」 |
| 13:00–13:25 鎖漲停買不到 | 選中名字在 13:00–13:25 窗內鎖漲停、vwap_c10 買單成交不到 → 記「未成交」：該格不計報酬、不計成本、不遞補第 11 名；當日均值只對成交格取，另記未成交率 |
| 1 張最低手續費 | 每檔 1 張。38.0 檔＝手續費 0.1425%×0.28（每邊 3.99 bps）×2＋證交稅 30 bps；前向每邊手續費＝`max(20 元, 0.0399% × 成交金額)`，兩欄並記：`net@38`（研究可比）與 `net@38_minfee`（實付） |
| 隨機 k 對照 | ForwardLedger 每日固定 seed 抽 200 組重算 p95（草稿 §11 1-d）；本段不補 |
| 即時資料 | 13:00 決策需要 13:00 前的 1 分 K（券商 API）；快取 22:10 後才更新，不能當前向輸入 |

### F2 — E5a 近似重建結果與重建差距（2026-10-13，HH-785；凍結重訓前）

`forward_freeze_e5a.py rebuild`（host-mac-a arm64；快取取本機鏡像，`sync_mirror --check --only` 五檔皆 0 missing／0 mismatch；DB 現況 2026-10-13）：

- 產物 `tw_e5a_over_stack.pkl` sha256 **`67d189130a8fba21b6cd9658e3f8702ed79ee706a0001c09518d67c6b1e55da7`**。
- 300,154 列、陽性率 0.0219、池毛利均值 +30.59 bps：三個數都與報告 §1 相同。
- 28 欄中 6 欄從 DB 現算：`fin_util_t1`、`dfin5_t1`、`short_ratio_t1`、`sbl_ratio_t1`（margin.daily）、`rev_yoy`（theme.monthly_revenue）、`has_fut`（futures）。
  其餘 22 欄來自分享快取。DB 各表在 `END=2026-08-06` 內都有資料到 08-06。

`forward_freeze_e5a.py reproduce`（當年配方逐字：early-stop 50、seed 0、`n_jobs=-1`）：

| 折 | 研究 net@38 | 重建後逐字重訓 | best_iter 研究／重訓 |
|---|---:|---:|---|
| 1 | +51.8172 | +51.8172 | 119／119 |
| 2 | +5.6751 | +5.6751 | 77／77 |
| 3 | +23.8293 | +23.8293 | 62／62 |
| 4 | +29.8618 | +29.8618 | 63／63 |

- **重建差距 PASS**：逐折最大 |差| 4.4e-5、中位差 1.4e-5、Q1 差 5.3e-6（容差 15／6／6）。net@58.5 四折也逐位相同。
  09-17 之後 DB 那 6 欄的來源表沒有改動 DEV 期間的值；`price_basis` 契約變更不影響本模型（`adj` 走快取、不讀 `tw_daily`）。
- 「只能近似重建」的實際落差在 DEV 面上是 0。前向期間的特徵仍然要每天從 DB 現算，所以 DB 回補照樣會進到前向讀數，這一點由 ForwardLedger 記錄。
- 代入值與 F1 一致，不改：`n_trees` 70、seed 0、前向訓練窗 `2022-12-12 → 2024-12-30`（495 天）。
