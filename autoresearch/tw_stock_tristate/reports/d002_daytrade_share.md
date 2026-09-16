# D002 — Phase 0 D2：當沖標的及成交量值 → 當沖比重（NetGetStocks `daytrade.market_daily` + `flags.daytrade_list` 量值欄，2026-09-16）

> 分支：NetGetStocks `worktree/tw-daytrade-crawler`（5341f3a，base `stock_us`）＋ RLHF_Quant `worktree/tw-tristate-phase0-d2`（`tools/tw_tristate/d002_daytrade_share.py`）。
> 定位：資料層驗證，不是實驗；**無任何歷史面讀數宣稱**。design §2.2 D2 = 當沖比重特徵（handbook 1.8 當沖量異常、3.3 隔日沖籌碼弱代理）。所有讀數皆為盤後公布 → 只能進次日決策（L-BP02）。

## 0. 結論（TL;DR）

| 項 | 結果 |
|---|---|
| 端點 | **TPEx 逐檔當沖量值端點找到了**：`www/zh-tw/intraday/stat?type=Daily&date=YYYY/MM/DD` 第二表，六欄（代號／名稱／暫停註記／成交股數／買進金額／賣出金額）**與 TWSE `TWTB4U` 第二表完全相同**；D1 用的 `intraday/list` 只是它的前三欄，成員集合亦相同（1,905 天回補零新增列）。第一表 = 上櫃市場合計（占比欄帶 `%`）。TWSE 市場合計 = `TWTB4U` 第一表（占比欄純數字）。兩市歷史深度實測 ≥ 2014-01（TPEx 2015 前為五欄、無註記欄，crawler 相容）。`type=Monthly` 一次回該月逐日市場合計 + 逐檔月加總（本輪不用） |
| 落地 | schema `daytrade.market_daily`（(date, market) 主鍵、股數／金額／占比 %）：2018-11-01..2026-09-14 兩市各 1,913 天；上櫃逐檔量值**補進 `flags.daytrade_list` 既有三個 NULL 欄**（不另開表，因端點形狀與上市完全相同）：TWO 填補率 99.87%、TW 99.94%。回補 1,905 天、休市 2、失敗 0、warning 0；每日免費對帳「逐檔股數加總 / 市場合計」1,905 天全部 = 1.000。crontab 每日 22:50 台北（`backfill_daytrade.py --recent-days 45`，在 backfill_flags 22:40 之後；**需 worktree 合併進 `stock_us` 才生效**，09-15 22:50 第一次已因檔案未合併而空跑） |
| 量綱 | `dt_shares` 單位 = 股；1min 軌 `v_day` 單位 = 張（2330 2026-09-03：12,551 張 vs `tw_daily.bars` 12,602,565 股）→ **dt_share = dt_shares / (v_day × 1000)**，同軌、交易所量當分母（L-BP04）。公布占比反推的市場總量 `dt_shares / pct` 與 TWSE 官方 `afterTrading/FMTQIK` 成交股數四個抽查日**皆一致到 4 位有效數字**（2019-01-04 4.645e9 vs 4,641,922,302；2021-06-25 1.0147e10 vs 10,145,572,704；2024-01-05 6.075e9 vs 6,072,525,649；2026-09-11 1.0115e10 vs 10,111,607,761）→ 公布占比的分母 = 全市場成交股數（含 ETF／權證），可當權威 null 參考 |
| 覆蓋 | 1min universe (t, sym) 格子帶量值：88.1%（2019）→ 93.9%（2025）；上市 90–95%、上櫃 82–92%（缺的是不在當沖清單的名字，D1 已知）；**aprime 池 93.9–97.4%**。逐檔加總 / 公布總量（分子覆蓋）0.81–0.95、清單名字 Σv / 市場總量（分母覆蓋）0.34–0.63，皆 < 1；清單名字量權重 dt_share（23–53%）與公布全市場占比（13–26%）日相關 0.60–0.94 |
| 分佈 | universe dt_share 中位 0.095（2019）→ 0.266（2026），p90 0.35 → 0.50；aprime 中位 0.18 → 0.32；≥ 0.6 的格子 1–4%（aprime 2022 6.8%）。dt_share > 1 只有 2 格（6016、3290 各 1）。隱含成交價 `dt_buy_amount / dt_shares` 對 1min 收盤 p50 差 0.4–0.8%、p99 3.4–5.1%（同一天的均價 vs 收盤，合理）。橫斷面 sd 0.14–0.17；**橫斷面 rank 自相關 lag1 0.72、lag5 0.64、lag20 0.57**——t−1 的值對 t 有資訊，符合「盤後公布 → 次日用」的用法 |
| 交叉檢查 | (a) 注意第 13 款（當日沖銷比率）5,108 列（2020 起才出現此款）：當日 dt_share 中位 **0.652、67.4% ≥ 0.6** vs universe 基準中位 0.194、2.8% ≥ 0.6；六日均值中位 0.622、64% ≥ 0.6——與交易所自己的判準同向，資料對位正確（60% 門檻為判讀、`needs_regulatory_check`）。(b) 券差借券費（BFIF8U／TPEx，L-OP06）42,779 (t, sym)：**99.99% 當日有當沖量值**、借券股數 / 當沖股數 p50 0.001、p90 0.022、> 1 者 0.38%（借券股數是當日當沖空單未能回補的子集，應 ≤ 1）；費率名字的 dt_share 中位 0.451、20.5% ≥ 0.6 vs 基準 0.194 / 2.8% |
| 異常 | universe 含**上市前興櫃期間的 1min bar，成交量以股計非張**（`v_day×1000 / bars.volume` ≈ 1000；2019 33 檔 → 2024 7 檔 → 2025 起 0；例 6770 力積電 2021、6550、6788）。它們不在任何當沖清單，**dt_share 不受影響**；但這些格子有 0.3–1.6%（2021 最高）落在 aprime 池（衛生池用日線成交額，沒擋到）→ 跨 campaign open thread（tw_xsec / strong_move / board_pool 共用池），本輪只註記 |
| 決策 | **Keep**：D2 落地。特徵候選（次日可用）：`dt_share(t−1)`、五日均值、橫斷面 rank；A1/A2 池臂可加 `attention.clauses ∋ 13` 或 `dt_share ≥ 0.6` 當「當沖過熱」旗標（handbook 1.8）。**不做任何報酬量測** |

## 1. 來源與 schema

| 表 | 來源 | 粒度 | 主鍵 | 重點欄 |
|---|---|---|---|---|
| `daytrade.market_daily` | TWSE `dayTrading/TWTB4U` 第一表 + TPEx `intraday/stat?type=Daily` 第一表（逐日） | 一列一 (交易日, 市場) | (date, market) | `dt_shares`（總成交股數，股）、`dt_shares_pct`（占市場總成交股數 %，存數值 20.5）、`dt_buy_amount / dt_buy_pct`、`dt_sell_amount / dt_sell_pct`（元 / %） |
| `flags.daytrade_list`（D1 既有） | TWSE `TWTB4U` 第二表（D1）+ **TPEx `intraday/stat` 第二表（D2 補）** | 一列一 (date, symbol) | (date, symbol) | `suspended`、`dt_shares`（股）、`dt_buy_amount`、`dt_sell_amount`（元）；D2 只 UPDATE 原為 NULL 的上櫃列，上市列不動 |

寫入路徑（`backfill_daytrade.py`）：市場合計 `insert_data`（COPY + ON CONFLICT DO NOTHING）；逐檔先 INSERT … DO NOTHING 補缺列（實際 0 列），再以 temp table UPDATE 三個量值欄且只填 NULL。續跑判準 = `market_daily` 兩市皆有的日期跳過。非交易日：TWSE `stat != OK` 或第一表空（颱風假 2026-07-10 只公布三欄標的表，量值兩市皆 NULL）；TPEx 兩表 data 空。已知 NULL：2026-07-10（兩市，颱風假）、2019-10-01 上櫃 4 列（清單有、stat 表無）。

## 2. 驗證方法

`tools/tw_tristate/d002_daytrade_share.py`：universe / aprime / exec cache 與 D1 相同（`load_panels` + `pool_mask(p, ex, "aprime")`，2019-01-02..2026-09-03）；`dt_share = dt_shares / (v_day × 1000)`；隱含價 = `dt_buy_amount / dt_shares` 對 `Datas/tw_min_close_panel.pkl["last"]`；市場對照以 `dt_shares / (pct / 100)` 反推交易所總量（本輪以 curl 對 FMTQIK 驗證四日）；交叉檢查用 `flags.attention.clauses` 與 `Datas/tw_daytrade_borrow_fee.pkl`。

## 3. 讀數

見附錄 §A1–A6（工具產生）。摘要在 §0。補充兩點：

- 公布的全市場當沖占比（股數）：2019 均值 13.1%（上市）/ 14.1%（上櫃）→ 2021 26.8% / 24.1% → 2026 24.5% / 22.2%；金額占比更高（2026 上市 37.9%、上櫃 43.1%）。2021 是當沖高峰年，與 D1 的處置密度、L-OP02 鎖死率年度分佈可對照。
- 上櫃逐檔 `vol_zero` 14.8%、上市 8.3%：在清單上但當日零當沖量的名字，dt_share = 0，是合法的「無人當沖」讀數，不是缺值。

## 4. 交叉檢查判讀

| # | 檢查 | 讀數 | 判讀 |
|---|---|---|---|
| (a) | 逐檔股數加總 vs 同頁市場合計 | 1,905 天全部 1.000 | 解析無漏列 |
| (b) | 反推市場總量 vs FMTQIK | 四日皆 4 位有效數字一致 | 公布占比分母 = 全市場成交股數 |
| (c) | 分子／分母覆蓋 | 0.81–0.95 / 0.34–0.63 | 皆 < 1；universe 只佔市場量三到六成（ETF／權證不在 universe） |
| (d) | 注意第 13 款 ↔ dt_share(t) | 中位 0.652、67% ≥ 0.6 vs 基準 2.8% | 同向、量級正確 |
| (e) | 借券費 (t, sym) ↔ 當沖量值 | 99.99% 有值；借券 / 當沖 ≤ 1 者 99.6% | 兩個獨立來源互相印證 |
| (f) | dt_share > 1 | 2 格 | 無單位錯配（清單名字） |

## 5. 對 design 的影響與時序注意（不改 §3–§5；補記於 §9）

1. **時序**：`TWTB4U` / `intraday/stat` 皆盤後公布（TWSE 約 16:00 後），特徵只能是 `dt_share(t−1)` 及其滾動版；rank 自相關 lag1 0.72 表示前一日值有代表性。前向 F 快照時亦以 t−1 為準。
2. **當沖過熱旗標**：`attention.clauses ∋ 13`（交易所判準，t 盤後才知 → 用 t−1）或 `dt_share(t−1) ≥ 0.6`（自算，門檻對齊第 13 款 67% 命中）兩種寫法並列；A1（隔日沖）3.3 的「當沖量異常 → 隔日沖籌碼弱」只能當池臂條件，不預註冊為新臂（臂數維持 4）。
3. **A4 / 空方**：借券費名字 99.99% 有當沖量值 → 前向空方快照可同時記 `dt_share`、`fee_shares / dt_shares`。
4. **M0**：M0 時段剖面的三分層可加「dt_share(t−1) 三分位」當第四個 null 分層（只量測）。
5. **池衛生 open thread（跨 campaign）**：興櫃期間 1min bar（量以股計）有 0.3–1.6% 落在 aprime 池；本 campaign 池條件已含 `in_list(t)`（興櫃不在清單）自然剔除，其他共用池的 campaign 需另評估。

## 6. 誠實邊界

- `dt_shares` 是交易所「當日沖銷交易成交股數」的定義（現股當沖，不含資券互抵）；資券當沖不在此表，D3 的「資券互抵」欄可補。
- 上櫃 2015 前五欄無註記，本回補自 2018-11 起不受影響。
- 60% 門檻與第 13 款的精確條文為判讀（`needs_regulatory_check`），kill 條件不引用。
- 興櫃單位問題只在 `v_day` 全 universe 加總時顯現；本工具已改為只對清單名字加總。
- exec cache 止於 2026-09-03，覆蓋率表只算到該日；DB 已到 2026-09-14。

## 7. 執行紀錄

- 端點探測（curl）：TPEx `intraday/stat` Daily / Monthly、非交易日（2025-09-29、2026-07-10）、深度（2014-01-06、2018-11-01）；TWSE `TWTB4U` 同日期。
- 回補：1,907 天 × 2 請求、`--sleep 2.0`，06:48 → 09:21 UTC（約 2.5 小時），0 失敗 0 warning；另補 2026-09-14（啟動時尚未在交易日曆）。
- 驗證工具一次約 3 分鐘（載入 exec cache + 3.3M 列清單）。
- 修正一次：市場對照分母原本對全 universe 加總，因興櫃股數單位出現 3.3 倍異常 → 改為清單名字加總並加興櫃診斷表。

---

# 附錄：工具輸出（`tools/tw_tristate/d002_daytrade_share.py`）



> Source: NetGetStocks `daytrade.market_daily` + `flags.daytrade_list` volume columns (`stock_crawler/twse_daytrade.py`, `backfill_daytrade.py`); universe = exec-cache columns (1min names); aprime = `pool_mask(p, ex, 'aprime')`; dt_share = dt_shares / (v_day × 1000) with v_day the 1min-track volume (張); exec cache 2019-01-02..2026-09-03; list days 2019-01-02..2026-09-03 (1857 of 1857 exec days).


## A1. Inventory

| table | market | rows | first | last | days | vol_filled % | vol_zero % |
|---|---|---|---|---|---|---|---|
| daytrade.market_daily | TW | 1870 | 2019-01-02 | 2026-09-14 | 1870 |  |  |
| daytrade.market_daily | TWO | 1870 | 2019-01-02 | 2026-09-14 | 1870 |  |  |
| flags.daytrade_list | TW | 1959020 | 2019-01-02 | 2026-09-14 | 1871 | 99.94 | 8.33 |
| flags.daytrade_list | TWO | 1334407 | 2019-01-02 | 2026-09-14 | 1871 | 99.94 | 14.8 |

**Published market share (%, exchange totals; mean / median of daily values)**

| year | dt_shares_pct_mean(TW) | dt_shares_pct_mean(TWO) | dt_shares_pct_median(TW) | dt_shares_pct_median(TWO) | dt_buy_pct_mean(TW) | dt_buy_pct_mean(TWO) | dt_buy_pct_median(TW) | dt_buy_pct_median(TWO) |
|---|---|---|---|---|---|---|---|---|
| 2019 | 13.11 | 14.06 | 13.14 | 14.17 | 26.38 | 34.22 | 26.58 | 34.44 |
| 2020 | 19.18 | 17.54 | 19.05 | 17.19 | 30.93 | 34.86 | 31.05 | 34.55 |
| 2021 | 26.76 | 24.06 | 26.27 | 22.72 | 40.49 | 41.72 | 41.01 | 40.16 |
| 2022 | 21.61 | 25.72 | 21.49 | 25.28 | 39.17 | 48.67 | 39.14 | 48.63 |
| 2023 | 19.95 | 19.99 | 19.86 | 20.12 | 37.76 | 40.31 | 37.93 | 40.26 |
| 2024 | 19.26 | 21.04 | 19.08 | 20.88 | 35.95 | 40.75 | 35.88 | 40.88 |
| 2025 | 21.88 | 26.49 | 21.67 | 26.31 | 36.14 | 46.93 | 36.78 | 47.38 |
| 2026 | 24.38 | 22.12 | 24.36 | 21.94 | 37.91 | 43.19 | 37.77 | 43.1 |

## A2. Coverage of (t, sym) cells

| set | year | cells | cells_on_list_days | with_dt_volume % | dt_volume>0 % | with_dt_volume TW % | with_dt_volume TWO % |
|---|---|---|---|---|---|---|---|
| universe(1min bars) | 2019 | 260006 | 260006 | 88.07 | 78.91 | 91.6 | 82.56 |
| universe(1min bars) | 2020 | 273531 | 273531 | 87.03 | 82.73 | 90.2 | 82.16 |
| universe(1min bars) | 2021 | 276848 | 276848 | 88.78 | 85.94 | 91.18 | 85.32 |
| universe(1min bars) | 2022 | 284674 | 284674 | 91.22 | 88.03 | 92.94 | 89.18 |
| universe(1min bars) | 2023 | 280601 | 280601 | 91.95 | 89 | 93.33 | 90.55 |
| universe(1min bars) | 2024 | 286338 | 286338 | 93.05 | 92.01 | 94.36 | 91.84 |
| universe(1min bars) | 2025 | 288303 | 288303 | 93.92 | 92.39 | 95.45 | 92.49 |
| universe(1min bars) | 2026 | 191894 | 191894 | 92.47 | 91.79 | 94.24 | 90.57 |
| aprime | 2019 | 82002 | 82002 | 96.29 | 96.24 | 97.32 | 93.15 |
| aprime | 2020 | 117605 | 117605 | 94.51 | 94.48 | 96.41 | 89.02 |
| aprime | 2021 | 142519 | 142519 | 93.86 | 93.83 | 95.36 | 90.48 |
| aprime | 2022 | 133554 | 133554 | 96.09 | 96.09 | 96.93 | 94.06 |
| aprime | 2023 | 150783 | 150783 | 96.4 | 96.39 | 97.21 | 94.83 |
| aprime | 2024 | 172997 | 172997 | 96.52 | 96.51 | 97.39 | 94.8 |
| aprime | 2025 | 147507 | 147507 | 97.37 | 97.01 | 98.23 | 95.31 |
| aprime | 2026 | 118661 | 118661 | 94.78 | 94.77 | 96.02 | 92.25 |

(with_dt_volume = name on that day's list with a non-NULL volume; absent names = NaN; TW / TWO = split by exchange)

## A3. Per-stock day-trade share

| set | year | cells | p10 | p25 | p50 | p75 | p90 | mean | share>1 % | share>0.6 % | |impl/close-1| p50 | |impl/close-1| p99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| universe | 2019 | 228991 | 0 | 0.035 | 0.095 | 0.201 | 0.345 | 0.14 | 0 | 0.96 | 0.004 | 0.034 |
| universe | 2020 | 238022 | 0.024 | 0.067 | 0.14 | 0.252 | 0.387 | 0.177 | 0 | 1.46 | 0.006 | 0.046 |
| universe | 2021 | 245781 | 0.041 | 0.096 | 0.184 | 0.311 | 0.456 | 0.22 | 0 | 2.9 | 0.006 | 0.048 |
| universe | 2022 | 259667 | 0.045 | 0.104 | 0.195 | 0.326 | 0.479 | 0.232 | 0 | 4 | 0.006 | 0.042 |
| universe | 2023 | 258006 | 0.043 | 0.098 | 0.187 | 0.312 | 0.453 | 0.221 | 0 | 2.76 | 0.005 | 0.037 |
| universe | 2024 | 266425 | 0.075 | 0.138 | 0.231 | 0.352 | 0.485 | 0.258 | 0 | 3.55 | 0.006 | 0.042 |
| universe | 2025 | 270764 | 0.082 | 0.152 | 0.245 | 0.363 | 0.494 | 0.269 | 0 | 3.91 | 0.006 | 0.042 |
| universe | 2026 | 177436 | 0.101 | 0.171 | 0.266 | 0.383 | 0.495 | 0.284 | 0 | 2.69 | 0.007 | 0.051 |
| aprime | 2019 | 78959 | 0.054 | 0.098 | 0.179 | 0.3 | 0.428 | 0.213 | 0 | 1.59 | 0.005 | 0.035 |
| aprime | 2020 | 111149 | 0.075 | 0.126 | 0.209 | 0.326 | 0.451 | 0.24 | 0 | 2.34 | 0.006 | 0.045 |
| aprime | 2021 | 133763 | 0.098 | 0.156 | 0.249 | 0.374 | 0.506 | 0.278 | 0 | 4.11 | 0.007 | 0.049 |
| aprime | 2022 | 128337 | 0.121 | 0.184 | 0.28 | 0.413 | 0.552 | 0.311 | 0 | 6.75 | 0.006 | 0.042 |
| aprime | 2023 | 145362 | 0.107 | 0.166 | 0.257 | 0.38 | 0.509 | 0.285 | 0 | 4.26 | 0.005 | 0.035 |
| aprime | 2024 | 166977 | 0.123 | 0.187 | 0.278 | 0.396 | 0.521 | 0.302 | 0 | 4.8 | 0.006 | 0.04 |
| aprime | 2025 | 143630 | 0.143 | 0.21 | 0.3 | 0.419 | 0.544 | 0.324 | 0 | 5.97 | 0.006 | 0.04 |
| aprime | 2026 | 112465 | 0.157 | 0.224 | 0.317 | 0.429 | 0.529 | 0.332 | 0 | 3.86 | 0.008 | 0.051 |

**share > 1 cells (universe)**: 2; top names: 6016:1, 3290:1

**Cross-sectional dispersion of dt_share per day (yearly mean)**

| year | xs_sd | xs_p90-p10 |
|---|---|---|
| 2019 | 0.14 | 0.341 |
| 2020 | 0.143 | 0.356 |
| 2021 | 0.16 | 0.409 |
| 2022 | 0.168 | 0.428 |
| 2023 | 0.159 | 0.407 |
| 2024 | 0.156 | 0.402 |
| 2025 | 0.157 | 0.403 |
| 2026 | 0.147 | 0.386 |

**Persistence of the cross-sectional rank of dt_share (mean over days)**

| lag | xs rank autocorr mean | p10 |
|---|---|---|
| 1 | 0.722 | 0.672 |
| 5 | 0.641 | 0.586 |
| 20 | 0.574 | 0.519 |

## A4. Market-level check vs published share

| market | year | days | names_on_list | num_cov | den_cov | list-names dt_share % | published % | corr(daily) |
|---|---|---|---|---|---|---|---|---|
| TW | 2019 | 237 | 645 | 0.812 | 0.457 | 23.03 | 13.1 | 0.755 |
| TW | 2020 | 245 | 646 | 0.832 | 0.534 | 28.62 | 19.18 | 0.745 |
| TW | 2021 | 243 | 666 | 0.948 | 0.628 | 39.63 | 26.79 | 0.905 |
| TW | 2022 | 246 | 688 | 0.905 | 0.521 | 37.51 | 21.61 | 0.68 |
| TW | 2023 | 239 | 701 | 0.912 | 0.511 | 35.57 | 19.95 | 0.761 |
| TW | 2024 | 242 | 715 | 0.895 | 0.464 | 36.64 | 19.26 | 0.781 |
| TW | 2025 | 243 | 726 | 0.921 | 0.533 | 37.94 | 21.88 | 0.779 |
| TW | 2026 | 162 | 715 | 0.862 | 0.507 | 41.34 | 24.48 | 0.715 |
| TWO | 2019 | 237 | 320 | 0.833 | 0.337 | 34.65 | 14.07 | 0.601 |
| TWO | 2020 | 245 | 325 | 0.857 | 0.414 | 35.38 | 17.54 | 0.7 |
| TWO | 2021 | 243 | 344 | 0.901 | 0.492 | 43.76 | 24.08 | 0.937 |
| TWO | 2022 | 246 | 367 | 0.898 | 0.484 | 47.57 | 25.72 | 0.661 |
| TWO | 2023 | 239 | 378 | 0.86 | 0.406 | 42.17 | 19.99 | 0.619 |
| TWO | 2024 | 242 | 385 | 0.839 | 0.372 | 46.96 | 21.04 | 0.787 |
| TWO | 2025 | 243 | 388 | 0.894 | 0.441 | 53.18 | 26.49 | 0.806 |
| TWO | 2026 | 162 | 379 | 0.889 | 0.418 | 47.14 | 22.18 | 0.669 |

(num_cov = Σ dt_shares over universe names on the list / published total; den_cov = Σ v_day×1000 over the same names / implied market total; both must be < 1. list-names dt_share is volume-weighted over liquid names only, so it sits above the published all-securities figure once ETF volume dominates the market.)

**Universe names whose 1min volume is in shares, not lots (median v_day×1000 / bars.volume > 50; pre-listing 興櫃 bars)**

| year | names(v_day in shares) | cells | on a dt list | in aprime | % of aprime cells | examples |
|---|---|---|---|---|---|---|
| 2019 | 33 | 5772 | 237 | 469 | 0.572 | 1342, 2241, 2743, 3138, 3430, 3666 |
| 2020 | 37 | 4727 | 289 | 648 | 0.551 | 1342, 2211, 2753, 3138, 3430, 3666 |
| 2021 | 39 | 7148 | 359 | 2295 | 1.61 | 2753, 3430, 3447, 3666, 4583, 4768 |
| 2022 | 29 | 5862 | 63 | 963 | 0.721 | 1294, 2645, 3430, 3447, 4749, 4772 |
| 2023 | 13 | 2828 | 0 | 784 | 0.52 | 1294, 4749, 4772, 5548, 6617, 6739 |
| 2024 | 7 | 1669 | 183 | 531 | 0.307 | 1294, 4749, 4772, 6739, 6913, 6968 |
| 2025 | 0 | 0 | 0 | 0 | 0 |  |
| 2026 | 0 | 0 | 0 | 0 | 0 |  |

## A5. Cross-check: attention clause 13 (當日沖銷比率)

| set | p10 | p25 | p50 | p75 | p90 | mean | n | >=0.6 % |
|---|---|---|---|---|---|---|---|---|
| attention #13 rows, dt_share(t) | 0.493 | 0.572 | 0.652 | 0.717 | 0.773 | 0.638 | 5034 | 67.4 |
| attention #13 rows, 6-day mean | 0.524 | 0.58 | 0.622 | 0.669 | 0.718 | 0.62 | 5069 | 64 |
| universe base, dt_share(t) | 0.04 | 0.099 | 0.194 | 0.32 | 0.459 | 0.225 | 1945092 | 2.8 |
| universe base, 6-day mean | 0.062 | 0.115 | 0.2 | 0.307 | 0.427 | 0.225 | 1939462 | 1.6 |

attention rows with clause 13 in universe: 5108 (of 5128 total); per year (n, median dt_share(t), share with a volume):

| year | n | p50 | cov |
|---|---|---|---|
| 2020 | 22 | 0.762 | 0.045 |
| 2021 | 425 | 0.638 | 0.993 |
| 2022 | 1264 | 0.668 | 0.997 |
| 2023 | 728 | 0.653 | 0.986 |
| 2024 | 1082 | 0.647 | 0.983 |
| 2025 | 1272 | 0.653 | 0.99 |
| 2026 | 315 | 0.625 | 0.984 |

## A6. Cross-check: day-trade borrow fee (BFIF8U / TPEx, L-OP06)

| metric | value |
|---|---|
| fee (t,sym) rows in universe | 42779 |
|   with a dt volume (non-NULL) | 99.99 |
|   with dt_shares > 0 | 99.67 |
|   fee_shares > dt_shares (%) | 0.38 |
|   fee_shares / dt_shares p50 | 0.001 |
|   fee_shares / dt_shares p90 | 0.022 |
| dt_share(t) of fee names p50 | 0.451 |
| dt_share(t) universe base p50 | 0.194 |
| dt_share(t) of fee names >= 0.6 (%) | 20.5 |
| dt_share(t) universe base >= 0.6 (%) | 2.8 |

per year:

| year | rows | names | dt_share_p50 | fee_over_dt_p50 | fee_gt_dt_pct |
|---|---|---|---|---|---|
| 2019 | 2217 | 497 | 0.392 | 0.002 | 0.586 |
| 2020 | 4501 | 718 | 0.386 | 0.002 | 0.578 |
| 2021 | 6904 | 796 | 0.456 | 0.001 | 0.391 |
| 2022 | 5015 | 742 | 0.498 | 0.001 | 0.359 |
| 2023 | 4955 | 782 | 0.461 | 0.001 | 0.303 |
| 2024 | 6624 | 904 | 0.463 | 0.001 | 0.362 |
| 2025 | 6323 | 862 | 0.476 | 0.001 | 0.269 |
| 2026 | 6240 | 777 | 0.443 | 0.001 | 0.337 |

(fee_shares = shares that were day-traded short and could not be covered -> borrowed at the fee; they are a subset of that day's day-trade shares, so fee/dt should be ≤ 1)
