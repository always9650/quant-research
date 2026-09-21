# D003 — Phase 0 D3：融資融券餘額 + 借券賣出（NetGetStocks `margin.daily` / `margin.market_daily`，2026-09-16）

> 分支：NetGetStocks `worktree/tw-margin-crawler`（496d743，base `stock_us`）＋ RLHF_Quant `worktree/tw-tristate-phase0-d3`（`tools/tw_tristate/d003_margin.py`）。
> 定位：資料層驗證，不是實驗；**無任何歷史面讀數宣稱**。design §2.2 D3 = 散戶指標（handbook 3.3）、路線 B 券源代理。所有讀數皆盤後公布（TWSE 每晚 20:30 與 22:30 兩次更新）→ 只能進次日決策（L-BP02）。

## 0. 結論（TL;DR）

| 項 | 結果 |
|---|---|
| 端點 | 四個端點全部 `verified`，歷史深度實測 **2018-11-01** 兩市皆可回（先前只測到 2021-01-29）：TWSE `marginTrading/MI_MARGN?selectType=ALL`（第一表市場合計、第二表逐檔，**張**）、`marginTrading/TWT93U`（扁平 fields/data、非 tables；融券 + 借券賣出，**股**；末列「合計」）；TPEx `margin/balance`（逐檔 20 欄，張；`summary` 兩列 = 上櫃市場合計）、`margin/sbl`（融券 + 借券賣出，股）。非交易日：MI_MARGN `stat != OK`、TWT93U `stat OK` 但 data 空、TPEx 兩表 data 空，皆視為休市 |
| 落地 | schema `margin`：`daily`（(date, symbol) 主鍵；融資六欄 + 融券六欄 + 資券互抵 + 註記 ＋ 借券賣出六欄 + 備註，**所有股數統一為股、張 ×1000**；TPEx 另存資／券使用率 %）與 `market_daily`（(date, market)；股數為股、金額為元）。2018-11-01..2026-09-14：`daily` 上市 2.15M 列、上櫃 1.53M 列、兩市各 1,913 天；`market_daily` 1,913 × 2。回補 1,909 天、休市 2、失敗 0、warning 0；每日免費對帳 **1,909 天全部 1.000**：(i) 逐列恆等式「今日餘額 = 前日 + 買 − 賣 − 償還」、(ii) 融券今日餘額 TWT93U（股）≡ MI_MARGN（張×1000）、TPEx sbl ≡ balance 同理。crontab 每日 23:00 台北（`backfill_margin.py --recent-days 45`，**需合併進 `stock_us` 才生效**） |
| 單位驗證 | TPEx 自己公布的「資使用率 %」對本表 `fin_balance / fin_limit`：657,259 格 \|diff\| p50 0.005 pp、p99 0.010 pp、**100% ≤ 0.05 pp** → 張→股換算與限額語意正確。`fin_util`、`sbl_sell / v_day`、`offset / v_day` 三個必須 ≤ 1 的比值：> 1 者 0% / ≤ 0.004% / 0% |
| 覆蓋 | 1min universe (t, sym) 格子有融資融券列：93.3%（2019）→ 99.5%（2026）；上市 95.9–99.8%、上櫃 88.8–99.5%；有借券賣出列 94.0–99.6%。**aprime 池 95.7–99.7%**。缺的是非信用交易標的與上市前興櫃 bar |
| 分佈（aprime） | 融資使用率 `fin_balance / fin_limit` 中位 0.09–0.12、p90 0.29–0.33（限額 = 上市股份 25%，故中位約占流通股 2.5%）；券資比中位 0.038（2019）→ 0.006（2026）持續下降；融券賣出 / 日量中位 ≤ 0.004；**借券賣出 / 日量中位 0.006（2019）→ 0.024（2026）、p90 0.08 → 0.14 逐年上升**；借券餘額 / 20 日均量中位 1.0–2.9（存量對流量，> 1 正常）；資券互抵 / 日量 p90 僅 0.002–0.004；融券額度餘裕 `1 − short_balance / short_limit` p10 0.96–0.995 |
| 連續性 | `prev(t) == balance(t−1)`：融資 98.1–99.4%、融券 99.2–100%、借券 99.3–100%（缺口 = 除權息／減資與借券「當日調整」欄） |
| 市場層 | universe Σ 融資餘額 / 交易所公布合計 0.69–0.84（上市 0.69–0.82、上櫃 0.78–0.84），日相關 0.66–0.998 |
| 交叉檢查 | (a) 注意第 12 款（借券賣出）2,149 列：當日 `sbl_sell / v_day` 中位 **0.124** vs universe 基準 0.005（基準 p90 0.084）——與交易所判準同向。(b) 停券註記 `note X`（MI_MARGN）↔ `sbl_note X`（TWT93U）**99.9%** 一致。(c) 資券互抵 / D2 現股當沖股數：中位 0、p90 ≤ 0.014 → 台股當沖流量 **> 98% 走現股當沖**，資券當沖可忽略。(d) 券差借券費列（L-OP06）42,779：98.1% 當日有融資融券列、停券 3.7% vs 基準 8.3%、融券餘裕中位 0.99、次日可借券賣出限額中位 1.69M 股 |
| 異常 | TPEx `balance` 2024-12-31..2025-01-07 有 36 檔連續一週缺列（sbl 有、balance 無）；TPEx 備註含 `1 / 2 / 6 / A / B / C / D / *` 等代碼，API 未附圖例，原樣入庫不解讀；`sbl_sell > v_day` 0.004% 格（TWSE 註明借券賣出含鉅額交易） |
| 決策 | **Keep**：D3 落地。特徵候選（t−1）：散戶指標 = `Δfin_balance / v20`、`fin_util`；券源代理 = 融券餘裕、`sbl_next_limit`、`note X`；當沖過熱可與 D2 `dt_share` 並列。**不做任何報酬量測** |

## 1. 來源與 schema

| 表 | 來源 | 粒度 | 主鍵 | 重點欄（皆股 / 元） |
|---|---|---|---|---|
| `margin.daily` | MI_MARGN 第二表 + TWT93U（上市）；balance + sbl（上櫃），同日以 symbol 外部合併 | 一列一 (date, symbol) | (date, symbol) | `fin_{buy,sell,cash_repay,prev,balance,limit}`、`fin_util_pct`（TPEx）、`short_{sell,buy,stock_repay,prev,balance,limit}`、`short_util_pct`（TPEx）、`offset_shares`、`note`；`sbl_{prev,sell,return,adjust,balance,next_limit}`、`sbl_note` |
| `margin.market_daily` | MI_MARGN 第一表（融資／融券張、融資金額仟元）；balance `summary`（合計張、融資金仟元） | 一列一 (date, market) | (date, market) | `fin_*`、`short_*`（股）、`fin_amt_*`（元） |

註記原樣入庫：MI_MARGN `註記` O 停止融資／X 停止融券／@ 融資分配／% 融券分配／! 停止買賣；TWT93U `備註` X 停券／Y 未取得信用資格／V 不得借券／% 分配／Z 借券總量控管／! 停止買賣；TPEx 備註代碼未解讀。

## 2. 驗證方法

`tools/tw_tristate/d003_margin.py`：universe / aprime / exec cache 與 D1、D2 相同；所有比值以 1min 軌 `v_day × 1000`（張→股）當分母（L-BP04 同軌）；`v20` = 20 日均量；交叉檢查用 `flags.attention.clauses`、D2 的 `flags.daytrade_list.dt_shares`、`Datas/tw_daytrade_borrow_fee.pkl`。

## 3. 讀數

見附錄 §A1–A6（工具產生）。補充：

- 2021 是融資高峰（券資比反而最低，中位 0.019），2026 券資比降到 0.006、融券賣出 / 日量 p90 只剩 0.007——融券作為空方工具在萎縮，借券賣出在上升（p90 0.14），與 L-OP02 路線 B 的「券源」討論一致：**券源代理應以借券欄位為主、融券為輔**。
- 上市列的 `note` 設定率 11%（O/X 為主），上櫃 32%（含未解讀代碼）；`sbl_note` 上市 11%、上櫃 23%（V 不得借券占大宗）。

## 4. 交叉檢查判讀

| # | 檢查 | 讀數 | 判讀 |
|---|---|---|---|
| (a) | 逐列恆等式 | 1,909 天 1.000 | 解析無錯欄 |
| (b) | 融券餘額兩來源（股 vs 張×1000） | 1,909 天 1.000 | 單位換算正確 |
| (c) | TPEx 公布使用率 vs 自算 | 100% ≤ 0.05 pp | 限額語意正確 |
| (d) | 連續性 prev(t) = balance(t−1) | 98–100% | 無缺日 |
| (e) | 注意第 12 款 ↔ 借券賣出 / 日量 | 中位 0.124 vs 0.005 | 同向、量級正確 |
| (f) | 停券註記兩來源 | 99.9% | 互相印證 |
| (g) | 資券互抵 vs 現股當沖 | p90 ≤ 0.014 | 當沖流量幾乎全在現股 |

## 5. 對 design 的影響與時序注意（不改 §3–§5；補記於 §9）

1. **時序**：TWSE 20:30 / 22:30 更新、TPEx 盤後 → 一律 t−1 進次日決策；cron 23:00。
2. **散戶指標（handbook 3.3）**：`Δfin_balance(t−1) / v20`、`fin_util(t−1)` 作 A1 池臂條件或 M0 第五個 null 分層；不新增預註冊臂。
3. **路線 B 券源代理**：`1 − short_balance / short_limit`、`sbl_next_limit`、`note ∋ X` 三欄進前向空方快照；A4 只量 `p_lock`，不用它們算 alpha。
4. **當沖過熱**：D2 `dt_share` 已足夠，資券互抵可忽略（p90 < 1.5%）。
5. **興櫃 open thread**：與 D2 相同，融資融券列的缺席自然剔除興櫃 bar。

## 6. 誠實邊界

- TPEx 備註代碼未解讀；限額欄語意兩市不同（TWSE「次一營業日限額」、TPEx「資限額」），使用率驗證只做了上櫃。
- 借券賣出含鉅額交易，`sbl_sell / v_day` 極少數 > 1。
- 融資「限額 = 25% 上市股份」為交易所 notes 說明，本檔用它推算流通股占比為判讀，`needs_regulatory_check`。
- exec cache 止於 2026-09-03，覆蓋率表只算到該日；DB 已到 2026-09-14。

## 7. 執行紀錄

- 端點探測（curl）：四端點於 2019-01-02、2018-11-01、2026-09-11；休市 2025-09-29。
- 回補：1,911 天 × 4 請求、`--sleep 1.5`，00:40 → 04:32 UTC（約 3.9 小時），0 失敗 0 warning。
- 驗證工具一次約 6 分鐘（載入 3.6M 列 × 22 欄）。
- 修正一次：`v_day = 0` 格造成 `Δfin / v_day` 出現 −inf，改為 NaN。

---

# 附錄：工具輸出（`tools/tw_tristate/d003_margin.py`）



> Source: NetGetStocks `margin.daily` + `margin.market_daily` (`stock_crawler/twse_margin.py`, `backfill_margin.py`); universe = exec-cache columns (1min names); aprime = `pool_mask(p, ex, 'aprime')`; all share quantities in shares; exec cache 2019-01-02..2026-09-03; margin days 2019-01-02..2026-09-14 (1857 of 1857 exec days).


## A1. Inventory

| table | market | rows | first | last | days | margin block % | sbl block % | note set % | sbl_note set % |
|---|---|---|---|---|---|---|---|---|---|
| margin.market_daily | TW | 1870 | 2019-01-02 | 2026-09-14 | 1870 |  |  |  |  |
| margin.market_daily | TWO | 1870 | 2019-01-02 | 2026-09-14 | 1870 |  |  |  |  |
| margin.daily | TW | 2106353 | 2019-01-02 | 2026-09-14 | 1870 | 99.67 | 99.94 | 11.01 | 11.19 |
| margin.daily | TWO | 1499385 | 2019-01-02 | 2026-09-14 | 1870 | 97.23 | 100 | 31.69 | 22.65 |

**note symbols × market (MI_MARGN / balance: O 停止融資, X 停止融券, @ 融資分配, % 融券分配, ! 停止買賣)**

| note | TW | TWO |
|---|---|---|
| ! | 3393 | 2875 |
| % | 10 | 0 |
| * | 0 | 1888 |
| 1 | 0 | 443816 |
| 2 | 0 | 2466 |
| 6 | 0 | 4708 |
| @ | 3256 | 6447 |
| A | 0 | 25106 |
| B | 0 | 31503 |
| C | 0 | 191753 |
| D | 0 | 4708 |
| O | 141525 | 158067 |
| X | 227478 | 297337 |

**sbl_note symbols × market (TWT93U / sbl: X 停券, Y 無信用資格, V, %, Z, !)**

| sbl_note | TW | TWO |
|---|---|---|
| ! | 3358 | 2875 |
| % | 10 | 0 |
| V | 124116 | 138873 |
| X | 227211 | 297320 |
| Y | 6948 | 41558 |
| Z | 286 | 1662 |

## A2. Coverage of (t, sym) cells

| set | year | cells | margin row % | sbl row % | margin TW % | margin TWO % |
|---|---|---|---|---|---|---|
| universe(1min bars) | 2019 | 260006 | 93.32 | 94.04 | 95.88 | 88.79 |
| universe(1min bars) | 2020 | 273531 | 93.63 | 94.51 | 96.12 | 89.23 |
| universe(1min bars) | 2021 | 276848 | 93.46 | 94.73 | 95.32 | 90.17 |
| universe(1min bars) | 2022 | 284674 | 93.95 | 95.4 | 95.91 | 90.69 |
| universe(1min bars) | 2023 | 280601 | 94.83 | 96.16 | 96.45 | 92.21 |
| universe(1min bars) | 2024 | 286338 | 96.4 | 97.34 | 97.68 | 94.43 |
| universe(1min bars) | 2025 | 288303 | 97.89 | 98.36 | 99.03 | 96.32 |
| universe(1min bars) | 2026 | 191894 | 99.53 | 99.56 | 99.81 | 99.51 |
| aprime | 2019 | 82002 | 96.64 | 97.67 | 97.83 | 93.24 |
| aprime | 2020 | 117605 | 96.43 | 97.69 | 98.59 | 90.06 |
| aprime | 2021 | 142519 | 95.66 | 97.33 | 97.41 | 91.19 |
| aprime | 2022 | 133554 | 96.44 | 97.96 | 97.73 | 93.23 |
| aprime | 2023 | 150783 | 97.19 | 98.65 | 98.54 | 94.37 |
| aprime | 2024 | 172997 | 98.16 | 99.09 | 99.07 | 96.08 |
| aprime | 2025 | 147507 | 98.42 | 99.02 | 99.22 | 96.57 |
| aprime | 2026 | 118661 | 99.68 | 99.72 | 99.77 | 99.48 |

(names without a margin row = not 融資融券-eligible that day, or not yet listed; the exec cache holds pre-listing 興櫃 bars)

## A3. Ratios

**universe**

| ratio | year | n | p10 | p50 | p90 | mean | >1 % | <0 % |
|---|---|---|---|---|---|---|---|---|
| fin_util = fin_balance/fin_limit | 2019 | 226877 | 0.008 | 0.084 | 0.277 | 0.121 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2020 | 236966 | 0.007 | 0.074 | 0.258 | 0.11 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2021 | 242848 | 0.01 | 0.096 | 0.288 | 0.129 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2022 | 255796 | 0.009 | 0.084 | 0.263 | 0.116 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2023 | 255255 | 0.009 | 0.077 | 0.268 | 0.116 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2024 | 265434 | 0.012 | 0.094 | 0.306 | 0.135 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2025 | 269320 | 0.011 | 0.079 | 0.269 | 0.117 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2026 | 180860 | 0.011 | 0.083 | 0.271 | 0.119 | 0 | 0 |
| 券資比 = short_balance/fin_balance | 2019 | 231635 | 0 | 0.007 | 0.119 | 0.041 | 0.006 | 0 |
| 券資比 = short_balance/fin_balance | 2020 | 243530 | 0 | 0.011 | 0.124 | 0.045 | 0.048 | 0 |
| 券資比 = short_balance/fin_balance | 2021 | 246357 | 0 | 0.008 | 0.098 | 0.037 | 0.022 | 0 |
| 券資比 = short_balance/fin_balance | 2022 | 258602 | 0 | 0.011 | 0.16 | 0.054 | 0.018 | 0 |
| 券資比 = short_balance/fin_balance | 2023 | 259360 | 0 | 0.01 | 0.114 | 0.041 | 0.015 | 0 |
| 券資比 = short_balance/fin_balance | 2024 | 269383 | 0 | 0.007 | 0.084 | 0.031 | 0.036 | 0 |
| 券資比 = short_balance/fin_balance | 2025 | 274677 | 0 | 0.007 | 0.077 | 0.03 | 0.03 | 0 |
| 券資比 = short_balance/fin_balance | 2026 | 185819 | 0 | 0.003 | 0.035 | 0.014 | 0.004 | 0 |
| Δfin_balance / v_day | 2019 | 242631 | -0.162 | 0 | 0.113 | -0.053 |  | 48.542 |
| Δfin_balance / v_day | 2020 | 255979 | -0.126 | 0 | 0.095 | -0.019 |  | 48.201 |
| Δfin_balance / v_day | 2021 | 258744 | -0.109 | 0 | 0.084 | -0.013 |  | 49.024 |
| Δfin_balance / v_day | 2022 | 267446 | -0.126 | -0.002 | 0.082 | -0.023 |  | 51.188 |
| Δfin_balance / v_day | 2023 | 266098 | -0.115 | -0.001 | 0.082 | -0.017 |  | 50.321 |
| Δfin_balance / v_day | 2024 | 276025 | -0.105 | -0.001 | 0.079 | -0.012 |  | 50.245 |
| Δfin_balance / v_day | 2025 | 282184 | -0.111 | -0.001 | 0.074 | -0.017 |  | 50.917 |
| Δfin_balance / v_day | 2026 | 190997 | -0.094 | 0 | 0.069 | -0.01 |  | 49.536 |
| short_sell / v_day | 2019 | 242631 | 0 | 0 | 0.021 | 0.008 | 0 | 0 |
| short_sell / v_day | 2020 | 255979 | 0 | 0 | 0.018 | 0.006 | 0 | 0 |
| short_sell / v_day | 2021 | 258744 | 0 | 0 | 0.014 | 0.005 | 0 | 0 |
| short_sell / v_day | 2022 | 267446 | 0 | 0 | 0.024 | 0.009 | 0 | 0 |
| short_sell / v_day | 2023 | 266098 | 0 | 0 | 0.013 | 0.005 | 0 | 0 |
| short_sell / v_day | 2024 | 276025 | 0 | 0 | 0.012 | 0.005 | 0 | 0 |
| short_sell / v_day | 2025 | 282184 | 0 | 0 | 0.012 | 0.005 | 0 | 0 |
| short_sell / v_day | 2026 | 190997 | 0 | 0 | 0.006 | 0.003 | 0 | 0 |
| sbl_sell / v_day | 2019 | 244500 | 0 | 0 | 0.051 | 0.016 | 0 | 0 |
| sbl_sell / v_day | 2020 | 258380 | 0 | 0.001 | 0.051 | 0.017 | 0 | 0 |
| sbl_sell / v_day | 2021 | 262261 | 0 | 0.003 | 0.059 | 0.02 | 0.004 | 0 |
| sbl_sell / v_day | 2022 | 271572 | 0 | 0.005 | 0.08 | 0.026 | 0 | 0 |
| sbl_sell / v_day | 2023 | 269813 | 0 | 0.007 | 0.089 | 0.029 | 0.001 | 0 |
| sbl_sell / v_day | 2024 | 278731 | 0 | 0.012 | 0.104 | 0.036 | 0.003 | 0 |
| sbl_sell / v_day | 2025 | 283540 | 0 | 0.013 | 0.108 | 0.037 | 0 | 0 |
| sbl_sell / v_day | 2026 | 191044 | 0 | 0.016 | 0.117 | 0.04 | 0 | 0 |
| sbl_balance / v20 | 2019 | 235261 | 0 | 1.159 | 6.447 | 2.469 | 53.553 | 0 |
| sbl_balance / v20 | 2020 | 258464 | 0 | 0.854 | 4.081 | 1.638 | 45.498 | 0 |
| sbl_balance / v20 | 2021 | 262248 | 0.089 | 1.133 | 5.833 | 2.242 | 53.398 | 0 |
| sbl_balance / v20 | 2022 | 271567 | 0.234 | 2.277 | 9.084 | 3.687 | 71.451 | 0 |
| sbl_balance / v20 | 2023 | 269804 | 0.277 | 2.052 | 8.266 | 3.414 | 69.815 | 0 |
| sbl_balance / v20 | 2024 | 278731 | 0.297 | 2.064 | 8.756 | 3.515 | 69.801 | 0 |
| sbl_balance / v20 | 2025 | 283557 | 0.413 | 2.929 | 9.828 | 4.322 | 78.599 | 0 |
| sbl_balance / v20 | 2026 | 191026 | 0.295 | 2.217 | 8.515 | 3.525 | 70.648 | 0 |
| offset_shares / v_day | 2019 | 242631 | 0 | 0 | 0.003 | 0.001 | 0 | 0 |
| offset_shares / v_day | 2020 | 255979 | 0 | 0 | 0.003 | 0.002 | 0 | 0 |
| offset_shares / v_day | 2021 | 258744 | 0 | 0 | 0.002 | 0.002 | 0 | 0 |
| offset_shares / v_day | 2022 | 267446 | 0 | 0 | 0.002 | 0.001 | 0 | 0 |
| offset_shares / v_day | 2023 | 266098 | 0 | 0 | 0.002 | 0.001 | 0 | 0 |
| offset_shares / v_day | 2024 | 276025 | 0 | 0 | 0.002 | 0.002 | 0 | 0 |
| offset_shares / v_day | 2025 | 282184 | 0 | 0 | 0.002 | 0.001 | 0 | 0 |
| offset_shares / v_day | 2026 | 190997 | 0 | 0 | 0.002 | 0.003 | 0 | 0 |
| short headroom = 1 − short_balance/short_limit | 2019 | 226877 | 0.984 | 1 | 1 | 0.993 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2020 | 236966 | 0.982 | 0.999 | 1 | 0.993 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2021 | 242848 | 0.984 | 1 | 1 | 0.993 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2022 | 255796 | 0.98 | 0.999 | 1 | 0.992 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2023 | 255255 | 0.984 | 0.999 | 1 | 0.994 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2024 | 265434 | 0.986 | 1 | 1 | 0.994 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2025 | 269320 | 0.99 | 1 | 1 | 0.995 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2026 | 180860 | 0.995 | 1 | 1 | 0.998 |  | 0 |

**aprime**

| ratio | year | n | p10 | p50 | p90 | mean | >1 % | <0 % |
|---|---|---|---|---|---|---|---|---|
| fin_util = fin_balance/fin_limit | 2019 | 78010 | 0.006 | 0.098 | 0.334 | 0.139 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2020 | 110514 | 0.005 | 0.091 | 0.307 | 0.129 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2021 | 131903 | 0.008 | 0.118 | 0.33 | 0.148 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2022 | 125923 | 0.006 | 0.096 | 0.295 | 0.131 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2023 | 143674 | 0.007 | 0.092 | 0.305 | 0.131 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2024 | 166546 | 0.009 | 0.103 | 0.333 | 0.145 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2025 | 142751 | 0.008 | 0.088 | 0.304 | 0.129 | 0 | 0 |
| fin_util = fin_balance/fin_limit | 2026 | 115516 | 0.01 | 0.095 | 0.289 | 0.129 | 0 | 0 |
| 券資比 = short_balance/fin_balance | 2019 | 78503 | 0.003 | 0.038 | 0.211 | 0.079 | 0.003 | 0 |
| 券資比 = short_balance/fin_balance | 2020 | 111500 | 0.004 | 0.036 | 0.19 | 0.076 | 0.1 | 0 |
| 券資比 = short_balance/fin_balance | 2021 | 133168 | 0.001 | 0.019 | 0.136 | 0.053 | 0.032 | 0 |
| 券資比 = short_balance/fin_balance | 2022 | 126663 | 0.003 | 0.038 | 0.251 | 0.089 | 0.033 | 0 |
| 券資比 = short_balance/fin_balance | 2023 | 145016 | 0.001 | 0.025 | 0.158 | 0.059 | 0.016 | 0 |
| 券資比 = short_balance/fin_balance | 2024 | 168088 | 0.001 | 0.014 | 0.105 | 0.04 | 0.052 | 0 |
| 券資比 = short_balance/fin_balance | 2025 | 143836 | 0.001 | 0.016 | 0.113 | 0.044 | 0.054 | 0 |
| 券資比 = short_balance/fin_balance | 2026 | 116654 | 0 | 0.006 | 0.045 | 0.018 | 0.007 | 0 |
| Δfin_balance / v_day | 2019 | 79247 | -0.091 | -0.001 | 0.074 | -0.006 |  | 50.963 |
| Δfin_balance / v_day | 2020 | 113407 | -0.087 | -0.002 | 0.065 | -0.008 |  | 51.953 |
| Δfin_balance / v_day | 2021 | 136334 | -0.089 | -0.004 | 0.061 | -0.011 |  | 53.67 |
| Δfin_balance / v_day | 2022 | 128805 | -0.085 | -0.004 | 0.054 | -0.012 |  | 54.387 |
| Δfin_balance / v_day | 2023 | 146552 | -0.084 | -0.002 | 0.062 | -0.009 |  | 52.766 |
| Δfin_balance / v_day | 2024 | 169822 | -0.088 | -0.003 | 0.064 | -0.01 |  | 52.56 |
| Δfin_balance / v_day | 2025 | 145181 | -0.087 | -0.003 | 0.057 | -0.014 |  | 53.701 |
| Δfin_balance / v_day | 2026 | 118281 | -0.082 | -0.003 | 0.054 | -0.011 |  | 52.954 |
| short_sell / v_day | 2019 | 79247 | 0 | 0.004 | 0.034 | 0.013 | 0 | 0 |
| short_sell / v_day | 2020 | 113407 | 0 | 0.003 | 0.024 | 0.009 | 0 | 0 |
| short_sell / v_day | 2021 | 136334 | 0 | 0.002 | 0.017 | 0.007 | 0 | 0 |
| short_sell / v_day | 2022 | 128805 | 0 | 0.004 | 0.032 | 0.012 | 0 | 0 |
| short_sell / v_day | 2023 | 146552 | 0 | 0.002 | 0.016 | 0.007 | 0 | 0 |
| short_sell / v_day | 2024 | 169822 | 0 | 0.001 | 0.013 | 0.005 | 0 | 0 |
| short_sell / v_day | 2025 | 145181 | 0 | 0.001 | 0.014 | 0.006 | 0 | 0 |
| short_sell / v_day | 2026 | 118281 | 0 | 0 | 0.007 | 0.003 | 0 | 0 |
| sbl_sell / v_day | 2019 | 80089 | 0 | 0.006 | 0.081 | 0.027 | 0 | 0 |
| sbl_sell / v_day | 2020 | 114887 | 0 | 0.009 | 0.07 | 0.025 | 0 | 0 |
| sbl_sell / v_day | 2021 | 138714 | 0 | 0.009 | 0.071 | 0.025 | 0 | 0 |
| sbl_sell / v_day | 2022 | 130828 | 0 | 0.013 | 0.096 | 0.034 | 0 | 0 |
| sbl_sell / v_day | 2023 | 148750 | 0 | 0.016 | 0.104 | 0.038 | 0.001 | 0 |
| sbl_sell / v_day | 2024 | 171415 | 0 | 0.019 | 0.117 | 0.043 | 0.004 | 0 |
| sbl_sell / v_day | 2025 | 146065 | 0 | 0.023 | 0.13 | 0.047 | 0 | 0 |
| sbl_sell / v_day | 2026 | 118325 | 0 | 0.024 | 0.136 | 0.049 | 0 | 0 |
| sbl_balance / v20 | 2019 | 80089 | 0.2 | 1.152 | 5.866 | 2.399 | 54.397 | 0 |
| sbl_balance / v20 | 2020 | 114887 | 0.18 | 1 | 4.304 | 1.811 | 49.99 | 0 |
| sbl_balance / v20 | 2021 | 138714 | 0.165 | 1.058 | 4.89 | 1.947 | 51.822 | 0 |
| sbl_balance / v20 | 2022 | 130828 | 0.222 | 1.764 | 7.512 | 2.974 | 65.676 | 0 |
| sbl_balance / v20 | 2023 | 148750 | 0.259 | 1.553 | 6.663 | 2.703 | 63.025 | 0 |
| sbl_balance / v20 | 2024 | 171415 | 0.308 | 1.678 | 7.792 | 3.069 | 65.351 | 0 |
| sbl_balance / v20 | 2025 | 146065 | 0.378 | 2.173 | 8.89 | 3.728 | 72.796 | 0 |
| sbl_balance / v20 | 2026 | 118325 | 0.318 | 1.777 | 8.278 | 3.249 | 65.833 | 0 |
| offset_shares / v_day | 2019 | 79247 | 0 | 0 | 0.004 | 0.002 | 0 | 0 |
| offset_shares / v_day | 2020 | 113407 | 0 | 0 | 0.003 | 0.003 | 0 | 0 |
| offset_shares / v_day | 2021 | 136334 | 0 | 0 | 0.003 | 0.002 | 0 | 0 |
| offset_shares / v_day | 2022 | 128805 | 0 | 0 | 0.002 | 0.002 | 0 | 0 |
| offset_shares / v_day | 2023 | 146552 | 0 | 0 | 0.002 | 0.002 | 0 | 0 |
| offset_shares / v_day | 2024 | 169822 | 0 | 0 | 0.002 | 0.002 | 0 | 0 |
| offset_shares / v_day | 2025 | 145181 | 0 | 0 | 0.002 | 0.002 | 0 | 0 |
| offset_shares / v_day | 2026 | 118281 | 0 | 0 | 0.002 | 0.004 | 0 | 0 |
| short headroom = 1 − short_balance/short_limit | 2019 | 78010 | 0.964 | 0.997 | 1 | 0.986 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2020 | 110514 | 0.967 | 0.998 | 1 | 0.987 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2021 | 131903 | 0.975 | 0.998 | 1 | 0.99 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2022 | 125923 | 0.961 | 0.997 | 1 | 0.986 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2023 | 143674 | 0.976 | 0.998 | 1 | 0.991 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2024 | 166546 | 0.982 | 0.999 | 1 | 0.993 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2025 | 142751 | 0.984 | 0.999 | 1 | 0.993 |  | 0 |
| short headroom = 1 − short_balance/short_limit | 2026 | 115516 | 0.993 | 1 | 1 | 0.997 |  | 0 |

(all share quantities in shares; v_day = 1min-track volume × 1000; ratios that must be ≤ 1: fin_util, sbl_sell / v_day, offset / v_day)

## A4. Continuity

| year | fin | sbl | short |
|---|---|---|---|
| 2019 | 98.105 | 99.341 | 99.231 |
| 2020 | 99.101 | 100 | 99.847 |
| 2021 | 98.618 | 99.747 | 99.63 |
| 2022 | 99.419 | 100 | 99.967 |
| 2023 | 98.968 | 100 | 99.947 |
| 2024 | 99.202 | 100 | 99.926 |
| 2025 | 99.442 | 100 | 99.98 |
| 2026 | 98.737 | 100 | 99.788 |

(t−1 = previous exec-cache day; mismatches = missing days in either source, corporate actions, or the '當日調整' column for SBL)

## A5. Market-level check

| market | year | days | Σ fin_balance(universe) / published | corr(daily) |
|---|---|---|---|---|
| TW | 2019 | 237 | 0.726 | 0.661 |
| TW | 2020 | 245 | 0.705 | 0.986 |
| TW | 2021 | 243 | 0.82 | 0.883 |
| TW | 2022 | 246 | 0.781 | 0.993 |
| TW | 2023 | 239 | 0.69 | 0.952 |
| TW | 2024 | 242 | 0.692 | 0.855 |
| TW | 2025 | 243 | 0.708 | 0.968 |
| TW | 2026 | 162 | 0.723 | 0.762 |
| TWO | 2019 | 237 | 0.782 | 0.939 |
| TWO | 2020 | 245 | 0.8 | 0.998 |
| TWO | 2021 | 243 | 0.827 | 0.994 |
| TWO | 2022 | 246 | 0.837 | 0.995 |
| TWO | 2023 | 239 | 0.827 | 0.998 |
| TWO | 2024 | 242 | 0.822 | 0.941 |
| TWO | 2025 | 243 | 0.818 | 0.993 |
| TWO | 2026 | 162 | 0.838 | 0.986 |

**TPEx published 資使用率 vs fin_balance / fin_limit (universe TWO cells)**: n=657259, |diff| p50=0.005 pp, p99=0.010 pp, share ≤ 0.05 pp = 100.00%

## A6. Cross-checks

**(a) attention clause 12 (借券賣出) rows in universe: 2149 of 2149**

| set | p10 | p25 | p50 | p75 | p90 | mean | n |
|---|---|---|---|---|---|---|---|
| attention #12 rows, sbl_sell/v_day | 0.019 | 0.059 | 0.124 | 0.204 | 0.281 | 0.139 | 2149 |
| universe base, sbl_sell/v_day | 0 | 0 | 0.005 | 0.032 | 0.084 | 0.028 | 2059841 |
| attention #12 rows, sbl_balance/v20 | 1.531 | 2.103 | 2.933 | 4.213 | 6.295 | 3.56 | 2142 |
| universe base, sbl_balance/v20 | 0.144 | 0.596 | 1.744 | 4.188 | 7.894 | 3.118 | 2050658 |

**(b) 停券 mark agreement (cells with both blocks)**: note X 170500 cells, sbl_note X 170380 cells, both 170380 (99.9% of note X)

**(c) 資券互抵 (margin day-trade) / 現股當沖 dt_shares (D2), same day**

| year | cells | p10 | p50 | p90 | mean | offset>0 % |
|---|---|---|---|---|---|---|
| 2019 | 203546 | 0 | 0 | 0.014 | 0.011 | 32.15 |
| 2020 | 224329 | 0 | 0 | 0.011 | 0.007 | 36.92 |
| 2021 | 234952 | 0 | 0 | 0.007 | 0.005 | 37.78 |
| 2022 | 247329 | 0 | 0 | 0.005 | 0.004 | 30.4 |
| 2023 | 246650 | 0 | 0 | 0.004 | 0.003 | 29.04 |
| 2024 | 261186 | 0 | 0 | 0.005 | 0.003 | 32.61 |
| 2025 | 264065 | 0 | 0 | 0.004 | 0.003 | 27.7 |
| 2026 | 175939 | 0 | 0 | 0.004 | 0.002 | 33.63 |

(the two day-trade channels are disjoint by construction; the ratio says how much of the day-trade flow runs on margin)

**(d) borrow-fee (BFIF8U / TPEx) rows in universe: 42779**: with a margin row 98.12%; 停券 (note X) on that day 3.7% vs universe base 8.3%; short headroom p50 0.990 (universe p50 1.000); sbl_next_limit p50 1,685,447 shares
