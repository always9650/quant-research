# D004 — Phase 0 D4a–d：重大訊息 / 月營收 / 鉅亨新聞 / 美股前夜接線（NetGetStocks `theme.*` + `Datas/tw_us_prevnight.pkl`，2026-09-16）

> 分支：NetGetStocks `worktree/tw-theme-crawler`（440f4de → 3fbfd29，base `stock_us`）＋ RLHF_Quant `worktree/tw-tristate-phase0-d4`（`tools/tw_tristate/d004_theme.py`）。
> 定位：資料層驗證，不是實驗；**無任何歷史面讀數宣稱**。design §2.2 D4 = 題材面事件標籤（P-TS-11 預註冊「題材熱度增量 ≈ 0」的資料前置）。股期 D5 不做（裁決 6）。

## 0. 結論（TL;DR）

| 項 | 結果 |
|---|---|
| D4a 重大訊息 | **回補管道 = MOPS 新版 API `POST /mops/api/t05st02`**（body `year/month/day/TYPEK`；一個日曆日一個請求、一次回 sii/otc/rotc/pub 四市場，由 detail params 的 `marketKind` 區分；含 `serialNumber`），2018-11-01 可回；舊版 `/mops/web/ajax_*` 對非瀏覽器回「安全性考量」擋頁。**週日／假日也有發言**，故依日曆日掃描（2,877 日、0 失敗；「查無相符資料」= 零則日）。openapi `t187ap04_L` / `mopsfin_t187ap04_O` 只有當日快照，每日 cron 用來補 `clause`（符合條款）/ `fact_date` / `detail`（09-15 補 158/160）；**歷史列無條款**（要補需逐則 `t05st02_detail`，約 50 萬請求，未做） |
| D4b 月營收 | mopsov 靜態頁 `/nas/t21/{sii,otc}/t21sc03_{ROC}_{M}_0.html`（big5、每產業一表）2018-11 起 94 個月 × 2 市場 = 188 頁、164,820 列；openapi `t187ap05_L/_O` 當月快照補 `published_date`（出表日期）與產業別。內部一致性 `rev_prev(t) == rev(t−1 月)` **99,929 / 99,933**。**逐家實際公告日不在表內**：以 MOPS 主旨含「營收」的 2,496 則重建日分佈——第 10 日累計 **66%**、第 11 日 71%、第 15 日 82%，故「次月 11 日可用」是保守但不完整的假設（有 29% 在 11 日後才公告，多為海外／KY／合併報表） |
| D4c 鉅亨新聞 | `api.cnyes.com/media/api/v1/newslist/category/tw_stock` 依台北日曆日翻頁（`per_page` 上限 30），2019-01-01 起 2,816 日、**161,209 則、0 失敗**；`market` 陣列給個股標籤：76.4% 的文章有標籤、437,931 個 (文章, 代號)、3,348 個代號。發布時段：09:00 前 10.3%、09–13 22.8%、13–14 5.0%、14 點後 61.8% |
| D4d 美股前夜 | `tw_industry.us_map`（半導體→SOXX、電子／蘋概→AAPL、其餘→SPY）+ `us_probe.us_aligned(lag=1)` 接成 (date × sym) 面板 `Datas/tw_us_prevnight.pkl`：universe 覆蓋 **100%**、美股交易日 **100% 早於台股日**（間隔 p50 1 日、p90 3 日）；分組 elec 506 / other 500 / semi 154 / fin 29；三序列日相關 SOXX–SPY 0.81、AAPL–SPY 0.75、SOXX–AAPL 0.60。Alpaca cache 到 2026-09-01 |
| 覆蓋 | universe (t, sym) 當日有重大訊息 7.7–10.8%（aprime 9.0–12.1%）；**其中 09:00 前只有 0.2–0.4%、09:00–13:30 只有 0.4–1.1%、13:30 後 6.9–11.5%** → 重大訊息幾乎全是盤後事件，只能進 t+1。cnyes 標籤日 8.8–11.1%（aprime 12.5–25.0%，2019 最高），09:00 前有標籤 0.7–3.1%（aprime 1.2–6.7%）。月營收覆蓋 universe 名字 94–99% |
| 時序 | 重大訊息發言時段：13:30–17:30 **62.7%**、17:30–24 30.4%、09–13:30 4.4%、09:00 前 2.5%。cnyes 是**唯一能截到盤中的新聞源**（09:00 前 10%、13:00 前累計 33%） |
| 交叉檢查 | (a) 注意日當天有重大訊息 16.6%、處置公告日 20.0% vs 基準 8.8%（處置公告本身多伴隨公司說明）；(b) 重大訊息日有 cnyes 標籤 20.5% vs 基準 9.8%，反向 18.5% vs 8.8%——兩源相關但不重疊；(c) **成交值榜前 100 的名字當日 51.1% 有 cnyes 標籤** vs 基準 9.8%，有重大訊息只 15.9% vs 8.8% → 媒體熱度緊跟成交值，重大訊息不跟 |
| 決策 | **Keep**：D4 四項落地。P-TS-11 的題材熱度變數可定義為 `cnyes 標籤數(t−1 或 ≤09:00/≤13:00 截止)` 的 z-score、`重大訊息(t−1)` 事件旗標（條款只在前向可用）、`營收 yoy(最近可用月，保守 11 日)`、`美股前夜(對應序列)`。**不做任何報酬量測** |

## 1. 來源與 schema

| 表 | 來源 | 粒度 | 主鍵 | 重點欄 |
|---|---|---|---|---|
| `theme.material_news` | MOPS t05st02（日曆日）+ openapi 快照補三欄 | 一列一則發言 | (symbol, announce_date, serial) | `announce_time`、`market`（TW/TWO/ROTC/PUB）、`subject`、`clause` / `fact_date` / `detail`（cron 起才有） |
| `theme.monthly_revenue` | mopsov 逐月頁 + openapi 當月快照 | 一列一 (資料年月, symbol) | (year_month, symbol) | `rev / rev_prev / rev_ly / mom_pct / yoy_pct / cum_*`（千元、%）、`published_date`（快照才有）、`industry` |
| `theme.news` / `theme.news_symbol` | cnyes newslist | 一則一列 / (news_id, code) | news_id / (news_id, code) | `publish_at`（TIMESTAMPTZ，UTC）、`title / summary / category / source / keywords`；code 為純代號、不分市場 |
| `theme.fetch_log` | — | (source, key) | | 三源續跑進度 |
| `Datas/tw_us_prevnight.pkl` | `us_daily.pkl`（Alpaca）× `tw_industry.pkl` | dict：`prevnight`（date × sym）、`map` | | 前一美股交易日對應序列報酬 |

crontab 每日 23:10 台北：`backfill_theme.py --source all --recent-days 10`（MOPS 最近 10 日缺漏、openapi 補條款、當月營收快照、cnyes 缺漏日；**需合併進 `stock_us` 才生效**）。

## 2. 驗證方法

`tools/tw_tristate/d004_theme.py`：universe / aprime / exec cache 同 D1–D3；重大訊息依 `announce_time` 切三個決策時段；cnyes 依 `publish_at` 轉台北時間切日與時段；月營收公告日以 MOPS 主旨含「營收」且不含「自結／盈餘」者重建；交叉檢查用 `flags.attention`、`flags.disposal`、`rank.snapshots_twse(turnoverK)`；D4d 用既有 `us_map` + `us_aligned(lag_sessions=1)`，無前視由 searchsorted 保證。

## 3. 讀數

見附錄 §A1–A6。補充：

- 重大訊息量逐年 63k（2019）→ 82k（2025），名字數 2,281 → 2,551（含興櫃／公開發行）；ROTC / PUB 列本 campaign 不用但已入庫（興櫃 = D2 發現的 1min 單位問題名字的來源）。
- cnyes 標籤覆蓋 aprime 從 2019 的 25.0% 降到 2023 的 13.7%：鉅亨對中小型股的逐檔報導在減少，題材熱度 z-score 要按年正規化。
- 月營收 yoy 中位：2021 +18.2、2023 −6.3、2026 前 8 月 +12.4，與景氣一致；`rev NaN` 0%。

## 4. 交叉檢查判讀

| # | 檢查 | 讀數 | 判讀 |
|---|---|---|---|
| (a) | 營收 `rev_prev(t) = rev(t−1)` | 100.00% | mopsov 逐月頁解析無錯位 |
| (b) | 營收公告日分佈 | 第 10 日累計 66% | 「11 日可用」保守；29% 更晚 |
| (c) | 注意／處置日 ↔ 重大訊息 | 16.6% / 20.0% vs 8.8% | 事件面與監理面同向 |
| (d) | 成交值榜 ↔ cnyes 標籤 | 51.1% vs 9.8% | 媒體熱度是成交值的函數（P-B 定義的盤後版對照） |
| (e) | 美股前夜面板 | 100% 早於台股日 | 無前視 |

## 5. 對 design 的影響與時序注意（不改 §3–§5；補記於 §9）

1. **重大訊息**幾乎全在盤後（13:30 後 93%）→ 只做 t+1 事件旗標；`clause` 歷史缺、前向才有，P-TS-11 的條款分類只能在前向 F 使用。
2. **cnyes** 是唯一可截到盤中的源：當沖用 ≤ 09:00、隔日沖用 ≤ 13:00 的標籤數，基準以按年橫斷面 z-score。
3. **月營收**：回測可用日 = 次月 11 日（保守）；或以 MOPS「營收」主旨的實際公告日逐家對齊（66% 在 10 日前）。
4. **美股前夜**：`tw_us_prevnight.pkl` 直接進 A1 的 P-A 族群池與 M0 分層；映射是類別式、不估 beta（tw_xsec §6.5 C 的教訓沿用）。
5. 題材熱度變數不新增預註冊臂（維持 A1–A4），只作 P-TS-11 的量測與池臂條件。

## 6. 誠實邊界

- 歷史重大訊息無「符合條款」；主旨為自由文字，分類需另建關鍵字規則（本輪未做）。
- cnyes 為非官方端點，可能變動；標籤由編輯給定，非全文抽取；分類「台股盤勢／專家觀點」含大量非個股文章。
- 月營收公告日只能從 MOPS 主旨重建，n=2,496 為子集（多數公司不另發重大訊息）。
- 美股 Alpaca 免費層拿不到最近日，前向 F 需改為每日抓前一日；`APPLE_CHAIN` 為事後名單（tw_industry 已註記）。
- exec cache 止於 2026-09-03，覆蓋率表只算到該日。

## 7. 執行紀錄

- 端點探測（curl）：openapi 四端點、MOPS 舊版 ajax（擋）、MOPS 新版 API（TYPEK 參數不分市場、`marketKind` 在 detail params）、mopsov 108_1 / 115_7、cnyes 2019-01-02 與 2022-06-01 視窗、分頁上限 30。
- 回補：三個主機平行三個程序——MOPS 2,877 日（1.5 s，約 1.4 小時）、cnyes 2,816 日（每頁 0.5 s，約 1.9 小時）、月營收 188 頁（數分鐘）；0 失敗。
- 修正兩次：openapi 7 位民國日期（`1150915`）解析；MOPS「查無相符資料」視為零則日。
- 驗證工具一次約 4 分鐘。

---

# 附錄：工具輸出（`tools/tw_tristate/d004_theme.py`）



> Source: NetGetStocks `theme.*` (`stock_crawler/twse_theme.py`, `backfill_theme.py`); universe = exec-cache columns; aprime = `pool_mask(p, ex, 'aprime')`; exec cache 2019-01-02..2026-09-03; material news 2019-01-01..2026-09-16; cnyes 2019-01-01..2026-09-16.


## A1. Inventory

| table | market | rows | first | last | days | clause % |
|---|---|---|---|---|---|---|
| theme.material_news | PUB | 34620 | 2019-01-02 | 2026-09-15 | 2244 | 0 |
| theme.material_news | ROTC | 36026 | 2019-01-02 | 2026-09-16 | 2336 | 0 |
| theme.material_news | TW | 305169 | 2019-01-01 | 2026-09-16 | 2753 | 0.03 |
| theme.material_news | TWO | 192388 | 2019-01-01 | 2026-09-16 | 2730 | 0.03 |
| theme.monthly_revenue | TW | 87023 | 201901 | 202608 | 92 | 1.24 |
| theme.monthly_revenue | TWO | 74534 | 201901 | 202608 | 92 | 1.2 |
| theme.news | - | 161209 | 2019-01-01 | 2026-09-16 | 2814 | 76.38 |

(clause % column = clause fill for material_news, published_date fill for revenue, share of articles with ≥1 stock tag for news)

**clause mix (openapi-enriched rows only)**

| clause | n |
|---|---|
| 第20款 | 30 |
| 第12款 | 28 |
| 第53款 | 15 |
| 第11款 | 15 |
| 第51款 | 12 |
| 第8款 | 10 |
| 第14款 | 9 |
| 第6款 | 6 |
| 第22款 | 5 |
| 第18款 | 4 |
| 第35款 | 4 |
| 第36款 | 4 |

**cnyes category mix**

| category | n |
|---|---|
| 台股新聞 | 119844 |
| 台股 | 13867 |
| 台股盤勢 | 11516 |
| 專家觀點 | 8090 |
| 台灣政經 | 6138 |
| ETF | 1707 |
| 投資工具 | 46 |
| 台灣房市 | 1 |

## A2. Coverage of (t, sym) cells

| set | year | cells | news any % | news ≤09:00 % | news 09–13:30 % | news >13:30 % | cnyes tag % | cnyes tag ≤09:00 % |
|---|---|---|---|---|---|---|---|---|
| universe(1min bars) | 2019 | 260006 | 7.81 | 0.27 | 0.76 | 6.88 | 11.11 | 1.9 |
| universe(1min bars) | 2020 | 273531 | 8.42 | 0.26 | 0.68 | 7.56 | 9.52 | 3.11 |
| universe(1min bars) | 2021 | 276848 | 9.23 | 0.37 | 0.73 | 8.25 | 10.44 | 2.99 |
| universe(1min bars) | 2022 | 284674 | 8.11 | 0.28 | 0.47 | 7.44 | 8.76 | 0.76 |
| universe(1min bars) | 2023 | 280601 | 7.66 | 0.21 | 0.36 | 7.17 | 8.79 | 0.74 |
| universe(1min bars) | 2024 | 286338 | 9.1 | 0.23 | 0.45 | 8.5 | 9.92 | 1.6 |
| universe(1min bars) | 2025 | 288303 | 9.67 | 0.21 | 0.42 | 9.12 | 9.71 | 1.32 |
| universe(1min bars) | 2026 | 191894 | 10.83 | 0.3 | 0.43 | 10.19 | 9.93 | 1.19 |
| aprime | 2019 | 82002 | 10.71 | 0.27 | 1.12 | 9.48 | 24.97 | 4.57 |
| aprime | 2020 | 117605 | 10.25 | 0.27 | 0.77 | 9.32 | 18.12 | 6.67 |
| aprime | 2021 | 142519 | 10.85 | 0.44 | 0.81 | 9.75 | 16.37 | 4.94 |
| aprime | 2022 | 133554 | 9.63 | 0.22 | 0.53 | 8.97 | 15.87 | 1.48 |
| aprime | 2023 | 150783 | 9.04 | 0.21 | 0.42 | 8.49 | 13.71 | 1.24 |
| aprime | 2024 | 172997 | 10.49 | 0.26 | 0.51 | 9.83 | 13.32 | 2.37 |
| aprime | 2025 | 147507 | 10.98 | 0.24 | 0.51 | 10.34 | 14.16 | 1.98 |
| aprime | 2026 | 118661 | 12.12 | 0.28 | 0.45 | 11.48 | 12.47 | 1.61 |

(cells = (t, sym) with a 1min bar; news slots by announce_time Taipei)

**revenue name coverage**

| year | universe_alive | with revenue rows | months | rows |
|---|---|---|---|---|
| 2019 | 1116 | 1055 | 12 | 19751 |
| 2020 | 1132 | 1070 | 12 | 20058 |
| 2021 | 1154 | 1088 | 12 | 20428 |
| 2022 | 1171 | 1105 | 12 | 20905 |
| 2023 | 1181 | 1113 | 12 | 21422 |
| 2024 | 1187 | 1116 | 12 | 21857 |
| 2025 | 1189 | 1116 | 12 | 22192 |
| 2026 | 1186 | 1178 | 8 | 14944 |

## A3. Timing

| announce slot (Taipei) | % of material news |
|---|---|
| 00–07 | 0.45 |
| 07–09 | 2.06 |
| 09–13:30 | 4.43 |
| 13:30–17:30 | 62.67 |
| 17:30–24 | 30.4 |

per year (counts):

| year | 00–07 | 07–09 | 09–13:30 | 13:30–17:30 | 17:30–24 |
|---|---|---|---|---|---|
| 2019 | 176 | 910 | 2550 | 19850 | 12573 |
| 2020 | 209 | 783 | 2248 | 22542 | 13104 |
| 2021 | 244 | 1170 | 2417 | 26625 | 13863 |
| 2022 | 176 | 907 | 1682 | 25709 | 12482 |
| 2023 | 136 | 743 | 1320 | 25696 | 11571 |
| 2024 | 180 | 813 | 1721 | 29502 | 12322 |
| 2025 | 197 | 714 | 1542 | 31725 | 13227 |
| 2026 | 154 | 767 | 1135 | 25092 | 11137 |

| cnyes publish hour (Taipei) | % of articles |
|---|---|
| 00–07 | 1.44 |
| 07–09 | 8.9 |
| 09–13 | 22.79 |
| 13–14 | 5.02 |
| 14–18 | 33.2 |
| 18–24 | 28.64 |

(decision slots: 09:00 day-trade uses ≤ 09:00 items; 13:00 overnight uses ≤ 13:00; everything later is t+1)

## A4. Monthly revenue

| year | rows | names | yoy p10 | yoy p50 | yoy p90 | mom p10 | mom p50 | mom p90 | rev NaN % |
|---|---|---|---|---|---|---|---|---|---|
| 2019 | 12782 | 1071 | -33.4 | -1.1 | 39 | -25.5 | 0.8 | 34.2 | 0 |
| 2020 | 12916 | 1082 | -36.7 | 1.2 | 50.8 | -26.4 | 1.5 | 36.3 | 0 |
| 2021 | 13050 | 1095 | -23.5 | 18.2 | 85.5 | -23.6 | 1 | 35 | 0 |
| 2022 | 13245 | 1111 | -37.7 | 3.9 | 55.8 | -26.4 | -0.9 | 33.5 | 0 |
| 2023 | 13349 | 1115 | -42.9 | -6.3 | 44.5 | -24.8 | 0.3 | 31.4 | 0 |
| 2024 | 13389 | 1116 | -28.5 | 6.5 | 60.7 | -24.2 | 1 | 34 | 0 |
| 2025 | 13392 | 1116 | -28.3 | 3.1 | 53.8 | -22.3 | 0.6 | 29.3 | 0 |
| 2026 | 8990 | 1178 | -24.1 | 12.4 | 83.8 | -27.5 | 1.5 | 38.9 | 0 |

**internal consistency: rev_prev(t) == rev(t−1 month)**: 99929/99933 consecutive pairs (100.00%)

**actual monthly-revenue announcement day-of-month (material_news subjects containing 營收, n=2496)**

| day | % of 營收 announcements | cumulative % |
|---|---|---|
| 1 | 2.6 | 2.6 |
| 2 | 1.4 | 4 |
| 3 | 3.6 | 7.6 |
| 4 | 2.2 | 9.8 |
| 5 | 5.2 | 15 |
| 6 | 5.6 | 20.6 |
| 7 | 6.2 | 26.8 |
| 8 | 10.1 | 36.9 |
| 9 | 12.3 | 49.2 |
| 10 | 16.8 | 66 |
| 11 | 5.1 | 71.1 |
| 12 | 3.2 | 74.3 |
| 13 | 2.6 | 76.9 |
| 14 | 2.8 | 79.7 |
| 15 | 2.2 | 81.9 |

(the conservative availability date is the 11th; the table says how much is already public earlier)

## A5. Cross-checks

**(a) material news on the same day as an attention day / a disposal announcement (universe cells)**: attention days with news 16.6% (n=38456), disposal announce days with news 20.0% (n=2115), base rate 8.8%

**(b) cnyes-tagged day ↔ material-news day (same name)**: news days with a cnyes tag 20.5% (cnyes base 9.8%); cnyes-tag days with material news 18.5% (news base 8.8%)

**(c) turnoverK top-100 day (rank.snapshots_twse) ↔ cnyes tag the same day**: 51.1% of top-100 cells tagged vs base 9.8%; with material news 15.9% vs base 8.8%

## A6. US previous-night wiring (D4d)

| metric | value |
|---|---|
| panel cells with a value | 2142195 |
| share of universe cells covered % | 100 |
| US session date < TW date (%) | 100 |
| days between US session and TW date p50 / p90 | 1 / 3 |
| US cache range | 2018-12-03..2026-09-01 |

**mapped groups (universe)**

| group | names |
|---|---|
| elec | 506 |
| other | 500 |
| semi | 154 |
| fin | 29 |

**daily correlation of the three mapped series**

| sym | SOXX | AAPL | SPY |
|---|---|---|---|
| SOXX | 1 | 0.6 | 0.808 |
| AAPL | 0.6 | 1 | 0.75 |
| SPY | 0.808 | 0.75 | 1 |

Saved: `Datas/tw_us_prevnight.pkl` (prevnight panel date × sym, and the map)
