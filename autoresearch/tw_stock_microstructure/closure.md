# tw_stock_microstructure — closure（2026-09-17 立案、同日本輪 W1–W4 結案；W3 事件執行為 open thread）

> 四項獨立量測 / 設計：W1 個股期可行性清點、W3 制度性自然實驗事件表、W2 台股 Layer 1 特徵地圖、W4 監督式上界。全離線、無 RL、無 GPU；**不重開** tristate 任何臂。規格 [design.md](design.md)（§3 / §4 / §5 逐項凍結後才跑，執行補記在 §9）｜研究樹 [research_tree.md](research_tree.md)｜格子表 [microstructure_results.tsv](microstructure_results.tsv)。
> 繼承 tristate（L-TRI01~09）、operator（L-OP01~07）、strong_move（L-TSM01~16）、board_pool（L-BP01~06）、tw_xsec（L-TWX01~09）。

## 1. 一句話結案

**成本牆 102 bps/日 之下，四個沒量過的格子量完了，沒有一個打開新井**：個股期不是負漂移名字的載體（掛牌跟市值走、漂移愈負愈沒期貨）；Layer 1 地圖證實台股橫斷面的可學結構就是一組「波動／散戶」特徵的**鏡像**（日內 −0.13、隔夜 +0.14、合成 ≈ 0）；監督式上界在日內腿比隨機更差（買最高波動）、在隔夜腿可學但變現等於 L-TWX01 已量過的那格。**淨資產**：`futures.*` 資料層 + cron、面板版 Layer 1 工具、W4 兩腿儀器、11 條四項齊備的制度事件設計（其中 E05 處置分盤是 L-TRI01 機制的直接檢定，未跑）。

## 2. 死因表

| 項 | 問的問題 | 凍結判準 | 結果 |
|---|---|---|---|
| **W001** 個股期清點 | 高漂移名字有沒有合約、有沒有量？ | 任一年 mean N(t) < 20 檔/日 → 關閉 | ✗ **GateFail**：6.3 / 10.4 / 9.0 / 6.7 / 6.6 / 8.8 / 8.8 / 17.5（8/8 年）；D1 有合約 2.5–20% vs D10 48–84%；市場本身在長大（有合約 201→272） |
| **W003** 制度事件表 | 哪些制度變更可做自然實驗？ | 四項齊備才登記；不產讀數 | ✓ **Keep**：11 條（E01–E11）；優先 E05 > E11 / E08 / E09；E01 與 E11a、COVID 混淆；E07 名單 `needs_data`；E08 不能用 `fac`（§9 補記） |
| **W002** Layer 1 地圖 | 哪些特徵在哪個 horizon / regime 有 IC？ | strong_test = \|IC\| ≥ 0.02 ∧ 四折同號 ∧ q < 0.05 | ✓ **Keep**（候選清單）：267 格、strong_test 107（P-W2-05 ≤ 15 未命中）；鏡像結構；動能在衛生池為弱反轉；新聞／美股／OI no_power；7 格進場視窗機械項、2 個不可成交旗標剔除 |
| **W004** 監督式上界 | 台股這批資料有沒有可學的東西？ | precision 先過 junk p95；econ 上界 > 零參數規則 | ◐ **日內腿 GateFail**（precision 3.4× 過、net −91.5 < 隨機 −59.8）；**隔夜腿過門檻**（4.2×、net@58.5 +6.3 / Q1 +3.3 > 隨機 −28.6）但帶滑價 4/4 負、逐年 2/4 負、對 0050 24h 2/4 → L-TWX01 同格子、無新井 |

## 3. 關鍵讀數（全部 exploratory；DEV 與 2025-01..2026-08-06 皆已花）

| 項 | 讀數 | 報告 |
|---|---|---|
| W001 | 有合約 201→272、≥100 口 110→205；W3 ∩ liq 11–24 檔；N/day 年均 6.3–17.5；收盤最後報價價差 p50 40–55 bps、基差 p50 0 ~ +32（p10/p90 ±45–130）、期貨量 ≈ 現貨 1/6–1/10 | [W001](reports/w001_futures_census.md) |
| W003 | 11 條事件的 (a) 官方日 (b) 腿 (c) 機制 (d) null；優先序與混淆註記 | [W003](reports/w003_event_table.md) |
| W002 | amp30 / dt_share / vol20 / fin_util / rs：intra −0.11 ~ −0.14、over +0.12 ~ +0.15、h24 −0.03；has_fut +0.09 / −0.09；ret20/60 → h5/h20 −0.02 ~ −0.03；target sanity −27.5 / +34.1 = tristate | [W002](reports/w002_tw_layer1.md)、[feature_diag/tw_stock](../feature_diag/tw_stock/feature_diag_report.md) |
| W004 | 日內：prec 0.076 vs junk 0.029、net −124.7 / −101.5 / −81.6 / −80.9 vs 隨機 −76.4 / −57.7 / −57.5 / −61.8、picks vol20 rank 0.86；隔夜：prec 0.093、gross +65.8 vs 池 +30.6、net@58.5 +31.3 / −14.8 / +3.3 / +9.4、@38.0 中位 +26.9、帶滑價 −35 ~ −71、0050 24h +3.3 / −11.2 / +6.4 / +6.7 | [W004](reports/w004_supervised_bound.md) |

## 4. 預註冊記分

W1：P-W1-01 命中、02 命中、03 **反向**、04 部分。W2：P-W2-01 命中（幅度超）、02 命中、03 **反向**、04 部分、05 **未命中**。W4：P-W4-01 命中、02 **未命中**（比隨機更差）、03 部分、04 命中、05 部分。三個反向／未命中都有結構意義：掛牌覆蓋率與漂移反向（市值不是振幅）、衛生池動能是反轉、日內尾部分類器退化成買最高波動。

## 5. 新增 Lesson → baseline.md §C

L-MIC01（個股期不是負漂移名字的載體）、L-MIC02（台股橫斷面 IC 的鏡像結構 + 方法：橫斷面 IC 門檻、進場視窗機械項、鎖停旗標不是資訊）、L-MIC03（一日腿監督式上界：日內比隨機更差、隔夜 = L-TWX01 第三次重現）。§B 兩列（個股期載體、日內腿監督式）；§D #50。

## 6. Open threads（本輪不開）

- **W3 事件執行**（design §4 已凍結）：E05 處置股分盤撮合（3,700+ 段、同名假段 + 同日注意未處置對照）是 L-TRI01「負漂移 = 當沖供給」機制的直接檢定，最值得跑；其次 E11（3.5% 門檻 RD）、E08（需先重建除權息日：`fac` 不含除息）、E09（月營收公告日重建）。執行時每事件一列 TSV、一份 report，抄凍結段。
- **隔夜 selector 前向**：W4 隔夜腿（GBDT）與 T001 gainer-1300 都落在「38.0 檔 + 零滑價假設下為正」的同一格子；乾淨證據只有前向紀錄（F001 未啟動，前置爬蟲未做）。
- **`futures.*` 用途**：任何以「有股期的大市值名字」為對象的研究（TX 成分、W3 E06 結算日）可直接用；W2 已證 `has_fut` 是鏡像結構的反面、不是新資訊。
- **不重開**：個股期覆蓋率（除非研究對象改為大市值名字）、日內腿監督式、W2 特徵集擴充（分鐘網格特徵需全池 cache，本輪未建）。

## 7. 工具與快取

| 檔 | 用途 | 產出 |
|---|---|---|
| NetGetStocks `stock_crawler/taifex_futures.py` + `backfill_futures.py` | TAIFEX 逐日行情／契約／保證金；cron 23:20 | `futures.daily`（3.54M 列）/ `stock_contracts`（351）/ `margin_snapshot` |
| `tools/tw_futures/census.py` | W1 覆蓋率／流動性清點 | `reports/w001_census*.{md,tsv}` |
| `tools/feature_diagnostics/tw_layer1.py` | W2 面板版 IC / IR / MI × horizon × regime | `autoresearch/feature_diag/tw_stock/{feature_diag_report.md, ic_map.tsv, regime_ic.tsv, strong_test.tsv, daily_ic.pkl}` |
| `tools/tw_microstructure/w4_supervised_bound.py` | W4 兩腿尾部分類器 + 全套對照 | `reports/w004_supervised_bound{_tables.md,.tsv}` |

## 8. 誠實邊界

- 兩個歷史面皆已花；W2 特徵在整個 DEV 上選、W4 讀 inner-val（DEV 內）；沒有乾淨面被消耗、也沒有乾淨證據。
- W1 的 `W3_y` 是 in-sample 排序（只用於覆蓋率）；價差是 13:45 最後報價，非日內實測。
- W2 / W4 跨日目標用 1min 軌，除權息機械跳空未剔除；MI 未扣偏差；逐日 IC t 統計未做日間自相關校正。
- W4 滑價是模型（窗內 sd/mean）；k=10 固定、k=5 更好的形狀未預註冊、不採。
- 影片／非官方法規數字一律 `needs_regulatory_check`（期交稅率）、`needs_verification`（E03 展延日、E07 名單、E11 b/c 起訖、E08 除權息表）。
