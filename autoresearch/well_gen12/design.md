# Design — well_gen12（新 observation 模態 gate；C1–C5 同框單一預登記）

> **預登記凍結（2026-09-08；用戶裁決：C1–C5 同框、免費模態優先、需 API key 亦可）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10；W1 段 ts + 24h ≤ 2024-12-11）。
> 背景：北極星生成清單 (a)–(d) 全測畢（L-WG7-01 / L-WG8-01 / L-WG9-01 / L-WG10-01 / L-WG11-01），價格內模態窮盡；依 `_common.md` §★ 協定注入新 observation 模態，候選須先過離線 gate。盤點見 `autoresearch/observation_modality_inventory.md`。
> 打破的共同假設：「observation = 價格路徑及其衍生量」→ 觀測改為**價格外**模態：選擇權隱含波動（C1）、受監管期貨持倉（C2）、穩定幣供給（C3）、鏈上活動（C4）、永續強平 / 簿深（C5）。

## 模態與特徵（每模態預先指定，禁止事後增列）
| # | 模態 | 來源 | 對齊 / PIT 規則 | 特徵（≤ 6） |
|---|---|---|---|---|
| C1 | Deribit DVOL（BTC、ETH） | `public/get_volatility_index_data`（resolution 3600 分段抓；12h/1d 備援） | 取決策時刻 ts+4h 前最後一個已收盤 DVOL 值 | dvol_level（/ 250 日 rolling z）、dvol_chg_24h、dvol_chg_168h、**ivrv = log(DVOL/√365 ÷ RV_24bar·√6)**（IV−RV 溢價）、dvol_eth_btc_ratio、dvol_term（若 API 提供多 tenor，否則省略） |
| C2 | CFTC COT（CME Bitcoin + Micro Bitcoin，TFF 報表） | `cftc.gov/dea/newcot/FinFutWk.txt` + `files/dea/history/fut_fin_txt_{YYYY}.zip` | 持倉日週二、**公佈日週五 20:30 UTC 起才可用**（以公佈日對齊，ffill 至下次公佈） | lev_net（leveraged funds 淨 / OI）、am_net（asset manager 淨 / OI）、dealer_net、lev_net_chg_4w、oi_chg_4w、crowd_z（lev_net 52 週 z） |
| C3 | 穩定幣供給 | DefiLlama `stablecoincharts/all`（總量）+ `stablecoin/{id}`（USDT、USDC） | 日線 D 值於 D+1 00:00 UTC 後可用（shift 1 日） | supply_chg_7d、supply_chg_30d、supply_z_90d、usdt_share_chg_30d、supply_accel（7d − 30d） |
| C4 | 鏈上活動 | blockchain.info charts（n-unique-addresses、hash-rate、estimated-transaction-volume-usd、mempool-size 15m、transaction-fees-usd） | 日線 shift 1 日；mempool 取決策時刻前最後值 | addr_z_90d、txvol_usd_z_90d、hashrate_chg_30d、fees_z_90d、mempool_z_30d（15m 對齊）、nvt_proxy = mcap 代理（price × supply 估）/ txvol（若 supply 可得，否則省略） |
| C5 | Binance USDT-M Vision 補充檔 | `data.binance.vision/data/futures/um/daily/{liquidationSnapshot,bookDepth}/{SYM}/`（DNS 污染以 `--resolve` 繞過；P0 先列目錄確認起始日與路徑） | 逐筆 / 1m 聚合到 4h bar，取 ts 前已收盤 bar | liq_notional_24h/σ、liq_long_share_24h、liq_burst_z（4h 強平 / 168h 均值）、depth_imb_5（買賣 5 檔比）、depth_total_z、spread_z |

U9 對齊：C1 只有 BTC/ETH → 其他幣用 BTC 值（記錄為 market-level 特徵）；C2–C4 為 market-level（BTC）；C5 逐幣（缺者用 BTC 並記錄）。所有特徵於 W1 段決策時刻對齊，NaN 列於讀出時 label 設 −1；每模態 P0 報覆蓋率與陳舊度分佈。

## Gate（P1，主判定）
- 母體 = W1 dev 段表（wg8 `load_segments`），折 = wg8 `seg_folds`（valid 2021-01-01 / 2022-04-26 / 2023-08-19）；讀出器 = wg8 HGB + temperature 校準；label-roll null 20。
- 基線觀測 K1 = wg2 五段特徵 + 14 日線 + vol_size（wg8 定義）。臂：K1 / K1+Cx（每模態一臂）/ K1+all。
- Label（預登記三類）：**vs5**（wg7 vol 狀態，段對映同 wg7 P2）、**y_net**（wg8 段 maker+funding 淨損益符號；價格內不可學 → 任何 > 0.05 邊際即真新資訊）、**cs24**（wg10 橫斷面超額符號）。
- 判定：邊際 Δ = MI(K1+Cx) − MI(K1)；**報讀 ≥ +0.005 nats 且 > label-roll null p95 於 ≥ 2 折**；**立案 ≥ +0.01 且 3/3 折**（本井以 MI-LB 讀出器為準，L-MG01 的 KSG 三級門檻 0.05/0.1/0.3 為 1MIN 尺度，段級樣本 ~13k 以 +0.005 / +0.01 對應）。主判定只認 y_net 與 cs24（vs5 於 W1 已證不可變現，只報）。同構 null 另加：模態序列各幣內循環平移 30–90 段（低頻模態廣播膨脹防線，L-MG01）。
- 控制：P1_flat；P3 植入 = 把已知函數 f(Cx) + 噪音寫進 label（K1+Cx 必解、K1 不可解）。

## 經濟層（P2，僅過立案線的模態）
W1v2_full 之上 sizing f(P) / 棄權 τ_q（校準切片）；null 對含既有濾網的參照構造（分組內置換 + 模態序列平移），ex-2021 專屬 null，四檢查、曝險 ≥ 0.35、逐幣 ≥ 6/9、參數鄰域平滑（L-WG11-01）；MSP 帶。

## 預測（凍結）
- **P-1** C1 DVOL 對 vs5 邊際 ≥ +0.01（IV 是 vol 狀態的外部觀測）；對 y_net / cs24 < +0.005。
- **P-2** C2 COT、C3 穩定幣、C4 鏈上（日 / 週頻 market-level）三者對三 label 皆 < +0.005（廣播膨脹經同構 null 後歸零）。
- **P-3** C5 強平對 y_net 可能 ≥ +0.005（強平串聯改變段內路徑）但 < +0.01；bookDepth 對 cs24 < +0.005。
- **P-4** K1+all ≤ max 單模態 + 0.002（模態間無互補）。
- **P-5** 出水條件：任一模態於 y_net 或 cs24 過立案線 **且** P2 於 W1v2_full 過 gate → 新井（首個價格外模態）。

## STOP
P0 抓取 + PIT / 覆蓋審計（每模態：歷史起訖、公佈 lag、覆蓋率、陳舊度、與價格特徵相關）→ P1 gate（5 模態 × 3 label × 3 折 + 控制 + 同構 null）→ P2（僅過立案線）→ 每 Phase report 後 STOP。取得失敗的模態記錄為「不可得」不補替代。工具 `tools/well_gen/wg12_*.py`（import wg8/wg9/wg10 common）；資料 `Datas/external/wg12/`；`/worktree` 執行；合併需裁決。
