# 新 observation 模態盤點（2026-09-07；用戶裁決「議新 observation 模態、不開新井」後的候選清單，待裁決）

> 背景：北極星 09-05 生成清單 (a)–(d) 全部測畢（L-WG7-01 / L-WG8-01 / L-WG9-01 / L-WG10-01 / L-WG11-01），價格內（OHLCV + funding）模態於 crypto 4h / 日線窮盡。依 `_common.md` §★ 末段協定：回報「當前模態已窮盡」並議注入新 observation 模態，**候選須先過離線 oracle-MI gate**（`tools/feature_diagnostics/modality_gate_probe.py` 範本：joint ΔMI + 同構 shuffle-null，三級門檻 0.05 報讀 / 0.1 立案 / 0.3 重建；L-MG01 方法論：低頻模態必配 joint + null，不看單獨 MI）。
> 本文件只盤點可得性、PIT、歷史深度、機制假設與預期；不含任何讀數、零 frozen 讀取。網路可得性於 2026-09-07 以 curl 實測。

## 0. 已測且死的模態（不重測）
| 模態 | 結論 | 來源 |
|---|---|---|
| Open Interest + 多空比（Binance metrics 5m） | 1MIN 方向 ΔMI_excess +0.0045（噪音級）；不獨立於 V3+MTF | L-MG01 |
| aggTrades 逐筆微結構（size / intensity / Kyle λ） | +0.0049 | L-MG01 / L-MO19 |
| DXY | +0.0004 | L-MG01 |
| funding rate（作特徵） | 單獨最強但與 MTF 完全冗餘 | L-MO10（作會計則已納入 W 家族） |
| FRED 總經（DGS2/10、DFII10、WALCL、M2）+ 可交易 macro 載體（SPY/QQQ/GLD/TLT/IEF/UUP/VIX/TNX） | 日線 conditioning 與 attention 全 null | L-XDA01 |
| 排程事件日曆（FOMC / CPI / NFP / 演講 / 月結算） | 無預測力，只剩 FOMC D−1..D0 迴避 shadow | L-WG7-01、事件旗標軸收口 |
| Kronos 預測嵌入 | null | L-KEMB-03 |
| 現貨 taker imbalance / premium index（已在 Datas/external，1MIN 用過） | 聚合 taker flow 死（L-MO19） | — |

## 1. 候選模態（免費、本環境可達）
| # | 模態 | 來源 / 端點（實測） | 歷史 | 頻率 | PIT | 機制假設（為何可能獨立於價格） | 預期 |
|---|---|---|---|---|---|---|---|
| C1 | **Deribit DVOL（BTC/ETH 隱含波動指數）** | `deribit.com/api/v2/public/get_volatility_index_data`（200；日 / 12h 解析度，1h 需分段） | **2021-03-24 起**（dev 內 ~3.7 年） | 1h–1d | 即時公佈，PIT | 選擇權市場對未來 vol / 尾部的定價，非價格路徑衍生；IV − RV 溢價與 skew 是「vol 狀態」的外部觀測（wg7 用價格內 RV 只到 2/3 折） | 對 vol 狀態 label（vs5）可能 > 0.05；對方向 / 段損益符號預期 null |
| C2 | **CFTC COT — CME Bitcoin / Micro Bitcoin 期貨持倉**（asset manager / leveraged funds / dealer 淨部位） | `cftc.gov/dea/newcot/FinFutWk.txt` + 歷史 zip（200） | 2017-12 起 | 週（週二持倉、週五公佈 → 3 日 lag，須用公佈日對齊） | 公佈日 PIT | 機構持倉擁擠度 = 與幣安永續 OI（已死）不同母體（受監管美元機構）；對 1–4 週橫向 regime 有文獻支持 | 週頻樣本 ~360 點，只能作低頻 conditioning；對 4h 段 label 預期 ≤ 0.05，對 W1 週級 sizing 可能有微弱資訊 |
| C3 | **穩定幣總供給 / 淨鑄造（USDT+USDC+…）** | DefiLlama `stablecoins.llama.fi/stablecoincharts/all`（200，日線 2017-11 起 3,205 點） | 2017-11 起 | 日 | 鏈上可驗證，PIT | 法幣流入 crypto 的代理（乾火藥）；與價格非同源 | 對橫斷面 / 方向預期 null；對 1–3 月 regime 可能有慢訊號（單獨 MI 膨脹風險高，必配 joint null） |
| C4 | **鏈上活動（active addresses / hash rate / mempool / tx volume）** | `api.blockchain.info/charts/*`（200，日線 2009 起；mempool 15 分鐘 2016 起） | 全歷史 | 日（mempool 15m） | PIT（區塊時間） | 使用需求 / 礦工經濟 / 擁塞 = 非價格模態；文獻上 MVRV/SOPR 類需付費，但 active addr / fees 免費 | 日線 conditioning 對 4h 段 label 預期 ≤ 0.05；mempool 擁塞對 vol 狀態可能弱正 |
| C5 | **Binance Vision futures 補充檔**（liquidationSnapshot、bookDepth 5 檔聚合、markPrice/indexPrice klines） | data.binance.vision（DNS 污染，`--resolve` 繞過；本次測 liquidationSnapshot 2023-01-01 檔 404，須確認路徑 / 起始日） | liquidation 2021-? 起、bookDepth 2023-? 起 | 逐筆 / 1m | PIT | 強平串聯 = 路徑依賴的流動性衝擊（wg9 的不利偏移 label 有統計可預測性但價格內不可變現，強平資料是其外部觀測） | 對 sl_hit / vol 狀態可能 > 0.05；對方向預期 null；取得性待驗 |
| C6 | Google Trends（"bitcoin" 週 / 日相對熱度） | pytrends（未測；配額限制、相對量需重標定） | 2004 起 | 週 / 日 | 弱 PIT（歷史值會被重標定） | 散戶注意力 | 文獻弱；PIT 問題大，**不建議** |
| C7 | 付費：Glassnode / CryptoQuant（交易所流量、MVRV、SOPR）、Tardis L2 / 選擇權逐筆、Kaiko | 採購決策在用戶 | — | — | — | 唯一「真新」的深層模態（L-MG01 已指明） | 免費域先窮盡再議 |

CoinGecko `market_chart`（BTC dominance / 市值歷史）免費端點已改為 401（需 key），不列。

## 2. 建議的單一 gate campaign（well_gen12 候選，待裁決）
- **一次預登記、五模態同框**（C1–C5），控制多重比較：每模態一組預先指定的 3–6 個特徵（日線 / 4h 對齊到 W1 段決策時刻，ffill 不前視、公佈 lag 明示）。
- **gate 讀數**：joint ΔMI_excess 對「W1 既有觀測」（K1：wg2 五段特徵 + 14 日線 + vol_size）於三類預登記 label：(i) vol 狀態 vs5（wg7）、(ii) 段淨損益符號 y_net（wg8，價格內不可學 → 新模態若 > 0.05 即真新資訊）、(iii) 橫斷面 cs24（wg10）。同構 shuffle-null（各幣內循環平移）+ ex-2021 null；HGB 讀出器同 wg8（temperature 校準）。
- **經濟層只對過 0.1 立案線的模態開**：W1v2_full 之上 sizing / 棄權，null 對含既有濾網的參照構造（L-WG11-01 方法學），四檢查、曝險 ≥ 0.35、逐幣 ≥ 6/9、horizon / 參數鄰域平滑。
- **預期（誠實先驗）**：C1 DVOL 對 vs5 最可能過報讀線（但 wg7 已證 vol 狀態於 W1 不可變現 → 經濟層仍預期 null，除非 IV−RV 溢價提供 sizing 之外的 carry 資訊）；C2–C4 為慢頻 conditioning，樣本量與廣播膨脹風險高；C5 對 sl_hit 類 label 可能過線但同 wg9 經濟層預期 null。**出水條件**：任一模態於 y_net 或 cs24 過 0.1 且經濟層過 gate。
- 成本：零 RL；資料抓取 < 1 小時（C5 需先解 Vision 路徑）；gate 計算 < 30 分鐘。

## 3. 待裁決
1. 是否開 well_gen12「新模態 gate」campaign（C1–C5 同框）；或只挑 C1 + C5（機制最貼近已知「統計可預測但不可變現」的 vol / 路徑軸，最可能改變經濟層結論）。
2. 付費模態（C7）是否進入採購評估。
3. 若全部免費模態 gate 皆 null → 依 L-MG01 判定樹，研究線轉 live-forward 累積（W1v2 + 三項 shadow），或 pivot 到非 crypto 場景（tw_stock 線）。
