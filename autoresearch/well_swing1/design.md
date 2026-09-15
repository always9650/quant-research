# Design — well_swing1（波段物件井：成本倍數強度期限結構 × 對稱 bracket 載體 × 波段狀態 / 位置消融）

> **預登記凍結（2026-09-15；依用戶三輪裁決開井，設計選項採建議欄，由執行 agent 決定）**。零 RL、零 frozen 讀取（**dev < 2024-12-11**；標籤視界最長 336h，故決策 bar 之 dec_time + 336h ≤ 2024-12-10 23:59）。
> 打破的共同假設：「標籤 = 某個時點的買 / 賣 / 持有（點標籤）」與「幅度必須經由方向變現」。本井把標籤改成**波段物件**：每根決策 bar 對五個視界 t 各問「t 內以成本為單位的有號強度是幾倍」（ordinal），並用**對稱 bracket** 這個不帶方向觀點的載體直接變現幅度；提案 1 的「波段狀態」與「波段位置」以特徵區塊消融同框比較。
> 定位：零模型（P0 存活分析、P1 無條件 bracket）+ HGB 讀出（P2）+ 對 W1 獨立性（P3）。全程 dev 相對比較，不宣稱絕對 Sharpe（L-WG6-01）。

## 用戶裁決（2026-09-15 三輪）→ 落點
| 裁決 | 內容 | 落點 |
|---|---|---|
| 1 | 過去研究皆為買賣時點預測，太理想或太硬性；不得因 IC / MI 低直接拒絕；以不同標記法擴展完備性 | 標籤軸當實驗軸（Q4 標籤矩陣）；gate 一律**經濟 gate** 而非 MI gate（S6 nowcast 族 MI 0.35 無 edge 的反面教訓） |
| 2 | 提案 1 順勢做波段：兩者同時比較、**偏好波段內位置**；leg 長度不靠記憶，依 kline_freq 逐 bar 重算更新 | P0 存活分析（母體前置 gate）+ P2 特徵區塊消融 base / +S / +P / +S+P；leg 狀態 = 每根 4h bar 由未確認 zigzag 重算的因果運行狀態 |
| 3 | 提案 2 預測波段強度，以成本為分界、n 倍強度、加 t 時間軸 | Q4 標籤矩陣 Y[t, n]、Q6 二十五個累積二元頭、Q7 兩個決策臂 |
| 4 | 觀測視窗與預測視界要配對（海拔） | Q5 金字塔觀測 + 每個 t 的配對 mask 子臂 |
| 5 | 同意對稱 bracket 載體 | Q2 bracket 規格與損益表 |
| 6 | 成本刻度與 S5 一致：**14 bps 來回** | Q2；標籤層全池統一 14 bps 單位，經濟層每幣代入自身有效成本 |
| 7 | n 格點沿 S5 取 2、3、5，兩端加 1 與 8 | Q4 |
| 8 | U9 照舊九幣，更關注 BTC 與 ETH 存活；標的物擴充限 Binance 同類合約（USDT-M 永續，不限加密） | 經濟 gate 主報 BTC / ETH；LOSO 泛化 gate；池子擴充留 P4 之後（先拉 exchangeInfo 記 onboardDate 為 PIT 上市日） |
| 9 | 使用多標的 pooled 訓練避免單標的泛化不佳 | Q9 pooled U9 + symbol 類別特徵 + LOSO |

## 承接
- **L-S5-01 / L-S5-02**：成本倍數標籤（ft / mfe / he × n）作為 demo 教材時 MI ≤ 0.065、經濟全滅；但從未當**監督目標 + 決策層**使用 → 本井補這一格。成本座標沿用 S5（7 bps/leg、14 bps 來回）。
- **L-S6-02 / L-S6B-01**：nowcast 狀態族 MI 高卻無 edge；進場可定位但好壞不可分 → gate 只認經濟讀數；區塊 S（波段狀態）的先驗 = 與 W1 同資訊、增量 ≈ 0。
- **L-RL1-01**：趨勢 / 突破於 4h–1D 全是 W1 同載體 → 「識別在波段中」若做成方向載體必落同井；本井的載體改為 bracket（無方向觀點），獨立 gate 沿用 corr(W1) < 0.5 ∧ 最差 5% 日共現 < 2×，**日損益標 ts + 1 日**。
- **L-WSAT1-01**：W1 段內回檔→續跌 21/21 = 段內位置有條件結構；circular-shift null 對路徑相依規則有偏 → 經濟 null 用**替身重跑**。
- **L-WG7-01 / L-WG8-01**：vol 狀態與 y_mag 幅度標籤統計過 Go 但經 W1 sizing / 棄權變現 ≤ null → 幅度必須換載體（bracket），且標籤內含**持續性**（first-passage）而非只是 vol。
- **L-WG11-01**：多 horizon 方向投票零增量；本井 t 軸測的是**視界選擇**（每 bar 選 t）與**強度期限結構**，非一致性投票。
- **L-XT01**：置中 / zigzag 標籤高 IC = nowcast 洩漏 → 標籤可用未來確認 pivot，**特徵只能用未確認 leg 狀態**；P0 抽樣以逐列時間戳驗證。
- **L-S6M-01**：maker 非免費 → 主口徑 taker 7 bps/leg；maker 2 bps 只作副報。bracket 觸價成交以 4h High / Low 保守判定（同 bar 雙觸取不利序），BTC 以 `s6m_engine.py` 1-min 穿越複核。
- **L-W1R1-01**：六欄 iid 高斯噪音錨 N0 為所有增量的下限。
- **feedback_confidence_msp_standard / feedback_icmi_balanced_method**：置信度 = MSP、校準後帶狀棄權；統計讀數配自身 null。

## 設計選項（建議欄 = 採用）
| # | 問題 | 採用 |
|---|---|---|
| Q1 資料與時鐘 | U9 = BTC/ETH/BNB/ADA/XRP/TRX/DOGE/SOL/AVAX（`wg6_run.U9`）。4h：`Datas/universal/{SYM}_4hour.npy`（Date epoch 秒 = bar 開盤、OHLCV）；1h / 1D 同目錄；1W 由 1D 因果重採樣（週一 00:00 UTC 起）。**決策時鐘 = 4h bar 收盤**（dec_time = ts + 4h，與 W1 同）；決策價 C = 該 bar Close。統計窗 2020-01-01 → 2024-12-10（2020 後上市者自上市 + 最長觀測窗起） |
| Q2 成本與 bracket | 成本單位 **c = 14 bps 來回**（7 bps/leg taker）。**bracket(t, n)** 於 dec_time 掛雙向 stop：買停 C·(1 + c)、賣停 C·(1 − c)（k = 1 固定）；t 內先觸者成交、另一單取消；出場三擇一：目標 C·(1 ± n·c) 先到、**反向停損 C·(1 ∓ c)**（穿越整個進場區間）、或 t 到期以 Close 平倉。損益以 c 為單位：**贏 = (n − 2)c**（目標 n 減進場 1 減來回成本 1）、**停損 = −3c**（2c 價差 + 1c 成本）、到期 = (P_T − 進場) − c。損益兩平勝率：n=3 → 75%、n=5 → 50%、n=8 → 33%；**n=2 贏為零，n=1 不可交易**（兩端格點的功能 = 確認「剛過成本」確實不可交易）。經濟層每幣代入自身有效成本（BTC / ETH 7 bps/leg；其餘幣依 ws1 P1 成本表，缺者用 7 並註記） |
| Q3 leg 狀態（區塊 P / S） | zigzag 反轉門檻 θ ∈ {2, 3, 5}·c 於 4h Close（`rl1_common.card_scan("zz")` 同構，改成本單位）。**因果運行狀態**（每根 bar 由**未確認**最後 pivot 重算）：`leg_dir`、`leg_age`（bar 數）、`leg_amp`（自 pivot 已走幅度 / c）、`leg_retrace`（自 leg 極值回撤 / c）、`leg_speed` = amp / age、`bars_since_retrace`；三個 θ 各一組 = 區塊 **P**（18 欄）。區塊 **S**（波段狀態）= sig168、agree720、breadth（wg2 五特徵中的方向類）+ 三個 θ 的 `leg_dir` + 多尺度 sign 一致計數 = 8 欄。**紅線**：兩區塊皆不得引用已確認 pivot（L-XT01） |
| Q4 標籤矩陣 | t ∈ **{4h, 24h, 72h, 168h, 336h}**（4h 時鐘可解析的五級）；n ∈ **{1, 2, 3, 5, 8}**。每 (bar, t)：D_t = t 內首次觸及 C·(1 ± c) 的方向（未觸 = 0）；**S_t = 最大的 n，使價格在 t 內、於回到 C·(1 ∓ c)（反向停損）之前，到達 C·(1 + D_t·n·c)**；未觸發 S_t = 0，觸發即 S_t ≥ 1。由構造 **P(S_t ≥ n) = bracket(t, n) 的勝率**，且事件嵌套（到 5 必先到 3）→ ordinal 單調成立。判定用 4h High / Low，同 bar 雙觸取不利序。標籤層全池同一 c；只用未來，逐 bar 可重建 |
| Q5 金字塔觀測 | 每幣每 dec_time 攤平為表格：**1h 層** 最近 24 根、**4h 層** 最近 42 根（168h）、**1D 層** 最近 30 根、**1W 層** 最近 26 根；每層取：最近 6 根各自 log return、層窗累積報酬、實現波動、平均 range / close、收盤在層窗高低區間的位置、層窗內最大順向 / 逆向 excursion（/ c）；跨層 **variance ratio**（RV_1h·24 / RV_1D、RV_4h·6 / RV_1D、RV_1D·7 / RV_1W）。全部 PIT（只用 close ≤ dec_time 的 bar）。**配對子臂**：對每個 t 只保留窗長落在 [2t, 8t] 的層（4h→1h+4h 層、24h→4h 層、72h→4h+1D、168h→1D、336h→1D+1W）vs **全金字塔**（單一特徵集服務所有 t）。另加 symbol one-hot 與 **六欄 iid 高斯噪音錨**（seed 固定） |
| Q6 模型與輸出頭 | HGB（`wg8_common` 讀出器）；ordinal 用 Frank–Hall 累積二元拆解：每 t × 門檻 n_j ∈ {1, 2, 3, 5, 8} 一個二元頭 **P(S_t ≥ n_j)**，共 **25 頭**（n_j = 1 頭 = bracket 觸發機率，供臂 H 期望值使用；n_j = 2 頭贏為零、只作校準與單調檢查）；事後對 n 強制單調遞減（取累積最小）。另一頭 P(D_t = +1 \| S_t ≥ 1) 只供區塊 S 的方向讀數，bracket 不用。校準：折內 85/15 時序 temperature；置信度 = **MSP**；棄權帶 = 校準機率 p95–p99（不取 top 1%）。重疊標籤：折間 purge = 14 日 + embargo 1 日；折內樣本權重 = uniqueness（重疊視界倒數） |
| Q7 決策臂 | **臂 F（固定 t）**：對每個 (t, n) 格子獨立評估；每 bar 若校準後 P(S_t ≥ n) 落在**該折 train 決定的前十分位門檻**之上就下 bracket(t, n)；20 格各報。**臂 H（視界選擇）**：每 bar 對五個 t 各算 E_t = max_n [P(S_t ≥ n)·(n − 2)c − (P(S_t ≥ 1) − P(S_t ≥ n))·3c]，取 argmax_t，E > 0 且落 train 前十分位才下單；只報一個讀數。公平性：臂 H 的對照 = **在 fold-train 上選定、valid 上固定**的臂 F 最佳格子，不是 valid 事後最佳 |
| Q8 null 與噪音錨 | 統計：label-shuffle null 20 次（AUC / mi_lb）。經濟：**替身 null 300 次** = 同幣同折同數量 bracket 放在 trailing RV_168h 三分位 vol-matched 的隨機 dec_time 上重跑（非 circular shift，L-WSAT1-01）。噪音錨：以六欄高斯為唯一新增區塊時的增量 = 稀釋稅下限，任何區塊增量 ≤ 錨者記為零 |
| Q9 折與泛化 | `wg8_common.seg_folds` 日切點（valid 起 2021-01-01 / 2022-04-26 / 2023-08-19，K = 3），purge 依 Q6 改 14 日；pooled U9 訓練、symbol one-hot；**LOSO**：對 BTC 與 ETH 各做一次「訓練剔除該幣、valid 只該幣」；經濟 gate 主報 BTC / ETH，其餘七幣為泛化讀數 |

## 預先登記（凍結）
### P0 審計 + 存活分析（STOP）
1. 資料對齊：U9 4h / 1h / 1D 之 Close 於共同時戳相等比例 ≥ 0.99（列缺口）；1W 重採樣週一起算逐週對帳 20 週。
2. 標籤重建：隨機抽 200 (bar, t) 以逐 bar High / Low 走訪重算 S_t 與 D_t，逐 bit 相等 200/200；並抽 50 列驗證區塊 P / S 所有欄位只用 ≤ dec_time 的 bar（時間戳斷言）。
3. 基率表：每 (t, n) 的 P(S_t ≥ n)、P(D_t ≠ 0)，逐幣逐年；bracket 觸發率。
4. **存活分析（區塊 P 的母體前置 gate）**：zigzag θ ∈ {2,3,5}c 切**已確認** leg（母體統計允許）；記時間長度、幅度 / c、方向、窗末右設限。**幅度座標為主、時間座標為副**：Kaplan–Meier 存活 + Nelson–Aalen 累積 hazard 差分 → 每年齡格 hazard h(a)；條件期望剩餘幅度 E[A − a \| a]。**null = 替身路徑**：每幣每年 4h log return 7 日 block bootstrap 200 條，跑同一 zigzag → 「無記憶」hazard 帶（zigzag 本身在隨機漫步上就有形狀，教科書指數分佈不是對照）。檢定：log-rank（真實 vs 替身）+ 年齡格超額 hazard 是否出替身 95% 帶；複製表年 4/5、幣 ≥ 6/9；vol 三分位分層各一次。**per-bar 口徑**（長度偏誤校正）：每 bar 以未確認 age 對應未來實際剩餘幅度，按 age 格報 P(剩餘 ≥ n·c) —— 此表即區塊 P 的 base rate。**Kill**：幅度座標下 BTC 與 ETH 三個 θ 的超額 hazard 全落替身帶內 → 區塊 P 理論無資訊，P2 的 +P / +S+P 不訓練、記錄收口。
5. 成本表：每幣有效成本（BTC / ETH 7 bps/leg；其餘依 ws1 P1 表）。

### P1 無條件 bracket 基線（零模型）
- 25 格 (t × n) × U9 × 全 dev bar 的 bracket 淨損益（taker；maker 副報）、觸發率、勝率、平均持有；逐年逐幣。
- 用途：**漂移對照**。若任一格無條件即淨正且年 4/5，該格在 P2 的讀數必須以「超過無條件」計增量（否則是漂移非選 bar 能力）。
- 通道對照：同 bar 的**單向**突破（只掛 D 方向由 sig168 決定）淨損益，量化「不帶方向觀點」付出的代價。

### P2 可學性 + 經濟 gate（主判定）
- 訓練：25 頭 × 3 折 × 全金字塔 + 區塊 base 版；讀數：每頭 AUC、mi_lb vs shuffle null；ordinal 一致性（單調違反率）。
- **臂 F 經濟 gate（每格）**：valid 前十分位 bracket 淨損益（每幣自身成本）> 替身 null p95 於 ≥ 2/3 折 ∧ BTC 與 ETH pooled 皆 > 0 ∧ 增量 > 無條件基線（P1）∧ > 噪音錨。
- **臂 H**：一個讀數，同 gate；另報 vs 臂 F train-選格子的 Δ。
- **配對子臂**：對每 t 以 [2t, 8t] mask 重訓，報 ΔAUC / Δnet vs 全金字塔。
- **消融**（只對臂 F 過 gate 或最佳 3 格 + 臂 H 執行，控制算力）：base / +S / +P / +S+P，各報 ΔAUC 與 Δnet，對噪音錨；P0 kill 觸發則 +P 兩臂不跑。
- **LOSO**：BTC、ETH 各一次，過 gate 格子需 LOSO 仍 > 替身 p95。
- **BTC 成交複核**：過 gate 格子以 `s6m_engine.py` 1-min 高低穿越重算觸價與停損，淨損益差 ≤ 20% 才算成立（否則降級為 4h 會計假象）。
- **Kill（整口井）**：15 個可交易格（n ∈ {3,5,8} × 5 t）之臂 F 與臂 H 全部未過 gate → GateFail@P2，P3 不開。

### P3 對 W1 獨立性 + 疊加
- 過 gate 格子日損益（**標 ts + 1 日**）與 W1 日損益（`rl1_common.w1_daily`）對齊：corr < 0.5 ∧ 最差 5% 日共現 < 2×。
- 疊加：W1 + 格子 vol-parity 等權，ΔSharpe vs W1 單獨，段級 paired block bootstrap（7 日、1000 次）CI95 排除 0。
- 過者 → **R-WSW1-01 候選**（記錄件，live 進入由用戶裁決）。

### P4 裁決表（純文件）
| P0 hazard | P2 臂 F / H | P3 獨立 | 結論 / 動作 |
|---|---|---|---|
| 平坦 | 0/20 | — | **L-WSW1-01：波段物件標籤 + bracket 載體收口**；幅度不經方向仍不可變現；標籤軸於 4h 尺度收口；前進 = 付費模態 / live-forward |
| 非平坦 | 0/20 | — | 位置有母體結構但讀出器抓不到或成本吃盡 → 記錄 hazard 形狀供 W1 出場工程（不是新井） |
| — | ≥ 1 格過 | 冗餘 | W1 同載體之幅度版 → 併入 W1 sizing 工程，不立案 |
| — | ≥ 1 格過 | 獨立 | **R-WSW1-01 立案候選**；下一步 = RL 只做 bracket 的 sizing / 棄權（上游已有校準訊號） |
| — | 臂 H > 臂 F | — | 視界選擇有價值 → 補鄰域檢查（t 格點 ×0.5 / ×2）後才算 |

### 預測（凍結，不得事後改）
- **P-1** 無條件 bracket 25 格於 BTC / ETH taker 全部淨 ≤ 0（漂移不足以付雙向觸發）；n=1 / n=2 格於所有幣全負。
- **P-2** 若有格子過臂 F gate，落在 t ∈ {72h, 168h} × n ∈ {3, 5}；t = 4h 五格全死於成本、t = 336h 五格因樣本不足 folds_pass < 2。
- **P-3** 臂 H ≤ 臂 F train-選格子（視界選擇零增量），除非跨 t 的 P(S_t ≥ n) 期限結構在折間穩定分歧。
- **P-4** P0：幅度座標超額 hazard 於 BTC 與 ETH **非平坦**且年 4/5；時間座標的超額在 vol 分層後幅度減半（時間訊號多來自 vol）；P2 消融 +P 增量 > +S 增量，+S ≈ 噪音錨（與 W1 同資訊）。
- **P-5** 配對子臂（[2t, 8t] mask）於 ≥ 3/5 個 t 不劣於全金字塔（用戶假設；agent 先驗 = 持平）。
- **P-6** LOSO：BTC / ETH 存活的格子在 TRX / DOGE 以自身成本計全死（成本層差異於 gate 層顯現）。
- **P-7 出水條件**（唯一反預測路徑）：≥ 1 格同時過臂 F gate、LOSO、BTC 1-min 成交複核、P3 獨立 gate。

### STOP
P0 審計 + 存活 → P1 無條件基線 → P2 可學性 + 經濟 gate（含配對 / 消融 / LOSO / 複核）→ P3 獨立性 → P4 裁決表 → 每 Phase report 後 STOP。工具 `tools/well_gen/wsw1_{common,p0_survival,p1_bracket,p2_probe,p3_indep}.py`（import 重用 `wg8_common` 讀出器 / 折 / 校準、`rl1_common` load_4h / zz / w1_daily、`wsat1_common` 替身 null 模式、`s6m_engine` 1-min 穿越），`/worktree` 執行，合併需裁決。預估：P0 分鐘級（替身 200 × 9 幣 × 5 年 zigzag）、P1 秒級、P2 小時級（25 頭 × 3 折 × {全 / 配對} × 消融 4 × shuffle 20；HGB 表格）、P3 秒級。
