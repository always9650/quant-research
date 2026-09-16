# Design — well_vol1（短視界 vol 前線：4h / 1h 波動可預測性階梯 × 短 vol 反向 bracket 載體 × 預測 gate vs 狀態 gate）

> **預登記定稿（2026-09-16；用戶 09-15 三點 + 09-16 四點 + 09-16 設計四點裁決，凍結 = 本檔 commit 取得 spec hash）**。依 `well_swing1/next_steps_vol_frontier.md` §5–§6 展開。凍結前不得執行 P0 以後任何 Phase。零 RL、零 frozen 讀取（**dev < 2024-12-11**；決策 bar 之 dec_time + 最長視界 24h ≤ 2024-12-10 23:59）。
> 打破的共同假設：「可預測的量必須是方向或有號強度」。well_swing1 u8 補充軌唯一可學區域是 t = 4h 的短視界 vol（AUC 0.73–0.79），方向與長視界皆否。本井問兩件事：**(Q-A) 短視界 vol 的可預測性超過 HAR-RV 與市場隱含（DVOL）多少**；**(Q-B) 這個可預測性能否經由一個不帶方向觀點、不做 W1 sizing 的新載體（短 vol 反向 bracket）變現**。vol 可預測已三次（wg7 vs5、wsw1 4h、W1 σ*/σ）無法變現，本井的載體是 §4 盤點後**唯一未測的空格**。
> 定位：零模型（P0 預測器階梯、P1 無條件 bracket）+ HGB 讀出（P0 L2 / P2 gate）+ 對 W1 獨立性（P3）。全程 dev 相對比較，不宣稱絕對 Sharpe（L-WG6-01）。

## 用戶裁決 → 落點
| 日期 | 裁決 | 落點 |
|---|---|---|
| 09-15 ① | 合併 worktree/well-swing1 | merge 6834fb4（已完成） |
| 09-15 ② | 下一井加入 **slide_window 軸** [20, 60, 120, 180, 240]（4h bar 數） | Q3：HAR-RV 的長 lag 集合，即 vol 預測器的觀測層；不作方向特徵 |
| 09-15 ③ | 不開 u8 複驗井；前進 = 短視界 vol 前線 | 本井 |
| 09-16 ① | **短 vol 反向 bracket 當主載體** | Q4 載體規格；P1 / P2 |
| 09-16 ② | **DVOL 隱含當一級對照** | Q3 階梯 L3；√t 換算並註記視界不匹配；只覆蓋 BTC / ETH × 2021-03-24 起 |
| 09-16 ③ | **選擇權載體暫不納入** | VRP / Binance 選擇權範圍外；DVOL 只作 benchmark |
| 09-16 ④ | **嘗試降 1h** | Q1：4h 保留為主臂與參照，**1h 加為時鐘臂**（單變因：只變決策頻率；幾何同步變更版另列子臂） |
| 09-15（討論） | [−1, 1] 連續波峰波谷標籤定位為輔助讀數 | P0 §6：(MFE − MAE)/(MFE + MAE) 對 vol 狀態交叉表，記錄件 |
| 09-16 設計① | 停損保持與 wsw1 鏡像可比：**s = 2（距進場 2g）主**、s = 1 靈敏度 | Q4 |
| 09-16 設計② | **OCO 主**；雙側同持不入本井，等 OCO 的 P1 讀數出來再決定是否另開（避免載體類別混雜） | Q4；closure 的 open thread 欄 |
| 09-16 設計③ | on-share **q 加 0.9** | Q5：q ∈ {0.7, 0.8, 0.9}，配 q 軸單調規則 + MSP 帶狀截斷 |
| 09-16 設計④ | **H1 必跑全 Phase；H1n 跑 P0 與 P1，P2 以「H1n 的 P1 於 BTC/ETH gross > 0」為開啟條件** | Q1 / P1 / P2 |

## 承接
- **L-WSW1-01 (a)**：成本尺度標籤必須配時鐘 → 本井 bracket 幾何單位 g 以 **trailing 中位 bar range 倍數**定義，成本只在經濟層代入；(c) 對稱 bracket 確不帶 W1 載體（corr 0.04–0.08）但可學的只有短視界 vol → 本井直接以 vol 為目標、以 bracket 鏡像（反向）為載體；(d) 非預登記軌只能生 open thread → 本井所有臂皆預登記，含 1h 時鐘臂。
- **L-WG7-01**：vs5 相對 vol 統計可預測、W1 sizing / 棄權 ≤ null，W1v2 的 σ*/σ 已是 vol sizing 全部 → 本井**不做 W1 sizing**，載體換成獨立於 W1 的 bracket；植入式可學性控制對相對 vol 需 ≥ 2.5× 尺度才脫離自然離散（P0 植入臂尺度依此）。
- **L-W1R1-01**：決策時刻 1-min 觀測對 24h 段級零邊際；1-min RV 對 vs5 反預測 → 本井 1-min RV 只作 HAR 輸入的**子臂**（4h 視界是它唯一可能翻案處），先驗 ≤ 噪音錨。
- **L-S6M-01**：maker 不是免費 5 bps，短 TF 執行宣稱一律以 1-min 穿越判定成交、禁止以費率常數替換 → 本井載體在 maker 端，成交、逆選擇、TP 成交全部由 1-min 高低穿越引擎判定（`s6m_engine.load_1min` 快取，U9 齊全）。
- **L-WSAT1-01**：circular-shift null 對路徑相依規則有偏 → 經濟 null 用**替身重跑**（bracket 在 7 日 block 替身路徑上重放）與**同數量隨機決策 bar**；vol 狀態不能同時當訊號又當配對變數 → P2 的對照是 **level-matched 狀態 gate**（L-WC1X-01：條件化宣稱必配 level-matched flat 對照），不是 vol-matched 替身。
- **L-WG12-01**：DVOL 當 W1 段級特徵 ≤ null；本井 DVOL 的角色是 **benchmark**（預測器對照），ivrv 只作 P0 一個附帶特徵子臂（先驗零邊際）。
- **L-WC1-01**：1-min 反應速度對 W1 方向零價值 → 1h 時鐘臂的先驗：預測面可能更好、經濟面更差（腿數 4×、逆選擇累積）。
- **L-RL1-01 / wsw1 P3**：與 W1 獨立 gate = corr < 0.5 ∧ 最差 5% 日共現 < 2×，W1 日損益標 ts+1 日，疊加配 paired block bootstrap。
- **L-XT01**：標籤只用未來、特徵只用 ≤ dec_time；P0 逐列時戳斷言。
- **feedback_confidence_msp_standard**：gate 門檻取校準切片分位；禁回歸差值當置信度（P2 gate 用校準後 P(low vol) 的分位，不用 RV 回歸值排序）。
- **feedback_audit_instrumentation**：時鐘 / profile 宣稱配噪音底線；per-day 讀數配總損益；宣稱單變因前檢查是否跨 clip 邊界。

## 設計選項（建議欄 = 採用；凍結前可改）
| # | 問題 | 採用 |
|---|---|---|
| Q1 時鐘與資料 | U9 = `wg6_run.U9` 九幣；主報 BTC / ETH，其餘七幣泛化讀數。**主臂 4h 時鐘**：dec_time = 4h bar 收盤，決策價 C = 該 bar Close（與 wsw1 同）。**1h 時鐘臂 H1**：dec_time = 1h bar 收盤（`Datas/universal/{SYM}_1hour.npy`）。統計窗 2020-01-01 → 2024-12-10。1-min 路徑 `Datas/wsat1_cache/{SYM}_1min.npz`（切 dev） |
| Q2 目標（P0 / P2 共用） | **主目標 y_rv = log RV_fwd**：RV_fwd = 未來 4h 內 1-min log return 平方和開根號（240 分鐘；缺口 > 10% 記 NaN）；**副目標 y_rng = 1[未來 4h range/C ≥ u]**，u = trailing 42 根 4h bar 的中位 range/C（基率 ≈ 0.5）。副視界 24h（RV_fwd_24h、range_24h ≥ u_24h，u_24h = trailing 中位 24h range）。1h 臂：t ∈ {1h（原生）, 4h（滾動）}，u 對應 trailing 中位 1h / 4h range。標籤只用未來 1-min / bar 資料 |
| Q3 預測器階梯（P0） | 四級對照，同折同列：**L0** 上一 bar range 與上一 bar RV（persistence）；**L1 HAR-RV**：OLS on log RV，regressors = 上一 bar log RV、最近 6 bar（24h）均值、最近 w bar 均值，**w ∈ slide_window {20, 60, 120, 180, 240}** 各一模型 + 五 lag 全放一模型（HAR-full）；**L2 HGB**：wsw1 金字塔（`wsw1_common.pyramid`，51 欄，PIT）+ symbol one-hot，`probe_three_arm.hgb` + 85/15 時序切片校準（讀出器與 wsw1 P2 逐字相同）；**L3 DVOL 隱含**：iv_t = DVOL/100/√(365 × 24/t_h)（4h：÷√2190；24h：÷√365；1h：÷√8760），PIT = 小時 bar ts+1h 才可用（`wg12_common` 規則），**只 BTC / ETH、只 2021-03-24 起**，比較一律在 DVOL 覆蓋列上同列報 L0–L2。損失：QLIKE（`act_sizing_probe.qlike`，變異數尺度）+ QLIKE_trim；y_rng 用 AUC。子臂：**L2+1m** = 金字塔 + 1-min RV 特徵（rv_1h / rv_30m / 跳躍數，L-W1R1-01 C6 欄位）；**L2+ivrv** = 金字塔 + log(DVOL 隱含 / trailing RV)；**N0** = 金字塔 + 六欄 iid 高斯（噪音錨）；**植入 PLANT** = 金字塔 + y_rv 加噪版（信噪比使 ΔQLIKE ≈ 2.5× 自然離散，L-WG7-01）證讀出器有力 |
| Q4 載體：短 vol 反向 bracket | 於 dec_time 掛 **OCO 雙向限價**：賣限 C·(1 + g)、買限 C·(1 − g)；**先成交者留、另一側取消**（用戶裁決：OCO 主；雙側同持 = 做市 / 庫存類載體，路徑相依，不入本井，依 OCO 的 P1 讀數再議是否另開）。成交判定 = 1-min 穿越（買限：1-min low < 限價；賣限：1-min high > 限價；`s6m_engine` 同規則，成交價 = 限價）。出場三擇一：**止盈 = 回到 C**（限價，maker）、**停損 = 距進場 s·g 逆向**（**s = 2 主**：與 wsw1「停損穿越整個進場區間 2c」嚴格鏡像，贏 g / 輸 2g、隨機漫步下 TP 機率 2/3；s = 1 只作靈敏度，不入 gate 計數；市價，taker）、**t 到期以 1-min Close 平倉**（taker）。同分鐘雙觸取不利序（停損先）。g = **k × trailing 42 根中位 bar range/C**，k ∈ {0.5, 1.0, 1.5}；1h 臂 H1 的 g 仍以 4h range 定義（單變因）、子臂 H1n 以 1h range 定義（幾何同步變更）。損益（bps）= 進場 maker 2 + 止盈 maker 2 / 停損或到期 taker 7；BTC / ETH 主報；其餘七幣 taker 腿加 ws1 slip（wsw1 P0 §5 成本表）、maker 腿 2 + slip（保守）。**逆選擇實算**：報成交分鐘 close 對限價的有號偏離（bps）與 s6m `adverse_bps` 同口徑 |
| Q5 P2 gate 規則 | **預測 gate**：P0 最佳 L2 變體（在 fold-train 選、valid 固定）的校準後 P(y_rng = 0)（低 vol 機率）≥ cal-slice 分位 q，**q ∈ {0.7, 0.8, 0.9}**（on-share 30% / 20% / 10%）；q = 0.9 臂套 MSP 帶狀截斷（取 p90–p99、棄 top 1%，feedback_confidence_msp_standard）；**q 軸單調規則**：任何過 gate 宣稱須相鄰 q 同號（只有單一 q 過 = 孤立峰，L-WG11-01，不立案）；**狀態 gate（level-matched 對照）**：trailing RV_168h（或上一 bar range，兩者各報）的 cal-slice 分位，**on-share 與預測 gate 逐折逐幣相同**；**HAR gate**：HAR-full 預測值分位，同 on-share。三個 gate 同框 |
| Q6 null 與噪音錨 | 統計（P0）：label-shuffle 20 次（AUC / QLIKE）；N0 噪音錨 = \|L2+N0 − L2\|，任何子臂增量 ≤ 錨記零。經濟（P1）：**替身重跑 200 條** = 同幣同年 7 日 block bootstrap 4h log-return 路徑（`wsw1_common.block_bootstrap_path`），bracket 用替身路徑派生的 1-min 幾何重放**不可行**（替身無 1-min 結構）→ 替身層用 **4h H/L 會計**重放，同時報真實路徑的 4h 會計 vs 1-min 會計差（量化 4h 會計偏誤；wsw1 主軌差 15–22%），替身讀數以此偏誤校正後才與 1-min 讀數比。經濟（P2）：**同數量隨機決策 bar 300 次**（不配 vol；vol 是待測訊號）對三個 gate 各報；預測 gate vs 狀態 gate 的差用 **paired 7 日 block bootstrap 1000 次** CI95 |
| Q7 折與泛化 | `wsw1_common.fold_masks` 日切點（valid 起 2021-01-01 / 2022-04-26 / 2023-08-19，K = 3）；purge 改 **2 日 + embargo 1 日**（最長視界 24h；wsw1 的 14 日因 336h 視界，本井不需）；pooled U9 訓練 + symbol one-hot；LOSO：BTC、ETH 各一次；DVOL 對照列於 fold0 只覆蓋 2021-03-24 之後，報 n |
| Q8 成本敏感度 | maker 2 → 3 bps、taker 7 → 10 bps 各一次重算 P2 gate 讀數（不入 gate，只報 binding 與否） |

## 預先登記（凍結後不得改）
### P0 審計 + 預測器階梯（STOP）
1. 資料對齊：4h / 1h Close 於共同時戳相等比例 ≥ 0.99（wsw1 P0 已 1.0000，重跑確認）；1-min 快取 dev 切點斷言（最後一分鐘 < 2024-12-11）；1-min 對 4h bar 的 OHLC 重建相等比例 ≥ 0.99（列缺口）；DVOL 小時序列缺口表與 PIT 規則斷言（取用列 pub ≤ dec_time）。
2. 標籤重建：隨機抽 200 (sym, bar, t) 以逐分鐘走訪重算 RV_fwd / range_fwd 與 bracket(k=1, s=2) 結局（fill / TP / stop / expiry / none），逐 bit 相等 200/200；抽 50 列驗證金字塔、HAR lag、DVOL 欄位只用 ≤ dec_time 資料。
3. 基率：每幣每年 P(y_rng)、RV_fwd 分佈、bracket 成交率（k 三檔）、u 的逐年水位。
4. **預測器階梯**（主判定之一）：每折 valid 上 L0 / L1(w × 5, full) / L2 / L2+1m / L2+ivrv / N0 / PLANT / L3 的 QLIKE 與 AUC，BTC / ETH 逐折、U9 pooled；DVOL 覆蓋列同列重報。**Gate-P0**：(a) L2 對 HAR-full 的 ΔQLIKE 改善 > N0 錨 ∧ BTC 與 ETH 三折同號；(b) 任一 L0–L2 對 L3 DVOL 的 QLIKE 差於 BTC / ETH 三折同號（報「贏 / 輸市場隱含」）；(c) PLANT 可讀（否則儀器無力、全井暫停）。**Kill-P0**：L2 ≤ HAR-full 且 HAR-full ≤ L0 於 BTC / ETH 兩幣 → 短視界 vol 於本觀測層無超越 persistence 的可預測性；P2 只跑狀態 gate 作記錄件，預測 gate 不跑。
5. 1h 時鐘臂 H1 同表（t = 4h 滾動、t = 1h 原生）；報 1h vs 4h 的 AUC / QLIKE 差。
6. 輔助讀數（記錄件）：A_t = (MFE − MAE)/(MFE + MAE) ∈ [−1, 1]（t 內 4h H/L 相對 C）對 y_rng 與對 L2 預測分位的交叉表；不入 gate（符號 × 幅度混合物，MSP 規範）。

### P1 無條件短 vol 反向 bracket（零模型）
- 4h 時鐘：k ∈ {0.5, 1.0, 1.5} × t ∈ {4h, 24h} × s ∈ {2, 1} = 12 格 × U9 × 全 dev bar；1-min 引擎成交。每格報：成交率、TP / stop / expiry 份額、平均持有分鐘、gross（bps）、net maker（bps）、逆選擇 bps、逐年逐幣、unit-notional book 逐日 Sharpe。
- 對照：(a) **替身重跑**（4h 會計、200 條、偏誤校正見 Q6）= 無記憶路徑上同 bracket 的期望；(b) **4h 會計 vs 1-min 會計**差；(c) 單側版（只掛 sig168 反向那一側）量「不帶方向觀點」的代價（與 wsw1 P1 對稱）。
- 1h 臂：H1（g 以 4h range、t = 4h）與 H1n（g 以 1h range、t ∈ {1h, 4h}）同表。**H1n 的 P2 開啟條件在此判定**：H1n 任一格（k, t, s = 2）於 BTC 與 ETH 各自 gross（成本前）> 0 → H1n 進 P2；否則 H1n 於 P1 收口，只留記錄件。
- 用途：漂移 / 逆選擇對照。若任一格無條件即淨正且年 4/5，P2 增量以「超過無條件」計。

### P2 gated 版（主判定）
- 對 P1 的每格（k, t, s = 2）套三個 gate（Q5）：預測 gate（q ∈ {0.7, 0.8, 0.9}）、狀態 gate（RV_168h 分位 / 上一 bar range 分位，同 on-share）、HAR gate（同 on-share）。s = 1 不進 P2。
- **Gate-P2（每格 × 每 q）**：預測 gate 的 valid net maker（BTC 與 ETH **各自** > 0 於 ≥ 2/3 折）∧ > 同數量隨機 bar null p95 於 ≥ 2/3 折 ∧ **預測 gate − 狀態 gate 的 ΔSharpe paired bootstrap CI95 排除 0** ∧ 增量 > N0 錨（以 L2+N0 建 gate 重算）∧ 年 ≥ 3/4（valid 2021–2024）。
- LOSO：BTC、ETH 各一次，過 gate 格須 LOSO 仍 > null p95。
- **H1 必跑**同 gate；另報 H1 vs 4h 同 (k, t) 的 net 差（時鐘臂讀數）。**H1n 只在 P1 開啟條件成立時跑 P2**，否則不跑。
- 成本敏感度（Q8）只報。
- **Kill（整口井）**：4h 主臂 6 格（k × t，s = 2）× 3 q 與 H1（及條件開啟的 H1n）全部未過 Gate-P2 → GateFail@P2，P3 不開；記錄件仍報狀態 gate 是否單獨勝隨機（「vol 狀態有價值但預測器無增量」與「連狀態都無價值」分開記）。

### P3 對 W1 獨立性 + 疊加
- 過 gate 格日損益（bar 收盤日 MTM 加總）與 W1 日損益（`rl1_common.w1_daily`，**標 ts+1 日**，lag −2..+2 掃描附上）：corr < 0.5 ∧ 最差 5% 日共現 < 2×。
- 疊加：W1 + 格 vol-parity 等權，ΔSharpe vs W1 單獨，paired 7 日 block bootstrap 1000 次 CI95 排除 0。
- 過者 → **R-WV1-01 候選**（記錄件，live 進入由用戶裁決）。

### P4 裁決表（純文件）
| P0 階梯 | P1 無條件 | P2 三 gate | P3 | 結論 / 動作 |
|---|---|---|---|---|
| L2 ≤ HAR ≤ L0 | — | — | — | **L-WV1-01a：短視界 vol 於價格內觀測層無超越 persistence 的可預測性**；vol 前線於 4h / 1h 收口 |
| L2 > HAR（過錨） | 淨負 | 預測 ≈ 狀態 ≈ 隨機 | — | vol 可預測但載體不可變現（第四次）→ **L-WV1-01b：短 vol 反向 bracket 載體收口**；剩餘 = 選擇權（範圍外，用戶裁決）/ live-forward |
| 任一 | 任一 | 狀態 gate > 隨機、預測 gate ≈ 狀態 gate | — | 「vol 狀態有價值、預測器無增量」→ 記錄 trailing RV gate 作 W1 出場 / 部位工程參考，不立案 |
| 任一 | 任一 | 預測 gate > 狀態 gate（CI 排除 0） | 冗餘 | 併入 W1 sizing 工程（與 L-WG7-01 對照重讀），不立案 |
| 任一 | 任一 | 預測 gate > 狀態 gate | 獨立 | **R-WV1-01 立案候選**；下一步 = RL 只做 bracket 的 sizing / 棄權 |
| — | — | 1h 臂 > 4h 臂（同幾何） | — | 時鐘有價值 → 補 2h 鄰域檢查後才算（L-WG11-01 孤立峰規則） |
| L0–L2 皆輸 L3 DVOL | — | — | — | 市場隱含已含所有價格內資訊 → 對照結論記錄；不改載體判定 |

### 預測（草案；凍結時定稿，不得事後改）
- **P-1** L2 HGB 對 HAR-full 的 ΔQLIKE 落 N0 錨內（金字塔對 vol 的資訊已被 HAR 三 lag 吸收）；L2+1m ≤ N0（L-W1R1-01 延伸）；L2+ivrv ≤ N0（L-WG12-01）。
- **P-2** slide_window 五檔中 HAR(w) 的 QLIKE 於 w ∈ {60, 120, 180, 240} 逐位相近（差 < N0 錨），HAR-full ≈ 最佳單 w；只需 {20, 60, 240} 三檔（用戶軸的先驗回答）。
- **P-3** 4h：L1 / L2 贏 DVOL（QLIKE 三折同號）；24h：輸或不分（30 日隱含含風險溢酬，短視界不匹配反而不利 DVOL）。
- **P-4** 無條件短 vol 反向 bracket：gross 正（4h 負自相關 + 限價回歸）、net maker 負於 k ≤ 1.0 全格；k = 1.5 成交率 < 30%。逆選擇 −3～−8 bps（L-S6M-01 同量級）。
- **P-5** 狀態 gate（RV_168h 低分位）勝隨機 bar null（vol 聚集是教科書事實）；**預測 gate ≤ 狀態 gate**（paired CI 含 0）→ 主預測 = GateFail@P2 落裁決表第三列。
- **P-6** 1h 臂：預測面 AUC 高於 4h（短視界聚集更強），經濟面 net 低於 4h 同幾何格（腿數 4×、逆選擇累積）。
- **P-7 出水條件**（唯一反預測路徑）：≥ 1 格同時過 Gate-P2、LOSO、P3 獨立 gate 與疊加 CI。
- **P-8 儀器**：PLANT 於三折可讀；4h 會計 vs 1-min 會計差於 k = 0.5 最大（同 bar 雙觸多）。

### STOP
P0 審計 + 階梯 → P1 無條件 bracket → P2 三 gate（含 LOSO、成本敏感度、1h 臂）→ P3 獨立性 → P4 裁決表 → 每 Phase report 後 STOP。工具 `tools/well_gen/wv1_{common,p0_ladder,p1_bracket,p2_gate,p3_indep}.py`（import 重用 `wsw1_common` load_bars / pyramid / fold_masks / block_bootstrap_path / md、`s6m_engine.load_1min`、`act_sizing_probe.qlike`、`probe_three_arm.hgb`、`rl1_common.w1_daily`、`wg12_common` DVOL PIT 規則），`/worktree` 執行，合併需裁決。目錄 `autoresearch/well_vol1/`，TSV `wv1_results.tsv`，結案 closure.md + baseline L-WV1-01（campaign #66）。預估：P0 分鐘級（HAR OLS + HGB 3 折 × 2 時鐘 × 8 變體）、P1 十分鐘級（1-min 引擎 12 格 × U9 × ~10k bar，1h 臂 ×4）、P2 小時級（gate × 隨機 null 300 × bootstrap 1000）、P3 秒級。
