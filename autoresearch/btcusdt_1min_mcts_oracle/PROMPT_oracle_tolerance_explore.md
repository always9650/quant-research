# PROMPT: 受限 Oracle 容錯掃描 + DQfD 引導探索（mcts_oracle 後繼 campaign，量測 → 探索）

> 立案：2026-08-12（**定稿**——§9 七項已全數裁決，裁決紀錄見 §9；曝險幾何經用戶本人裁決 = 三者皆測試）。
> 前作：reward_dist v1/v2/v3（已封口，merge `cdbf2b7`）。
> 定位轉變：前三輪是「量測冠軍管線是否穩健」（答案：穩健地 ≈0）；本輪轉為「**探索有限 IC/MI 下最佳收益方法**」。
> 命題（用戶 2026-08-12）：過去多數研究破產、少數有機會賺錢 → **學習賺錢通道很窄，漫無目的灑網式 RL 學不會**；
> reward 設計理想豐滿、現實骨感 → 需要引導式探索（DQfD 家族）+ 受限的 reward 工程，而非開放式調參。

## 0. 新 session 必讀（context 重建，依序）

1. `reports/reward_dist_wf_hysteresis.md`（v3 封口報告：WF + 遲滯選模 + 監督臂）
2. `reports/reward_dist_5arm_v2.md`（v2：五臂分解、L-RD-V2 雙對照紀律）
3. `autoresearch/baseline.md` BTC 段（冠軍參數、飽和軸、Lesson 索引）
4. 本檔 §1 既有關鍵數字表（省去重算）

### 既有關鍵數字（皆已驗證，直接引用）

| 量 | 數值 | 出處 |
|---|---|---|
| oracle D60 天花板 | +170.67 bps/step（gross +251 / cost −80，42.5× 座標） | v2 表、重放復現 |
| oracle 執行形態 | L/S = 49.9/50.1%、FLAT ≈ 0%；持有 med 5 / mean 7.4 bars | 2026-08 量測 |
| 進場建議帶寬 | med 1 / p75 2 / max 17 bars（85,636 runs，極碎片化） | 同上 |
| 首根集中度 | 每段首根 100% 為正、佔 gross 29.1%、med +417 bps | 同上 |
| 延遲敏感度（平移重放） | k=1: +24.6（14.4%）；k=2: 翻負；k=5: −70.6 | 同上 |
| RL / 監督方向讀數 | dir_hit 0.499–0.502（四 WF fold、全 margin 分位一致） | v3 §3 |
| 幅度通道 | 可擬合（regime 對齊時贏 mean-baseline；vol 叢聚） | v3 §3、residual closure |
| 複合 IC 天花板 | ~0.06（OHLCV，組合/非線性打不破） | ohlcv_composite closure |
| 可行性不等式 | edge ≈ IC×σ_h；1min σ≈9bps → 0.5 bps vs 成本 14 bps RT（1×）；日線 σ≈350 → 21 bps > 14 | 概念推導 |
| 視界帶提示 | TSMOM 4H L=168h OOS +12.6%/yr、Sharpe 0.22（規則級、薄、一次性讀取） | crypto_universal closure |
| 槓桿幾何 | 50×（曝險 42.5）下任一 ≥2.35% 反向波動 = 清算 → 慢策略物理不可行；1× 歷史實驗僅延長破產（方向缺失下 churn 仍流血） | 多輪 closure + 用戶確認 |

### 儀器盲點備忘（立案依據）

- **root cause A 的判決範圍 = D=60（1 小時視界）座標**。既有 oracle 的 D cap 使整個 saga 從未量測過多小時～多日視界的天花板與可學性。
- IC 儀器有一次已證漏接：TSMOM 4H 在 Layer-1 IC 篩選下屬 marginal，但直接 P&L 儀器 OOS 存活 → 薄訊號需配 P&L 直測。

## 1. 核心設計修正（相對 2026-08 討論輪，必讀）

**全知 oracle 對執行延遲不變**：oracle 知道全部未來，延遲 k 根不構成約束（提前 k 根決策即可，V*_k ≡ V*_0）。因此「delay-robust DP」是退化提案，**容錯必須以真實縮小可行集的約束寫進 DP**：

| 參數 | 語義 | 作用 |
|---|---|---|
| **Δ（決策粒度）** | 每 Δ 根 bar 才能變更目標倉位 | 直接橋接 1min ↔ 4H 決策頻率；Δ=240 ≈ 4H 決策、1min 會計 |
| **h（最短持有）** | 倉位變更後至少維持 h 根 | 強迫 oracle 只做「撐得過 h 根」的行情 → 進出場帶自然變寬 |
| **j（執行 jitter）** | 評估維度（非 DP 約束）：執行時點隨機/對抗延遲 ±j 根 | 每格點量 premium 保留率 = 延遲敏感度 |

用戶兩參數的正式對映：**容錯空間參數 = (Δ, h)**；**報酬參數 = premium(Δ, h)**。
「進/出場區間化」= 約束下自然湧現的帶寬（per-cell 量測輸出），**不做人工類別編碼**。

## 2. Stage 1 — premium(Δ, h) 面掃描（純離線，本輪主體）

- **DP**：全路徑（無 D cap；O(N × h_states × 3) 可行），cost-aware，三態 target-state 語義沿用。
- **會計座標**：**1× 曝險、bps/day** 為主座標（與槓桿解耦；42.5× 換算附註）。cost 主檔 14 bps RT（taker 0.0007/leg）；maker 變體（減半）作敏感度附註。
- **Grid（定稿）**：Δ ∈ {1, 5, 15, 60, 240}；h ∈ {Δ, 15, 60, 240, 1440, **4320, 10080**}（h ≥ Δ）——可行性不等式指向日級以上 σ 才蓋得過成本，h 上限延伸至 7 天；切分 = **WF 四 fold valid 全跑**（`wf_folds.json`，fold 一致性免費入表）+ 全 universe 匯總欄。
- **Per-cell 輸出**：premium gross/net、trades、持有分佈、進/出場帶寬分佈、jitter j ∈ {1,2,5} 保留率、月度歸因集中度。
- **可學性 gate**（僅對 net premium 過門檻的 cells）：position-aware CE 探針（C″ 設計移植：oracle 動作滾動 env 產含倉位 obs、CE 分類、讀數 = 轉換判別 AUC vs **vol-matched null** + 決策點方向讀數）；obs 視窗適配為設計項（Δ/h 大的 cell，20×1min 視窗不足，需靠 MTF 特徵或加長視窗——立案定）。
- **預期地圖**：Δ=1/h=1 行已知（本 saga，紅）；TSMOM 暗示 Δ≥60、h≥240 區有薄訊號。**交叉區 =（net premium 顯著 > 0）∩（可學性過 null）**。

## 3. Stage 2 — 曝險幾何裁決 + DQfD 引導探索（僅在交叉區存在時開）

- **前置裁決（已定，用戶 2026-08-12）：三者皆測試**——低槓桿常數 / 離散槓桿頭（`single_longShort_leverage`，levels 縮為 (1,2,5)）/ position_ratio 縮減，Stage 2 各為一臂、同 cell 同對照、sequential 跑。技術備註（立案時實測 `broker.py` isolated margin）：強平線由 leverage 決定，position_ratio 臂不移動強平線（50× 下 ~2.35% 反向波動仍被掃）——該臂兼作「結構性 handicap 對照」，若其與低槓桿常數臂終態無差，反證清算幾何非 binding。
- **DQfD**：行為端混入受限 oracle V*(Δ,h) 軌跡驅動 env、產生真實 (state, reward) 轉移；學習端維持 env reward 更新（非模仿 loss）；混合比例退火；on-policy 修正方式為工程設計項。
- **Reward 工程（限定兩機制，預登記，不開放灑網）**：①trade-level 獎勵結算（棄 per-step rolling 風險指標的噪音）；②potential-based shaping 以學到的幅度 V̂ 當位勢（Ng 定理保最優解不變、零洩漏、把「幅度可擬合」資產接進 RL）。
- **對照臂**：同 cell 無注入 RL、規則式 baseline（如該 cell 的 TSMOM 型規則）、always-long/shift-null/集中度全套紀律（L-RD-V2/V3）。

## 4. Stage 3 — rolling refit / continual learning（訊號存在後的保鮮層）

- WF fold 間 warm-start 續訓 + 塌縮護欄（熵下限、必要時 policy head 重初始化）；refit 節奏與視窗長度為超參數。
- 定位：僅在 Stage 2 產生正結果後啟動；漂移為態內連續（tw regime closure），預期 rolling refit 優於離散 regime 切換。

## 5. 紀律（全沿用）

- test 2022+ 凍結不碰；不並行訓練；資料一律 npy；背景訓練 30 分鐘自行監控。
- 程式碼變更走 worktree、flag-gated 預設關；commit 分層 code/config/report。
- 引用數字以 TSV 為準；任何正讀數必配 always-long + circular-shift null + 歸因集中度（單月 ≥50% 即棄，L-RD-V3）；checkpoint 宣稱必附全段重放（L-D09）。
- 置信度用 MSP 標準；IC/MI 用 imbalance_icmi 方法且不作主導指標。

## 6. 預登記預測（定稿鎖定，2026-08-12）

1. premium(Δ,h) 隨 h 單調下降；Δ=1 列在 h ≥ 60 後 net premium 仍 > 0 但 jitter 保留率隨 h 上升（容錯真實改善）。
2. 交叉區若存在，落在 Δ ≥ 15、h ≥ 240 的低頻角；Δ=1/h≤5 角全紅（複現 saga）。
3. 可學性 gate：多數過 premium 門檻的 cells 仍不過 vol-matched null；若任一 cell 雙過 → 登記進 Stage 2。
4. 若全面無交叉區 → 產出「單標的 BTC 方向軸 (Δ,h) 完備地圖」作為終局死亡證明書，campaign 以地圖結案（本身即高價值產出）。
5. Stage 2（若開）：DQfD 臂訓練期指標顯著優於無注入臂；valid 全段重放是否勝過 FLAT 與規則 baseline = 本 campaign 的終極 Go/NoGo。

## 7. 產出

- `reports/oracle_tolerance_map.md` + `premium_dh_grid.tsv`（主表）+ 每 cell 帶寬/jitter TSV + 地圖熱力圖。
- 工具：受限 DP solver（`tools/mcts_oracle/` 擴充，全路徑、Δ/h 約束）、jitter 重放、CE 探針改版。
- Stage 2+ 產出於立案時另訂。

## 8. 成本估算（草案）

Stage 1 全離線：DP 每 cell 秒級～分鐘級、25 cells + 重放/帶寬統計 ≈ 半天；CE 探針每 cell ~30 min（僅過門檻 cells）。Stage 2 每臂 ~2–3 hr 訓練（視 cell 而定）。

## 9. 立案裁決紀錄（2026-08-12 定稿；#1 為用戶本人裁決，#2–#7 為提案經確認）

1. **曝險幾何 = 三者皆測試**（用戶裁決）：低槓桿常數 / 離散槓桿頭 / position_ratio 於 Stage 2 各為一臂（詳 §3）。2026-05-08「trade.leverage 不調整」指示在本 campaign 內宣告例外——例外僅及於 Stage 2 的三臂固定配置，不開放 leverage 為連續調參軸。
2. **Grid**：Δ ∈ {1,5,15,60,240}；h ∈ {Δ,15,60,240,1440,4320,10080}（h ≥ Δ，29 個有效 cells）。
3. **預登記門檻**：
   - premium gate（per cell × fold）：net > 0 ∩ circular-shift null p<0.05 ∩ net ≥ **+3 bps/day @1×** ∩ 單月歸因集中度 <50%（L-RD-V3）∩ trades ≥ 50。
   - 可學性 gate：CE 探針轉換判別 AUC > vol-matched null p95 ∩ 決策點方向 hit binomial p<0.05。
   - **交叉區認定**：premium gate 過 ≥3/4 folds ∩ 可學性 gate 過 ≥2/4 folds。
4. **obs 適配**：MTF 特徵優先（v3_mtf/v5 cache `MTF_` 通道），slide_window 維持 20；Δ≥60 cells 於 CE 探針層加「Δ-重採樣視窗」變體（探針層實作、不動 env）；兩者皆不足才議加長 slide_window。
5. **cost 模型**：taker 14 bps RT 主檔 + maker 7 bps 敏感度 + gross 三欄並列。
6. **切分**：premium 面 WF 四 fold valid 全跑 + 全 universe 匯總；CE 探針僅對過 premium gate 的 cells、per-fold。test 2022+ 凍結。
7. **結案條款**：全面無交叉區 → 以「單標的 BTC 方向軸 (Δ,h) 完備地圖」結案（終局死亡證明書）；此後重開唯一入口沿 L-MG01——新模態先過離線 oracle-MI gate。
8. **min-hold 語義（實作定義）**：h 約束適用於**所有**倉位變更（含轉 FLAT 與自 FLAT 進場），與 §1「倉位變更後至少維持 h 根」字面一致；資料段末端強制平倉豁免（會計慣例）。
