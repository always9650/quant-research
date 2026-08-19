# Oracle Tolerance Map — 受限 oracle premium(Δ, h) 面掃描（Stage 1）

> ⚠ **糾偏（2026-08-18/19，判讀本報告前必讀）**：本報告的 Stage 1.5（CE 可學性）與
> Stage 1.5b（監督執行器，含交叉區 {(Δ15,h15,τ0.6)}、B2 +81.7/+82.6）讀數因
> `dh_ce_probe.build_features` 的 **15 天 close_time lookahead bug** 全數作廢——
> 修正管線全 grid 重掃 econ gate **0/152**，B2 撤銷部署候選、Stage 2 開戰依據不成立。
> §2 premium map（純 DP）不受影響、維持成立。詳見
> [stage3_distill_finetune.md](stage3_distill_finetune.md)（§1 bug 解剖、§7 全 grid 重掃）。

> 規格：[PROMPT_oracle_tolerance_explore.md](../PROMPT_oracle_tolerance_explore.md)（2026-08-12 定稿 `fc3ec54`；§9 八項裁決）。
> 產出時間：2026-08-12。工具：`tools/mcts_oracle/dh_constrained_dp.py`（51 單元測試含 brute-force 金標準）、`dh_grid_scan.py`、`dh_ce_probe.py`。
> 執行位置：worktree `worktree/oracle-tolerance-dh-dp`；test 2022+ 凍結未讀。

## TL;DR

**premium 面無紅區（判別權全在可學性）；統計層 CE 讀數被 nowcast/後視鏡結構性汙染（儀器事件，已記錄）；經濟裁決儀（受限執行重放）下 Δ=1 全列崩塌複現 saga，但低 (Δ,h) 角出現一個通過預登記交叉條件且存活兩個否證器的 cell：**

> **交叉區 = {(Δ15, h15, τ0.6)}**：4/4 folds net > 0（+8.4 / +46.1 / +81.7 / +82.6 bps/day @1×）、F3/F4 過全套 econ gate 且勝 always-long 3–4×、placebo 重訓全 fold 分離（placebo median ≈ −80）、延遲一整個 block（15 bars）後 F2/F3/F4 保留 85–113%。caveats：F1 集中度假象（單月 217%）、F2 輸 always-long（bull fold beta 支配）、正式 gate 僅 2/4 folds（恰及預登記門檻）。
>
> **預登記條款 5 觸發 → Stage 2 開戰資格成立**（結案條款 4 不觸發，地圖不以全紅結案）。

次要產出：(1) h 是容錯的真旋鈕（jit5 保留 −0.45→0.93 隨 h 單調），Δ 次要；(2) 帶寬≠容錯——最優進場點在所有約束下依然尖銳（med 2 bars），容錯來自持有攤薄；(3) 慢角落 cost share <2%，綁死慢策略的是方向資訊不是成本；(4) 統計層 AUC 在此標籤結構下不可作 gate（L-DH01，見 §3）。

## §0 方法

- **DP**：change-point 遞迴全路徑（無 D cap），三態 target-state，cost-aware。約束 = 決策粒度 Δ（每 Δ bar 才能變更目標倉位）× 最短持有 h（變更後鎖 H=⌈h/Δ⌉ 個 block；含轉 FLAT 與自 FLAT 進場，§9-8）。段末強制平倉豁免；尾端 k+H>K 禁變更（premium 保守下界）。
- **會計**：1× 曝險、additive 單利、**bps/day** 主座標（42.5× 換算 = 線性 ×42.5）。cost 主檔 taker 14 bps RT、maker 7 bps 敏感度、gross 並列。
- **Universe**：D60 parquet 聯集（沿 reward_dist 慣例：−1 列剔除、分鐘縫 r=0）；WF F1–F4 valid（`wf_folds.json`）+ 全 dev universe（2017-08→2021-12，2,292,208 bars）。
- **不變量**：per-cell 重放 net ≡ DP value（1e-8 容差，掃描時逐 cell assert）；brute-force 等價（3^K 窮舉）於單元測試強制。
- **儀器交叉驗證**：Δ=1/h=1 復現前作 anchor——hold med 5–6 bars（前量測 5）、jit1 保留 11.5%/3.0%（fold/universe；前量測平移 k=1 = 14.4%）、gross 換算 42.5× ≈ 205 bps/step（前作 D60 +251，full-path vs D60 cap 差異方向合理）。

## §1 premium(Δ, h) 面（WF F1–F4 fold-median；完整 per-fold 見 [premium_dh_grid.tsv](premium_dh_grid.tsv)）

### net premium（bps/day @1×，taker）

| Δ \ h | 1 | 5 | 15 | 60 | 240 | 1440 | 4320 | 10080 |
|---|---|---|---|---|---|---|---|---|
| **1** | 4,410 | — | 2,960 | 1,830 | 1,040 | 479 | 290† | 203† |
| **5** | — | 2,640 | 2,320 | 1,580 | 952 | 450 | 279† | 193† |
| **15** | — | — | 1,790 | 1,370 | 885 | 436 | 275† | 192† |
| **60** | — | — | — | 982 | 739 | 400 | 262† | 184† |
| **240** | — | — | — | — | 541 | 351 | 237† | 167† |

† = fold 內 trades < 50（結構性：fold 僅 ~180 天，h≥3 天 → 每 fold ~18–40 段），premium gate 的 trades guard 不可過；universe 列（146–345 trades）全部 net>0、shift-null p=0.000。

### 讀點

1. **h 是主衰減軸，Δ 是次要軸**：h 每上一檔 premium 約砍 35–45%；固定 h≥1440 後 Δ 的影響縮到 <30%（h=10080 時幾乎 Δ-free）。天花板衰減平滑，無斷崖。
2. **成本在慢角落幾乎不 binding**：h≥1440 cells 的 cost share < 2%（gross 488 vs net 479 @Δ1/h1440）；maker/taker 差異可忽略。**綁死慢策略的從來不是成本，是方向資訊**（可行性不等式的量測版）。
3. **premium gate（§9-3）**：全部 h≤1440 cells 4/4 folds PASS（net≥+3 bps/day 大幅超過、shift-null p=0.000、集中度 max 0.43 < 0.50、trades≥50）；h≥4320 cells 僅敗於 trades guard——**premium 面無紅區，地圖判別權全在可學性 gate**（預登記預測 3 的前半成立）。

## §2 容錯結構（jitter + 帶寬）

| 量 | h=1(Δ=1) | h=60 | h=240 | h=1440 | h=10080 |
|---|---|---|---|---|---|
| jit1 保留率（fold-med） | 0.16 | 0.82 | 0.89 | 0.94 | 0.97 |
| jit5 保留率 | **−0.45** | 0.56 | 0.73 | 0.84 | 0.93 |
| hold med（bars） | 6 | 82 | 298 | 1,800 | 11,700 |
| 進場帶 med（bars，Δ=1 列） | 1 | 2 | 2 | 2 | 2 |

1. **容錯的旋鈕是 h，不是 Δ**：h=1 時延遲 5 根淨值翻負（−0.45）；h≥1440 後延遲 5 根保留 >84%。前作「k=1 剩 14.4%、k=2 翻負」的脆弱性被 h 約束直接治癒。
2. **帶寬 ≠ 容錯**（湧現量測的修正）：Δ=1 列的進場帶 med 始終 ~2 bars——即使被迫慢持有，「最優進場時點」依然尖銳；但 jitter 保留率照樣高，因為 h 拉長後**錯過最優點 1–5 根的機會成本相對段內總利潤變小**。容錯來自持有長度攤薄，不來自進場點變寬。原設想「約束下進出場帶自然變寬」只在 Δ 軸成立（帶寬 ≈ Δ 的整數倍），h 軸不成立。

## §3 可學性 gate — 三代儀器迭代（本輪最重要的方法學產出）

### 3.1 統計層 CE 探針（[dh_ce_probe.tsv](dh_ce_probe.tsv)）— 讀數作廢的完整鏈

1. **初版 AUC=1.000** → 兩個直接洩漏修正：①`since_chg` 在變更點恰為 0（label 編碼進特徵）→ 改「距**前一次**變更」；②FLAT≈0% 使轉換方向由 prev_pos 決定論翻轉 → 方向任務改 market-only。
2. **修正後仍不可信**：aucD 至 0.86 / hitD 0.79 跨四 fold 一致出現在 19 輪監督鏈全滅的同一標的——結構性模式（讀數隨 H=h/Δ 升、Δ240 全誠實 ~0.50）暴露兩個**無法以特徵工程修掉**的機制：
   - **方向 = 後視鏡 postdiction**：L/S 嚴格交替下，mid-segment 自由點的持倉方向被它已騎過的 trailing 趨勢暴露（MS_Return 視窗覆蓋 segment-so-far）——回望不是預見。
   - **轉換 = 極值 nowcast（L-XT01 同族）**：oracle 轉換點=局部極值，其「高於過去視窗」半邊條件零未來資訊即可讀出 → aucT 0.60–0.86 不構成預見證據。
3. **L-DH01（本輪 lesson）**：對 oracle-derived 標籤（極值/轉換/交替結構），分類 AUC 類讀數一律不可作 gate 裁決——nowcast/後視鏡汙染無法用 null 設計排除（vol-matched / shift null 都只殺混淆不殺回望）。裁決必須落在 P&L 執行直測（feedback_ic_mi_not_dominant 的又一背書）。

### 3.2 經濟裁決儀：受限執行重放（[dh_exec_probe.tsv](dh_exec_probe.tsv)）

market-only 3-class GBDT（標籤 = train 段受限 oracle 自由決策點目標）→ valid 段 (Δ,h) 合法性狀態機執行 → 1× 成本重放。對照：always-long、circular-shift null、月度集中度（完整 gate = §9-3 經濟門檻組）。

| 讀點 | 結果 |
|---|---|
| Δ=1 全列 | argmax −4,690~−287 bps/day、τ0.6 −514~+1.3——**nowcast 指紋確認**（統計層 AUC 最高的列在執行層最慘），saga 複現 |
| Δ≥60 | 大多 ≈0 或退化為變相 always-long（(60,60,τ0.6) trades 7–33、long_share 0.78–0.97） |
| **(15,15,τ0.6)** | **4/4 folds 正**：F1 +8.4（conc 2.17 假象）/ F2 +46.1（輸 AL 67.1）/ **F3 +81.7**（AL 28.5、p=0.01、conc 0.46）/ **F4 +82.6**（AL 21.7、p=0.000、conc 0.30）；trades 277–864（1.5–5/day，holds ~hours）；econ gate 2/4 |
| 弱鄰居 | (5,5,τ0.6) 2/4 過但 F2 輸 beta、F4 恰平 beta；(5,15,τ0.6) 僅 F3 |

### 3.3 否證器（[dh_exec_robustness.tsv](dh_exec_robustness.tsv)）— 候選存活

| 否證器 | 設計 | 結果 |
|---|---|---|
| **placebo 重訓** | train label 循環平移 ×3 draws → 同管線執行 | 36 runs 34 負（median ≈ **−80** bps/day = τ0.6 亂翻的成本基線）；(15,15) 真標籤 4/4 folds 高於自身全部 placebo，F3/F4 高出 placebo 均值 ~+160 → **無管線洩漏** |
| **delay 重放** | 執行整體延後 5/15 bars | (15,15) delay15：F3 +93（>即時 +82）、F4 +80（97%）、F2 +39（85%）——**非邊界鄰接假象**；F1 +8→−7（本就 ≈0） |

### 3.4 交叉區裁決

依 §9-3 預登記：premium gate ≥3/4（✓ 全 h≤1440 cells）∩ 可學性 ≥2/4——**(15,15) 以兩種操作化皆過**（原版 CE gate 4/4——雖已作廢仍記錄字面；經濟 gate 2/4 = F3+F4）→ **交叉區非空，Stage 2 開戰資格成立**。

**判讀必引的 caveats**：①正式過 gate 僅 F3/F4（2021 全年），F1 集中度假象、F2 輸 bull-beta——「勝 beta」的證據集中在 2021 的震盪/轉折 regime；②F3 是 L-RD-V3 彩票 fold，但本候選 trades 547（非稀疏）、conc 0.46<0.50、placebo/delay 雙存活，與彩票型態不同源；③τ=0.6 為預登記兩臂之一非掃描擇優；④多重比較：19 cells × 2τ 中僅此 cell 核心觸發，鄰居弱正提供空間一致性佐證。

## §4 預登記預測對照（§6，先押注後對答案）

| # | 預測 | 實測 | 判定 |
|---|---|---|---|
| 1 | premium 隨 h 單調下降；Δ=1 列 h≥60 後 net 仍 >0 且 jitter 保留率隨 h 上升 | 單調成立；Δ1/h60 net +1,830 bps/day；jit1 0.16→0.97 隨 h 單調上升 | ✓ |
| 2 | 交叉區若存在落 Δ≥15、h≥240 低頻角；Δ=1/h≤5 角全紅 | Δ 邊界對（Δ15）、h 全錯（h15 ≪ 240）；Δ=1 全列執行層紅 ✓；premium 面本身無紅區（判別移交可學性） | 部分 |
| 3 | 多數過 premium 門檻 cells 仍不過可學性 null | ✓（19 cells×2τ 僅 (15,15,τ0.6) 核心觸發 + 2 弱鄰居；Δ=1 全崩） | ✓ |
| 4 | 全面無交叉區 → 完備地圖結案 | 未觸發（交叉區非空） | — |
| 5 | 任一 cell 雙過 → 登記進 Stage 2 | **(15,15,τ0.6) 觸發**（雙操作化 + 雙否證器存活） | ✓ 觸發 |

## §5 Stage 2 開戰登記（依 spec §3 + §9-1 裁決）

- **Cell**：(Δ=15, h=15)；供 DQfD 的示範軌跡 = 該 cell 受限 oracle；監督執行器（本輪 τ0.6 GBDT）升格為 Stage 2 的**規則式 baseline 臂**（spec §3 對照臂清單的「該 cell 規則」）。
- **曝險幾何**：三臂全測（用戶 2026-08-12 裁決）——低槓桿常數 / 離散槓桿頭 (1,2,5) / position_ratio（isolated margin 下強平線不動，兼作 handicap 對照）。
- **Reward 工程**：僅預登記兩機制（trade-level 結算 / V̂ potential shaping），不開放調參。
- **紀律**：本輪全部讀數為 dev（train/valid）內；test 2022+ 凍結未讀。Stage 2 的終極 Go/NoGo = valid 全段重放勝 FLAT + 規則 baseline（spec §6 預測 5）。

## 產出

- [premium_dh_grid.tsv](premium_dh_grid.tsv)（145 rows = 29 cells × (F1–F4 + universe)；帶寬/jitter/集中度/null 欄位齊）
- [dh_ce_probe.tsv](dh_ce_probe.tsv)（統計層，讀數作廢仍存檔）、[dh_exec_probe.tsv](dh_exec_probe.tsv)（經濟裁決）、[dh_exec_robustness.tsv](dh_exec_robustness.tsv)（否證器）
- [oracle_tolerance_map.png](oracle_tolerance_map.png)（三面板熱力圖）
- 工具 commits（worktree `worktree/oracle-tolerance-dh-dp`）：`59a2426`（DP+scan+tests）、`c6a7d29`（CE 探針）、`71959e3`（執行儀+plot）、`2a2e9b4`（否證器）

## Lessons

- **L-DH01**：oracle-derived 標籤（極值/轉換/交替結構）的分類 AUC 讀數不可作 gate——方向=後視鏡 postdiction、轉換=極值過去半邊 nowcast，null 設計殺不掉回望；裁決必落 P&L 執行直測。
- **L-DH02**：容錯旋鈕 = h（最短持有），不是 Δ 也不是進場帶寬——最優進場點在所有約束下依然尖銳（med 2 bars），jitter 容錯來自持有長度攤薄機會成本（jit5 −0.45→+0.93）。
- **L-DH03**：慢角落 cost share <2% → 可行性瓶頸=方向資訊非成本；受限 oracle 天花板衰減平滑無斷崖（h 每檔 −35~45%）。
