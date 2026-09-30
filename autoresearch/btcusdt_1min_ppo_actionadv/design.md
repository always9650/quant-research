# Design — btcusdt_1min_ppo_actionadv（PPO action-advantage readiness）

> **Status: FROZEN 2026-07-30。** 本案不是再做一輪 HGB 分類最佳化，也不是直接重跑 PPO；它要以和 PPO 相同的 action / inventory 語義，檢驗既有特徵是否同時含有可辨識的方向資訊與換倉／abstain 資訊。HGB 僅作低成本的可學性 probe。凍結後的變更只允許：(a) bug fix（需在 report 中揭露）；(b) 使用者明示指示。

## 0. 已知事實與問題定義

- `hgb_reval`（2026-07-30，原工作樹的未版控報告）把 v5-139 特徵分成方向通道（RSI、Regime Trend/Quad、報酬、Ehlers、Wavelet）與幅度／regime 通道（BB Width、MTF range、Trailing RV、Residual）；h>=30 的不平衡不改特徵排名，禁止以 oversampling 當資訊增量。
- R-CT01 的 maker-chain 部署會計曾在 dev 成立，但 2022+ frozen test 的靜態與重訓讀數已證實 edge 死亡；該區間已二次消費，**本案不得在其中訓練、選模型、掃 threshold 或產生新讀數**。
- 因此本案的產出只可能是「是否值得實作新 action-space PPO」的 DEV 內 readiness 判定；真正宣稱必留給 2025-05-02 後、尚未讀取的尾端資料或 prospective paper-trade。
- **新鮮尾端盤點（PROMPT 第 9 點，2026-07-30 執行）**：`Datas/BTCUSDT_1min_v5.npy` 止於 2025-05-02 00:00（= frozen test 終點），v5 特徵側**無**未讀尾端；`Datas/BTCUSDT_1min_OHLCV.npy` 延伸至 **2026-06-11**（約 584k 根 1min bar 完全未讀 raw 資料），但需以同一條 v5 管線重建特徵後才可作 prospective test。故 Phase 0 結論一律止於 **readiness**，不得稱 OOS 或可交易。
  - **附註（2026-09-30，HH-108）**：上面這條盤點的檔名已不成立。`Datas/BTCUSDT_1min_OHLCV.npy` 已由 SQL 重產、現止於 **2025-05-02 00:00**（與 raw／v5 家族對齊）；延伸到 2026-06-11 的那段尾端改存 `Datas/BTCUSDT_1min_OHLCV.to20260611.npy`。未讀尾端本身仍在，只是要從後者取。

本案要否證／支持的假說不是「HGB 的三分類會不會更高」，而是：

1. **H-D（方向）**：過去可得 observation 能排序「由目前部位轉成 long / flat / short」的成本後優勢。
2. **H-S（換倉與 abstain）**：在固定方向通道相同時，inventory 與幅度／regime state 對「換倉優於維持目前部位」仍有可遷移的增量。

只有 H-D 與 H-S 至少有一項在嚴格 DEV-heldout 成立，PPO 才有新的、不同於既有 buy/sell/hold HGB 的學習對象；兩者皆敗即 PPO 不開訓。

## 1. 決策語義（固定，不做 invalid-action 後處理）

狀態含既有部位 `p_{t-1} ∈ {-1, 0, +1}`；agent 選擇下一個**目標部位** `a_t ∈ {-1, 0, +1}`，而不是 buy/sell 指令。

- `0→+1` = 開多；`+1→0` = 平多；`+1→−1` = 反轉。
- `+1→+1`、`0→0`、`−1→−1` 均為合法的 abstain / hold，零重複下單。
- 成本必由 `|a_t-p_{t-1}|` 和既有 maker-chain 會計的同一 literal 轉倉規則導出；不得另造成本假設、不得讓 action mask 補救不合法的 label。

所有 observation 僅可用時點 `t` 前可取得資料，且必須含 `current_position`、unrealized PnL、entry price、holding duration（P-RL-02；實作以 assert 保證四欄存在）。

### 1.1 凍結幾何與資料（逐字沿用既有工具鏈）

| 項目 | Literal | 來源 |
|---|---|---|
| 資料 | `Datas/BTCUSDT_1min_v5.npy`（139 特徵，`load_dev("v5")`，永不讀 `row >= dev_end`） | `gbdt_3class_probe.py` `PV_CFG["v5"]` |
| Outer 4 折 | `fold_rows(k, head_drop=g3.PV_CFG["v5"]["head_drop"])`；TRAIN_LEN=460,000 / PURGE=1440 / TEST_LEN=115,000 / STRIDE=570,262 | `gbdt_3class_probe.py:115-121` |
| Inner 切分 | `gbdt_hgbparam_v5_probe.inner_rows(k,"v5")`：inner-train 343,560 / purge 1440 / inner-val 115,000 | `gbdt_hgbparam_v5_probe.py:199-206` |
| DEV | 2017-08 ～ 2021-12-31；outer test 窗一律稱 **DEV-heldout** | 凍結錨 |
| 決策格點 | 相對各段起點每 **Δ=60** bars 一個 decision event（economic 讀數只在格點上讀，H=60 標籤不重疊） | 本案凍結 |
| 訓練列 | cadence **15** bars（標籤重疊 4×，僅供 fit；所有經濟讀數回到 Δ=60 格點完整時間軸） | 本案凍結 |
| 標籤尾端 | event 需 `t + 240 < 段末且 < dev_end`，否則棄置（label 不跨 frozen test） | `forward_return` 語義 |

## 2. 兩個互補但不洩漏的 target

兩 target 共用同一公式：兩分支（採 `a` vs 維持 `p`）皆於 `t+H` 強制平倉，

```
V_H(x; p) = x · r_H(t) · 1e4 − c_side · (|x − p| + |x|)     r_H(t) = log(C[t+H]/C[t])
A_H(a; p) = V_H(a;p) − V_H(p;p) = (a − p) · r_H(t) · 1e4 − c_side · (|a − p| + |a| − |p|)   [bps]
```

成本項自檢表（單位 = c_side；`|a−p|+|a|−|p|`）：

| p\a | −1 | 0 | +1 |
|---|---|---|---|
| −1 | 0 | 0 | 2 |
| 0 | 2 | 0 | 2 |
| +1 | 2 | 0 | 0 |

（開新倉 = 進出兩邊 2c；平倉提前 = 0 額外成本；反轉 = 淨額外 2c——現在多付 2 單位進場，但兩分支終端各付一次出場，`|a−p|+|a|−|p| = 2+1−1 = 2`。與 `E2_SIDE_BPS` 按 `|Δposition|` 計費的既有 literal 一致。**Freeze 後算術修正揭露（smoke 抓出，未讀任何結果前）**：本表反轉格初稿誤寫 4c，與凍結公式不符；公式不變，表修正。）

1. **固定 horizon action advantage**：`H=60`（主 gate target）。
2. **固定基線 continuation advantage**：`H=240`，reference policy **π0 = time-stop**：選 `a` 後不再重決策，持有至 `t+240` 強制平倉。π0 為固定、公開、非最優化 literal；不使用 hindsight-optimal path 或 DP oracle 作 target。H=240 臂僅作一致性報告，不參與主 gate。

兩 target 都報 gross 與三個 Close-cost 臂；**maker-chain tape 臂不在本案重跑**（aggTrades tape 僅涵蓋 frozen-test 期日期，DEV 段無 tape；以 maker2 Close 臂為 chain proxy，於 report 中明示此代理關係）。oracle maximum（逐 event 事後選最佳 action）只准作 null 校正上界，不得作 label、feature 或 policy 目標。

### 2.1 成本臂（凍結；round-trip = 2 × c_side，對齊 `gbdt_topq_probe` decision C）

| 臂 | c_side (bps) | 角色 |
|---|---|---|
| gross | 0 | 分解用 |
| maker2 | 1.0 | **gate 臂**（= topq `MAKER_BPS` 2.0 RT） |
| maker4 | 2.0 | 敏感度，永不 gate |
| taker10 | 5.0 | 壓力臂（= `g3.EXEC_COST_BPS` 10.0 RT / `E2_SIDE_BPS` 5.0 單邊） |

### 2.2 Inventory 軌跡（exogenous state-generating policy，凍結）

Phase 0 無真實 policy 產生部位，inventory state 由**固定隨機目標倉位漫步**產生（與市場特徵零耦合，不引入方向先驗）：

- 於全 DEV 決策格點（`(row − head_drop_v5) % 60 == 0`）上，`rng = default_rng(20260730)` 逐格點 i.i.d. 抽 `p ~ Uniform{−1, 0, +1}`；格點之間部位不變。
- 部位變動時記錄 entry row / entry Close；歸零時清空。
- Inventory 四欄（P-RL-02，assert 存在）：`inv_position`、`inv_upnl_bps = p·(logC_t − logC_entry)·1e4`、`inv_entry_dist_bps = (logC_t − logC_entry)·1e4`、`inv_hold_dur = t − entry_row`（flat 時後三者 = 0）。
- 同一軌跡全案共用（重建必 bit-identical，smoke 驗證）。

## 3. 特徵與比較臂

以 `hgb_reval` 2026-07-30 的分類為唯一輸入先驗，先做去共線選集；不是再掃 v5 特徵族。

### 3.1 候選欄位（凍結名單；v5 實際欄名）

**D 候選（42 欄，依 hgb_reval 排名排序，greedy 去共線時 keep-first）**：
`RSI_20, Regime_Trend_20, RSI_100, RSI_50, Regime_Trend_100, Regime_Trend_50, Regime_Quad_100_BearHigh, Regime_Quad_20_BullHigh, Regime_Quad_20_BullLow, Regime_Quad_20_BearHigh, Regime_Quad_20_BearLow, Regime_Quad_50_BullHigh, Regime_Quad_50_BullLow, Regime_Quad_50_BearHigh, Regime_Quad_50_BearLow, Regime_Quad_100_BullHigh, Regime_Quad_100_BullLow, Regime_Quad_100_BearLow, Return_5, Wavelet_D1, Return_10, Return_1, Return_20, MS_Return_30, MS_Return_240, MS_Return_1440, ATRNormReturn_5, ATRNormReturn_30, ATRNormReturn_240, ATRNormReturn_1440, MS_BodyRatio_30, MS_BodyRatio_240, MS_BodyRatio_1440, BB_Position_20, BB_Position_50, BB_Position_100, Ehlers_SS_Dist, Ehlers_SS_Slope, Ehlers_Roofing, Wavelet_D2, Momentum_Bull_Regime, Momentum_Bear_Regime`
（明示排除完全重複對 `MS_Return_1 ≡ Return_1`、`MS_Return_5 ≡ Return_5`。）

**S 候選（18 市場欄 + 4 inventory 欄）**：
`BB_Width_20, BB_Width_50, BB_Width_100, MS_Range_30, MS_Range_240, MS_Range_1440, Trailing_RV_30, Trailing_RV_240, Resid_ema60_Std_30, Resid_ema60_Std_240, Resid_kalman_Std_240, Resid_hp_Std_240, Resid_butter_Std_240, Resid_supersmoother_Std_240, MTF_MS_Range_240_12h, MTF_BB_Width_50_12h, MTF_MS_Range_1440_1D, MTF_Open_Position_vH100_1D` + inventory 四欄。

**去共線規則（凍結，label-free）**：於全 DEV 每 60 列子抽樣上計算 Spearman |ρ|，依上列順序 greedy keep-first，|ρ|>0.95 者剔除；D、S 各自獨立執行一次，存活名單全折共用並寫入 report。

| 臂 | 用途 | 內容 |
|---|---|---|
| D | 方向 | 上述 D 存活集 + inventory 四欄（成本語義需 p） |
| S | state | 上述 S 存活集 + inventory 四欄 |
| D+S | 主假說 | D ∪ S 存活集 + inventory 四欄；只以相對 D 的 heldout 增量判定 H-S |
| inv | 反證基線 | 僅 inventory 四欄 |
| null | 反證 | §5 shift null（市場特徵循環平移，inventory 不動）＋ vol-matched null |

### 3.2 Probe 模型（凍結，不做任何超參搜尋）

- **HGB action-value heads**：`HistGradientBoostingRegressor`，每 action 一顆，超參逐字沿用 `g3.HGB_KW`（max_depth 4 / max_iter 400 / lr 0.03 / l2 5.0 / min_samples_leaf 40 / early_stopping False）。
- 訓練 target = **gross** advantage `(a−p)·r_H·1e4`；成本為 (a,p) 的確定性函數，在決策層以 §2.1 literal 扣除（cost-sensitive 決策，等價且避免把常數搬進迴歸）。
- **Ensemble**：5 seeds（42–46）→ `sigma = std_ensemble(margin)`；`margin(a) = Qhat(a) − Qhat(p) − cost(a,p)`；`LCB = margin − z·sigma`，**z=1.0**。
- **線性 baseline**：`Ridge(alpha=1.0)`（標準化特徵、單 seed），僅對照報告，不 gate。
- Null 重訓用 `g3.FAST_KW`（單 seed，LCB 退化為 margin，z=0——對 null 更寬鬆＝對本案更嚴格，方向保守）。

## 4. 不平衡與信心規則

- 不做過採樣／欠採樣。訓練可做 stratified minibatch 或 loss weight，但必須以 inverse-propensity 還原實際時間分布；部署與所有 gate 均使用未重抽樣的完整時間軸。（本案實作：不重抽樣、不加權——迴歸 target 無類別。）
- 不用 raw softmax max probability 當信心。信心 = `LCB = margin − z·sigma`（§3.2）。
- **容量規則（凍結）**：`q ∈ {0.01, 0.05, 0.20}`（沿用 topq `Q_GRID`）。換倉執行條件：`LCB > 0` 且 `margin_best ≥ 過去 720 個 decision event 的 margin_best rolling (1−q) 分位`（純 trailing、最少 240 event 歷史才開倉）且 argmax action ≠ p。q 只在 inner-val 上選（after-cost maker2 mean/event 最大者、且 event 數 ≥ 50 = `g3.MIN_TRADES`）；DEV-heldout 單讀。heldout 的 rolling 歷史以 outer-train 尾端 720 event 的模型分數 causal 熱身。

## 5. Null（凍結）

1. **Shift null（觀測資訊破壞）**：市場特徵欄（D／S 市場欄）於全 DEV 軸做 circular roll，inventory 欄與 label 不動；offsets = 20 個（`rng(20260730)` 從 `[dev_len·0.1, dev_len·0.9]` 均勻抽，全折共用）；每 offset 以 `FAST_KW` 重訓＋同一容量規則單讀 heldout；null 分布統計 = p95。
2. **Vol-matched null（經濟 gate 校正）**：對每折選中的真實 event 集合，以 trailing RV（過去 1440 bars 1-min log return std，由 Close 現算）十分位 + side 比例 matched，自未選中的決策格點抽同容量集合；**200 draws**，統計選中集 after-cost mean/median 的 null p95。（語義沿用 `gbdt_extremum_probe._null_draw_meds`。）
3. **Zero-fit null（G0b 用）**：對 `r_H` 序列做 20 個 circular shift（offsets 與 §5.1 同一 seed 產生、全案共用），在相同 event 列、相同固定規則 action 下重算優勢，取 p95。

> **Freeze 前修正揭露（2026-07-30，未讀任何 label 資料前）**：G0 初稿為「oracle after-cost 優勢 > shift null p95」。因 inventory 軌跡與報酬建構上獨立（p ⊥ r），zero-fit oracle 在 real 與 shift null 下分布必然相同，該式恆無診斷力，屬規格錯誤；改為 §6 G0a/G0b 兩條件。

## 6. 預登記的 Phase 0 gate（FROZEN）

每一 fold 均以 inner-train fit、inner-val 選一個容量點、DEV-heldout 單讀。主判準不是 classification accuracy。所有 gate 用 **H=60 / maker2** 臂：

- **G0（zero-fit 停止規則，兩條件皆須過）**：
  - G0a（容量天花板）：oracle after-cost（maker2）advantage > 0 的 event 比例 ≥ 0.05（若完美預知下連 5% event 都無法清償成本，容量規則無利可圖）；
  - G0b（最小可辨識性）：固定規則 `a = −sign(RSI_20 − 中線)`（凍結先驗 StrongGO 冠軍的均值回歸方向，零擬合、零選點）於全部 event 上的 **gross** mean advantage 必須 > §5.3 shift null p95。（**尺度換算揭露**：中線=raw RSI 的 50；v5 cache 以 RSI/100 儲存（smoke assert 錨定），故實作值 0.5。首次 audit 曾以 50 誤套 /100 尺度使規則退化為恆 +1，該讀數作廢、修正後重讀。）
  任一不過即整案停止，不進 HGB。
- **G1（經濟正性）**：選中換倉 event 的 after-cost per-event 讀數：
  - G1a：4 折 pooled median > 0 且 mean > 0，pooled n ≥ 200；
  - G1b：fold-level median 與 mean 皆 > 0 的折數 ≥ 3/4；
  - G1c：四個 fold-level mean 的 Q1（25th pct，線性插值）≥ 0。
- **G2（完整揭露）**：coverage、action 分布、turnover、每 action 結果、abstain 段經濟全報；選中率必落在所選 q ± 50% 內（不可事後挑高分子集掩蓋 hold）。
- **G3（H-D）**：D 臂過 G1，且 D pooled after-cost mean > inv 臂同規則 pooled mean，且 > shift null p95。
- **G4（H-S）**：D+S 相對 D（各自獨立走 §4 容量選擇）：pooled after-cost mean 改善 > 0，且 fold-level mean(D+S) > mean(D) 折數 ≥ 3/4。
- **G5（null 一票否決）**：任一宣稱增益若落在對應 shift / vol-matched null p95 內 → NoGo；不因 oracle hindsight gap 而放行。

Phase 0 PASS 也只允許進入「env/action 實作 + 小型 PPO learning diagnostic」，不授權完整 PPO sweep 或交易宣稱。

## 7. 實作順序

1. 建立 `tools/feature_diagnostics/actionadv_probe.py --smoke`：載入與特徵／label／fold 幾何錨定，檢查 target 無 future observation、9 組 (p,a) transition cost 對照 §2 自檢表、inventory 軌跡確定性、purge ≥ 240 覆蓋 label lookahead、null 機制重現性。
2. `--audit`（zero-fit target audit）：prevalence、A_H 分布 per (p,a)、turnover、oracle-vs-null（G0）、成本敏感度；G0 不過即停。
3. `--probe`：固定 HGB probe，四臂（inv/D/S/D+S）× 4 折 × {H60, H240}，inner-val 選 q、DEV-heldout 單讀 + shift/vol-matched null；所有選點只在 inner-val。
4. 產出 `results_actionadv.tsv`、`results_zerofit.tsv`、`results_events.tsv`、report、closure；G3/G4 判定 H-D / H-S；若 gate pass，另立 PPO env campaign，不在本案直接訓練。

Commit 分層：design freeze → code+smoke → DEV results → report/closure。

## 8. 強制原則對齊

| 原則 | 對齊 |
|---|---|
| P-RL-02 | ✓ inventory state 明列；實作時 assert 四欄全在 observation |
| P-RL-05 | ✓ 以 target position 而非 buy/sell/hold 指令語義建模 |
| P-RL-06 | ✓ transition 合法性由 action 定義與規則雙層自檢保證 |
| P-RL-10 / P-METHO-01 | ✓ 先作 action-advantage 可學性與 null gate，未過不投 PPO |
| L-IMB01 | ✓ 迴歸 target 不重抽樣；null 各配自身分布；MI 類讀數如需引用一律 natural/balanced 雙報 |
| L-FT01 | ✓ 已消費 frozen test 永不重觸（`load_dev` dev_end 硬切）；新鮮尾端＝OHLCV 2025-05→2026-06 raw（需重建特徵，本案不觸） |
