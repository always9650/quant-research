# Design — btcusdt_1min_ppo_actionadv（PPO action-advantage readiness）

> **Status: DRAFT — 尚未 FROZEN。** 本案不是再做一輪 HGB 分類最佳化，也不是直接重跑 PPO；它要以和 PPO 相同的 action / inventory 語義，檢驗既有特徵是否同時含有可辨識的方向資訊與換倉／abstain 資訊。HGB 僅作低成本的可學性 probe。

## 0. 已知事實與問題定義

- `hgb_reval`（2026-07-30，原工作樹的未版控報告）把 v5-139 特徵分成方向通道（RSI、Regime Trend/Quad、報酬、Ehlers、Wavelet）與幅度／regime 通道（BB Width、MTF range、Trailing RV、Residual）；h>=30 的不平衡不改特徵排名，禁止以 oversampling 當資訊增量。
- R-CT01 的 maker-chain 部署會計曾在 dev 成立，但 2022+ frozen test 的靜態與重訓讀數已證實 edge 死亡；該區間已二次消費，**本案不得在其中訓練、選模型、掃 threshold 或產生新讀數**。
- 因此本案的產出只可能是「是否值得實作新 action-space PPO」的 DEV 內 readiness 判定；真正宣稱必留給 2025-05-02 後、尚未讀取的尾端資料或 prospective paper-trade。

本案要否證／支持的假說不是「HGB 的三分類會不會更高」，而是：

1. **H-D（方向）**：過去可得 observation 能排序「由目前部位轉成 long / flat / short」的成本後優勢。
2. **H-S（換倉與 abstain）**：在固定方向通道相同時，inventory 與幅度／regime state 對「換倉優於維持目前部位」仍有可遷移的增量。

只有 H-D 與 H-S 至少有一項在嚴格 DEV-heldout 成立，PPO 才有新的、不同於既有 buy/sell/hold HGB 的學習對象；兩者皆敗即 PPO 不開訓。

## 1. 決策語義（固定，不做 invalid-action 後處理）

狀態含既有部位 `p_{t-1} ∈ {-1, 0, +1}`；agent 選擇下一個**目標部位** `a_t ∈ {-1, 0, +1}`，而不是 buy/sell 指令。

- `0→+1` = 開多；`+1→0` = 平多；`+1→−1` = 反轉。
- `+1→+1`、`0→0`、`−1→−1` 均為合法的 abstain / hold，零重複下單。
- 成本必由 `|a_t-p_{t-1}|` 和既有 maker-chain 會計的同一 literal 轉倉規則導出；不得另造成本假設、不得讓 action mask 補救不合法的 label。

所有 observation 僅可用時點 `t` 前可取得資料，且必須含 `current_position`、unrealized PnL、entry price、holding duration（P-RL-02）。

## 2. 兩個互補但不洩漏的 target

Phase 0 先計算，尚不訓練 PPO：

1. **固定 horizon action advantage**：在時點 `t` 強制選 `a`、持有 `H=60` bars 後平倉，與維持 `p` 同樣持有相比的成本後差值 `A^H_t(a;p)`。此 target 只回答局部方向／換倉優勢。
2. **固定基線 continuation advantage**：選 `a` 一次後，後續依固定、公開、非最優化的 reference policy 行走；比較 `Q^π0_t(a)-Q^π0_t(p)`。reference policy、重決策頻率、終局平倉與成本必先寫入 literal，禁止使用 hindsight-optimal path 或 DP oracle 作 target。

兩 target 都要報 gross、Close-cost 壓力臂與 maker-chain 會計臂；oracle maximum、以未來選最佳 action 的值只准作 null 校正上界，不得作 label 或 policy 目標。

## 3. 特徵與比較臂

以 `hgb_reval` 2026-07-30 的分類為唯一輸入先驗，先做去共線選集；不是再掃 v5 特徵族。

| 臂 | 用途 | 內容 |
|---|---|---|
| D | 方向 | StrongGO/GO/Review 中去共線後的 RSI、Regime Trend/Quad、Return / MS Return、ATRNormReturn、MS BodyRatio、BB Position、Ehlers、Wavelet |
| S | state | BB Width、MTF range / width、Trailing RV、Residual 等非方向幅度通道，加 inventory 四欄 |
| D+S | 主假說 | 同時使用 D 與 S；只以相對 D 的 heldout 增量判定 H-S |
| null | 反證 | block / circular-shift observation、以及只留 inventory 的 policy；保留 target 的邊際分布與自相關 |

模型固定為同一套小型 HGB action-value probe（每個 action 一個 cost-sensitive value head；另報 argmax action），並以線性／isotonic baseline 對照。HGB 不可被調成 campaign 冠軍；若 D+S 無法打敗 D，結論就是 state 不能提供 PPO 所需的序列決策殘差。

## 4. 不平衡與信心規則

- 不做過採樣／欠採樣。訓練可做 stratified minibatch 或 loss weight，但必須以 inverse-propensity 還原實際時間分布；部署與所有 gate 均使用未重抽樣的完整時間軸。
- 不用 raw softmax max probability 當信心。定義 `margin = Qhat(best) - Qhat(current_position)`，並以 temporal bootstrap / ensemble 的 value 標準差構造 `LCB = margin - z·sigma`。
- `top-n` 是預先指定的部署容量（例如 rolling 過去分數分位的每日換倉上限），不是在整段 heldout 事後挑出最高 n 筆。所有 coverage–utility 曲線都在完整 chronological heldout 上讀取。

## 5. 資料與 test 預算

- 可用：DEV 2017-08 至 2021-12；沿用 4-fold / inner purge 幾何，outer test window 在本案只能叫 **DEV-heldout**，不得稱真 OOS。
- 禁用：2022-01-01 至 2025-05-02 frozen test（包括任何新 predictions、分箱、feature selection、threshold selection）。
- 最終 test：先盤點是否存在 2025-05-02 後完全未讀取的資料；若不存在，Phase 0 完成後停在 readiness，不得以已讀 frozen test 補宣稱。

## 6. 預登記的 Phase 0 gate（DRAFT，FROZEN 前可由使用者調整）

每一 fold 均以 inner-train fit、inner-val 選擇一個容量點、DEV-heldout 單讀。主判準不是 classification accuracy：

1. 選中的 `LCB > 0` 換倉在成本後的 per-event median 與 mean，皆相對「維持現有部位」為正；四折 Q1 不得為負。
2. coverage floor、action distribution、turnover、每 action 的結果完整報出；不可用只交易少數事件掩蓋 hold。
3. D 必須打敗 inventory-only 與 shift null，才支持 H-D。
4. D+S 必須在未改變容量規則下穩定打敗 D，才支持 H-S。
5. 任一 gain 若落在 block-shift / vol-matched null p95 內，視為 NoGo；不因 oracle hindsight gap 而放行。

Phase 0 PASS 也只允許進入「env/action 實作 + 小型 PPO learning diagnostic」，不授權完整 PPO sweep 或交易宣稱。

## 7. 實作順序

1. 建立 `actionadv_probe.py --smoke`：載入與特徵／label／fold 幾何錨定，檢查 target 無 future observation、三 action 的 transition cost、reference continuation 及 null。
2. 先跑零 fit target audit：prevalence、action advantage 分布、turnover、oracle-vs-null、成本敏感度；若 action gap 本身不大於 null，直接停止。
3. 實作固定 HGB probe，跑 inner-val / DEV-heldout 三臂與 null；所有選點只在 inner-val。
4. 產出 `results_actionadv.tsv`、逐 action event 明細、report、closure；若 gate pass，再另立 PPO env campaign，不在本案直接訓練。

## 8. 強制原則對齊

| 原則 | 對齊 |
|---|---|
| P-RL-02 | ✓ inventory state 明列；實作時 assert 四欄全在 observation |
| P-RL-05 | ✓ 以 target position 而非 buy/sell/hold 指令語義建模 |
| P-RL-06 | ✓ transition 合法性由 action 定義與規則雙層自檢保證 |
| P-RL-10 / P-METHO-01 | ✓ 先作 action-advantage 可學性與 null gate，未過不投 PPO |
| L-IMB01 | ✓ natural / balanced MI 只作診斷，禁 resampling 製造資訊 |
| L-FT01 | ✓ 已消費 frozen test 永不重觸；另保留真正新鮮尾端 |
