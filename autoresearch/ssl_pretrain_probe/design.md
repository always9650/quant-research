# Design — ssl_pretrain_probe（自監督預訓練探針；價格內唯一未開方向）

> **假設**：saga 內所有序列模型探針（L-CAA09、tw LSTM、tinyTF gate_001、L-XDA01 C 臂）皆為 from-scratch 監督，
> 訓練樣本 ≤ 1,190 日；L-XDA01 定日線序列模型最小 train 窗 ≈ 750 日。本 campaign 檢驗：以 **4H bar 大語料**
> （860 USDT-M 永續含下市，wg6 已落地）做自監督預訓練，凍結 encoder 後於**同一日線 crypto 池標籤**（r5/cs5/pool5）
> 用同一 HGB 讀出，MI-LB 是否脫離 null。零 RL、零 frozen 讀取（dev ≤ 2024-12-10，OOS_START 2024-12-11 不動）。
> 非價格模態不再測（L-MG01 多次 DNS）。

## 預先登記（2026-09-04，不得事後改）

### 語料（Phase 0）
- 來源 `Datas/external/pit_universe/*_4h.parquet`（fapi USDT-M 永續 4h，含下市；roster 856 有 K 線）。
- **時間截斷**：只保留 bar close ≤ 2024-12-11 00:00 UTC（= dev 最後一日 2024-12-10 的決策點）；語料內 371 標的曾於 dev 上市。
- **折內截斷**：預訓練**逐折**進行——fold k 的 encoder 只看 bar close ≤ fold-k train 尾端（purge 5 日）的語料，
  避免 valid 折價格路徑（S1/S2）與未來報酬（S3）洩入表徵。三折 × 三目標 = 9 次預訓練。
- 特徵（每 4h bar 14 維，全部因果、symbol-agnostic）：ret1/ret6/ret30/ret120、vol30/vol120、tsmom30/tsmom120、
  rsi14、ma50_dist/ma200_dist、hl30、dd120、lqv_z（log quote-volume 120-bar z）。標準化用折內語料 median/MAD、clip ±5、NaN→0 + finite mask 通道。
- 視窗 T = 60 bars（10 日；與 r5 視界同量級）。encoder 嵌入 = 最後一個位置的 LayerNorm 隱狀態（d=64），三目標一致。
- PIT 審計（P0 report）：(a) 語料最大 close ≤ 截斷點；(b) 9 幣 4h 00:00 收盤 vs xasset 1d 收盤的日報酬相關（perp vs spot 基差說明）；
  (c) 特徵因果性截斷測試（同一 bar 特徵在序列截斷前後相同）；(d) 上市/下市計數（倖存者納入）。

### 預訓練目標（Phase 1，各一臂，同 encoder：Transformer d64、2 層、4 頭、ff 128、pre-norm、pos-emb T）
| 臂 | 目標 | 損失 |
|---|---|---|
| S1 | masked feature reconstruction：隨機遮 25% bar（learned mask token），重建被遮 bar 的 14 維標準化特徵 | MSE（僅被遮位置） |
| S2 | 對比學習：正對 = 同標的、視窗尾端相距 δ∈[1, T/2] 的相鄰窗；負對 = 批內其他標的（同標的者自分母剔除） | NT-Xent，τ=0.1，投影頭 64→64→32 |
| S3 | next-bar multi-horizon return 回歸（auxiliary）：未來 1/6/30 bar log return / (vol30·√h)，目標時間 ≤ 折截斷 | Huber |
訓練：每 epoch 均勻抽 60k 視窗、≤ 12 epoch、AdamW lr 1e-3 wd 1e-2、5% 標的留作 val 早停（patience 3）、seed = fold。
對照臂：A / A+（xasset 表格臂，同折同 seed 重跑）、**C = 同 encoder 同輸入 from-scratch 監督於 r5**（patience 12，L-XDA01）→ 凍結。

### 下游探針（沿用 `tools/xasset_daily/probe_three_arm.py` 讀出器）
- panel `7d`/shift 1、標籤 r5 / cs5 / pool5（定義不變：h=5、per-asset fold-train 三分位；pool = 日級符號）。
- 對 9 幣每個 panel 日 D：取 close ≤ D+1 00:00 UTC 的最後 T 根 4h bar → 凍結 encoder → 64 維嵌入 + asset one-hot → 同一 HGB
  （前 85% 擬合、後 15% 時序 temperature 校準）；pool 標籤用 9 幣嵌入均值。
- WF K=3 expanding（同 xasset 折界：valid 2021-01-01→2022-04-25 / 2022-04-26→2023-08-18 / 2023-08-19→2024-12-10），purge 5。
- null = label-roll refit 20 offsets、p95。**Go**（每臂）：同時 (i) mi_med > null p95、(ii) > +0.002 nats、(iii) > A+ + 0.002 nats，且多數折成立。
- 經濟天花板（僅資訊）：signal ∝ P(up)−P(down)、日再平衡、gross / taker-5bps+funding net Sharpe。

### 正控制
- **P1 tabular-flat**（合成標籤 = 0.6·tsmom20 + 0.4·rsi14/20 + noise，日線 own feats）：A/A+ 必解；S/C 臂資訊性（4h 序列可還原大部分）。
- **P2 跨資產×跨時間**（SPY.ret5[t−10] × sign(VIX regime)）：本 campaign encoder 為**單標的 4h 序列，結構上看不到 SPY/VIX**
  → 預登記為 **must-fail**（所有臂 ≤ null）；用來記錄「本 encoder 無橫向通道」，不作可學性證據。
- **P3 預訓練可學性**（新增）：在語料中植入隱藏 3 態 Markov regime g_t（平均停留 30 bar；drift ±0.3σ、vol ×{0.6,1,1.6}）。
  以植入語料重新預訓練 S1/S2/S3，凍結嵌入 → HGB 預測留出標的的 g_t（末 bar）。**通過 = MI-LB ≥ 0.10 nats 且 > null p95**
  ；不過 → 預訓練管線本身無效，P1 真標籤讀數不可判讀。

### 預測（凍結）
| 項 | 預測 |
|---|---|
| P-1 S1/S2 於 r5/cs5/pool5 | **落 null**（觀測無訊號的死因不因預訓練改變；L-XDA01/L-CAA09 同構） |
| P-2 S3 | ≈ null；若微正也 ≤ A+ + 0.002（4h 方向回歸 = 舊「方向 label」家族） |
| P-3 C from-scratch | ≈ xasset C（r5 −0.02、cs5 −0.004、pool5 深負） |
| P-4 P3 可學性控制 | S1/S2/S3 皆通過（≥ 0.10 nats）；S2 最高（regime = 相鄰窗共享量） |
| P-5 P2 | 全臂 must-fail |
若 P-1/P-2 不符（任一 S 臂過 Go）才是資訊 → 進 P2 消融。

### Phase 2 消融（僅 P1 任一臂過 Go）
語料規模（9 幣 only / top-50 / 全）、預訓練 epoch（3/12/30）、凍結 vs 微調（encoder lr 1e-4 全 fine-tune 於 r5）。單變因。

### STOP 檢查點
P0 完（語料 + PIT 審計 report）→ P1 完（三臂 + A/A+/C + P1/P2/P3 控制）→ P2。每點寫 report 後停。

## 紀律
單變因；code flag-gated（新工具獨立於 `tools/ssl_pretrain/`，不動既有 pipeline）；commit 分 code / spec / report；
探針不占 main.py 訓練槽；結案寫 closure.md + baseline L-SSL01 + MEMORY。

## 工具
`tools/ssl_pretrain/{build_corpus,pretrain,probe_ssl}.py`；語料 `Datas/external/ssl_pretrain/`（gitignored）。
