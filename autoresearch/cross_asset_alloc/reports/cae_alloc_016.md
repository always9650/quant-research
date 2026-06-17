# cae_alloc_016 — 連續日線時序窗（time_freq）3D→2D sweep + frozen 確認

## 1. 觸發

cae_015 已測「堆疊過去 K 個 **rebalance** 快照」（K∈{1,2,3}，稀疏、每 H=20 日一格）→ K=2 噪音內、
K=3 過擬合崩 → 結論「snapshot 充分」。本實驗改用更嚴謹的設定回答同一質疑：

> supervised input 目前是 2D（樣本, 109 特徵）單時點 snapshot，無顯式時間維。若改取每個
> (rebalance t, 標的 a) 樣本**最近 time_freq 個連續日線 bar** 的 V3 特徵列 → 3D（樣本, time_freq, feature）
> → **flatten 2D（樣本, time_freq×feature）** 餵 GBDT（單位=日線 bar，模仿真實 MultiTargetEnv 的 slide_window），
> 並放大窗長，Δ vs equal / valid IC 是否改善？

與 cae_015 差異：cae_015 堆疊**稀疏 rebalance 快照**（每 20 日一格）；本實驗堆疊**密集連續日線 bar**
（逐日，真正模仿 env 的 slide_window）。工具 `tools/universal_probe/alloc_b1_seqwin.py`（flag-free 離線 probe）。

## 2. 設計與協定

- sweep **time_freq ∈ {1, 5, 10, 20}**；time_freq=1 = 現況 snapshot（重現 cae_009 baseline）。
- 學習器 HistGradientBoostingRegressor（max_depth3/iter200/lr0.05/leaf40/l2=1，與 B1 同）。
- 協定沿用 cross_asset_alloc：walk-forward W=48 / V=6 滑動，方向固定 TSMOM，成本 crypto 2bps/equity 10bps，
  池 34 標的、2018 起，配置 w∝softmax(z/τ=1.5)，主 gate=equal-weight。
- flatten 順序 b0=最舊 … b{tf-1}=當前 bar，每 bar 109 特徵 → tf×109 + 3 xs 排名。
- 日線特徵來源：`alloc_a1_features.build_feature_panels()`（per-symbol V3 panel，reindex union 日曆 ffill）；
  從每 rebalance 日往前取 time_freq 個連續 bar 堆疊。複用 `softmax_weights/portfolio_from_weights/sharpe`。

## 3. 推理 — 對齊原則表（P-RL-02：observation/特徵）

本實驗改動 input 表徵維度（snapshot → 時序窗），觸發 **P-RL-02（Observation 必須完整）**。

| P-RL-02 要件 | 本實驗對齊 |
|---|---|
| `current_position` / `unrealized_pnl` / `entry_price` / `holding_duration` | **N/A — 非 RL env 路徑**：本 probe 為離線 supervised tilt，方向固定 TSMOM 規則、無持倉狀態決策，input 純為特徵→fwd_radj 回歸。四欄屬 `TradingEnvironment` 持倉決策語意，本載體不需要（cae_alloc 全線同口徑，見 L-CAA05）。 |
| 特徵維度改動須驗證資訊不退化 | 時序窗 = 在既有 109 V3 特徵上**沿時間軸複製堆疊**（不新增特徵語意），故 P-RL-02「obs 完整性」不退化；本實驗測的是「顯式時序維是否增訊號」，非移除特徵。 |

> 對 V3 多尺度特徵的先驗：BB_20 / Momentum_120 / MS_Return_[1,5,30,240,1440] 等已內建多 lookback，
> 時序訊號疑已被吸收 → 顯式堆疊連續 bar 預期只加冗餘相關特徵燒自由度（cae_015 同推理）。

## 4. 結果

### 4.1 walk-forward sweep（cae_alloc_016_seqwin_v3.tsv）

| time_freq | 特徵數 | 樣本數 | tilt Sharpe | equal | **Δ vs equal** | pooled valid IC | fold 勝率 |
|---|---|---|---|---|---|---|---|
| **1（snapshot，現況）** | 112 | 2290 | +1.110 | +0.994 | **+0.116** | −0.0313 | **62%** |
| 5 | 548 | 2290 | +1.041 | +0.994 | +0.046 | +0.0105 | 50% |
| 10 | 1093 | 2290 | +1.057 | +0.994 | +0.063 | +0.0264 | 56% |
| 20 | 2183 | 2290 | +1.026 | +0.994 | +0.032 | +0.0203 | 56% |

time_freq=1 重現 cae_009 baseline（Δ+0.116 ≈ cae_009 +0.128，sanity 過）。

### 4.2 frozen test（test≥2024-01，單次；+buy-and-hold 大盤對照）

| time_freq | 策略 | Sharpe | Sortino† | 年化% | MaxDD% | fold勝率 | Δ vs equal | 判定 |
|---|---|---|---|---|---|---|---|---|
| **1（winner）** | tilt | **+0.646** | +0.602 | +24.2 | −39.5 | 71% | **+0.129** | **★ GO** |
| 10（最佳 seq 候選） | tilt | +0.610 | +0.575 | +24.1 | −49.3 | 57% | +0.094 | **NoGo** |
| — | equal-TSMOM(gate) | +0.517 | +0.480 | +19.9 | −49.5 | — | — | — |
| — | **buy&hold 恆多等權(大盤)** | **+0.833** | +0.837 | +19.9 | **−28.9** | — | — | — |

† Sortino 用 target-0 下行偏差 `√(mean(min(0,r)²))`，與 cae_014 之口徑略異（cae_014 tilt Sortino 0.755），
但策略相對排序一致（buy&hold > tilt > equal）。tf=1 frozen 完整重現 cae_012/014 冠軍（tilt +0.646 vs cae_014 +0.645）
→ **harness 驗證通過**。

## 5. 判讀（noise floor 0.10 + 跨設定一致性）

1. **連續日線時序窗不加分，且一致地減分**：Δ 從 tf=1 的 +0.116 掉到 tf=5/10/20 的 +0.046/+0.063/+0.032，
   **三個 time_freq 全落 floor 0.10 以下**、fold 勝率從 62% 跌到 ≤56%。非單點：跨 5/10/20 一致下降（非 cherry-pick）。
2. **pooled valid IC 微正不轉化為 Sharpe edge**：tf>1 的 IC（+0.01~+0.026）雖比 snapshot 的 −0.031 略升，
   但仍遠在 ~0.05 天花板下，且**不轉化為更好的 tilt 表現**（Sharpe Δ 反降）→ 印證 L-CAA04「牆是訊號性質」。
3. **frozen 確認**：最佳 seq 候選 tf=10 在 frozen 跌到 Δ+0.094（**< floor**）、fold 勝率 57%、
   MaxDD 惡化到 −49.3%（vs snapshot −39.5%）→ **NoGo**。只有 snapshot（tf=1）守住 GO。
4. **特徵爆炸是減分主因**：tf=20 → 2183 特徵 / 2290 樣本（≈1:1）→ 嚴重過擬合，呼應 cae_015 K=3（330 特徵）崩。
5. **buy&hold caveat 不變**（L-CAA08）：所有設定下 buy&hold Sharpe 0.833 仍壓過 tilt → 多頭 regime beta 為王，
   時序窗無法改變這個結構性事實。

## 6. 決策

`Saturate`（input 表徵軸再次確認飽和，這次用密集連續日線 bar + frozen 雙重否證）。

**確證 cae_015 / L-CAA09 並強化**：不論「稀疏 rebalance 快照」（cae_015）或「密集連續日線 bar」（本實驗），
顯式時序窗在小資料 + V3 多尺度特徵下都只增過擬合、不破 Δ floor，且 frozen 不存活。
**GBDT 2D snapshot 與真實序列輸入在此問題上表徵等價**——表徵不是天花板，綁定約束 = signal 天花板 + regime cycle 數 + 小資料。
→ 忠實的序列 RL（LSTM/Transformer 吃 3D slide_window）**先驗無增量**（時序訊號已在特徵裡 + env 路徑未驗證 + 雙重否證）。

L-CAA09 擴充涵蓋本實驗證據（rebalance 快照 + 連續日線 bar 雙路徑 + frozen 確認）。

## 7. 下一步候選

- 本軸**封死**，不再探索 input 時序表徵（snapshot 充分已三證：cae_002 特徵豐富化 / cae_015 rebalance 快照 / cae_016 連續日線窗）。
- 真正未測的綁定約束仍是 closure.md §Open：熊市 regime（池內僅 1 個 2022 熊市）、成本壓測、第三 sleeve、point-in-time universe。
- 序列 RL 不投（先驗無增量）。
