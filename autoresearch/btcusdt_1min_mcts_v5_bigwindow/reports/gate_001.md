# Gate 001 — 序列聯合預檢（v5 全特徵 + window=60，D-sweep）

> **Decision: GateFail（紅燈）** — v5 全特徵聯集 + slide_window=60 序列，**仍無 1min 可交易訊號**。
> 不建議投入 Phase 2 的 V\*-shaping RL；前次 mcts_oracle root cause A（observation 缺訊號）**被序列感知方法證實並延伸**。

## 1. 假設與動機

前次 mcts_oracle 結案的 root cause A 是用 **per-bar 邊際 oracle-MI（0.0135）** 與 **slide_window=20 / v3+MTF** 量測。本 gate 用**序列感知的聯合方法**重測使用者假設：
> 「放大 slide_window（如 window_sizes 抬升 IC 一樣）+ v5 全特徵 + 序列模型，能撈出 per-bar 看不到的時序訊號。」

方法（與使用者議定，數學見工具 docstring）：
- 標籤 $y_t$ = dp_solver `best_target`（FLAT 起始 = 開倉決策），**只當標籤、不進輸入**。
- 輸入 $O_t$ = window=60 純過去 v5 特徵序列（無洩漏）。
- probe = MI 變分下界（Barber–Agakov）$I(O;y) \ge H(y) - CE_{val}$，與 RL actor 同函數類但拿最容易的 dense 監督訊號 → probe 為 **RL skill 上界**。
- 兩階段：GBDT（per-bar 聯合）→ tiny-Transformer（序列）。D ∈ {30,60,120,180,240,300}。
- **valid split 判定；test 1.75M bars 完全不動。**

## 2. 結果（valid split, 687k bars, majority=FLAT 51.3%）

| probe | D | MI_LB (nats) | acc | balanced_acc | OvR-AUC | sharpe_gross | sharpe_net | sig_p |
|---|---|---|---|---|---|---|---|---|
| GBDT | 30–300 | **−0.027 ~ −0.036** | ~0.51 | 0.387 | 0.577 | — | −130 | 1.00 |
| tinyTF | 30 | −0.055 | 0.454 | 0.388 | 0.570 | **−0.51** | −137 | 1.00 |
| tinyTF | 60 | −0.063 | 0.450 | 0.383 | 0.570 | −1.39 | −138 | 1.00 |
| tinyTF | 120 | −0.055 | 0.461 | 0.385 | 0.569 | −1.22 | −131 | 0.994 |
| tinyTF | 180 | −0.044 | 0.468 | 0.381 | 0.570 | −2.02 | −119 | 0.999 |
| tinyTF | 240 | −0.049 | 0.465 | 0.386 | 0.571 | −0.06 | −127 | 0.996 |
| tinyTF | 300 | −0.050 | 0.458 | 0.384 | 0.568 | −0.96 | −133 | 0.999 |

完整數據：[seq_joint_probe_results.tsv](seq_joint_probe_results.tsv)

## 3. 推理（P-RL 對齊）

改動類型：observation / 特徵（processor v5 + slide_window）→ 強制對齊 **P-RL-02**；本 gate 本質是 **P-RL-10（先論證 edge 存在）** 的直接檢定。

| 原則 | 對齊判讀 |
|---|---|
| **P-RL-02**（observation 充分性） | **未通過**：MI 下界全 D 全 probe < 0，序列觀察不含可重建最優動作的聯合資訊 |
| **P-RL-10**（edge 存在） | **未通過**：probe（RL skill 上界）gross Sharpe 已 ≤ 0、OOS acc < majority、不顯著 → 無 edge 證據 |

## 4. 完整診斷

1. **序列 ≤ per-bar**：tinyTF MI_LB（−0.05）比 GBDT（−0.03）更負、acc（0.45–0.47）低於 majority（0.51）。**放大窗口 + 序列模型沒有任何增量** → 直接證偽「序列/大窗口藏有 per-bar 看不到的訊號」。
2. **連 gross 都不賺**：`sharpe_gross ≈ −0.5 ~ −2`（扣費前）。faint OvR-AUC 0.57 是噪音級排序，無法轉成方向損益。net Sharpe −130 為過度交易（trade_rate ~0.12）疊加 50× 曝險費用拖累。
3. **過擬合簽名排除 capacity 不足**：train_ce < valid_ce（D=30 epoch0：0.96 vs 1.085）。模型有足夠容量擬合 train、但不泛化 → 訊號不存在，非模型太小（加大只會過擬合更兇）。
4. **跨 holding horizon 一致**：D 從 30（半小時）到 300（5 小時）結論不變 → 非單一尺度的時序錯配。
5. **與前次交叉驗證**：dp_solver 最優動作 FLAT 佔 51.3%，與 closure 的 majority 51.25% 一致 → 標籤計算正確。

## 5. 侷限（誠實標注）

- 單一 train/valid 固定分割（valid=2020Q4–2021）；non-stationarity 未以 walk-forward 涵蓋。
- 標籤為 dp_solver **精確最優動作**（3-class）——比「有方向 edge」嚴格。**未測軟標籤**（forward-return 正負號 / 大動作二元）→ 見 §6 候選。
- tinyTF 為 tiny（d=64, 2L）；但過擬合簽名已排除 capacity 為瓶頸。

## 6. 下一步候選（依價值排序）

1. **接受 root cause A 穩健、不投 RL**：v5 已窮盡 OHLC 衍生特徵（含頻域/小波/MTF/HLC3/microstructure）。gate 證實 OHLC 衍生 ≠ 足夠 → 轉向 closure 已建議的 **Tier 1 新資料模態**（order book L2 / on-chain netflow / cross-asset BTC.D, DXY），先過離線 gate 再投 RL。
2. **（廉價，可選）軟標籤 robustness**：把標籤換成 forward-return 正負號，測是否有 3-class 精確最優漏掉的弱方向 edge。若仍 ≤ majority → 紅燈鎖死。
3. **（低價值）更大 window（240/480）/ 更大 probe**：過擬合簽名已預示無效，但若要窮盡可各跑一點。

## Git Hash
（gate 啟動前 HEAD：見 commit log）
