# design.md — BTCUSDT 1MIN 3-class 成本感知標籤 + oversampling HGB 監督 probe

**狀態：FROZEN（2026-07-14，開跑前凍結；gate、fold 幾何、超參數、指標定義不可事後修改）**

## 0. 目的與先驗預測

前輪 `btcusdt_1min_gbdt_wf`（PAPER.md，0/15 NoGo）刻意拒絕了 3-class 標籤
（理由：flat 類會主導）且未做任何不平衡處理。本輪回頭檢驗這條被拒絕的分支：
**3-class 成本感知標籤 + class-balanced weighting / oversampling，是否改變
IC / MI / 經濟判定？**

**先驗預測（要被證偽的）**：oversampling / reweighting 只改變機率校準與
operating point（±1 類 recall 上升、argmax 更願意出手），不創造 X 裡不存在的
資訊；prior 校正後 W1/W2 的 IC / MI 應與 W0 重合，三重 gate 判定不變（NoGo）。
若結果推翻此預測即為重要發現。

## 1. 標籤設計

y ∈ {−1, 0, +1}，r_h = ln(C[t+h]/C[t])，h ∈ {1, 5, 30, 60, 240}，
c ∈ {5, 7, 10} bps（門檻與執行成本解耦；執行成本固定 10bps round-trip）：

- **+1**：r_h > +c（嚴格不等）
- **−1**：r_h < −c（嚴格不等）
- **0**：|r_h| ≤ c（動作蓋不過成本；等號歸 0 類）

## 2. 三個處理臂（不平衡處理 = 唯一自變數）

| 臂 | 定義 | 實作 |
|----|------|------|
| W0 | 自然分佈（對照） | 直接 fit |
| W1 | class-balanced sample_weight | `compute_sample_weight("balanced", y)` |
| W2 | random oversampling 至三類等量 | numpy 有放回抽樣至 max class count，seed 42，concat 後 shuffle；**只作用於 fit** |

特徵固定全 94（等價前輪 arm A）；無特徵臂。模型 sklearn
`HistGradientBoostingClassifier`，超參數凍結同前輪（`max_depth=4, max_iter=400,
learning_rate=0.03, l2_regularization=5.0, min_samples_leaf=40,
early_stopping=False, random_state=42`），三臂共用、不調參。

## 3. 凍結資料與 fold 幾何（逐字沿用前輪）

- `Datas/BTCUSDT_1min_v3.npy` + `.txt`（欄 5: 起 94 特徵；col 4 = Close，僅用於標籤）
- HEAD_DROP=5000、DEV_END=2292228（frozen test 2022+ 零接觸，標籤不跨界）、
  TRAIN_LEN=460000、PURGE=1440、TEST_LEN=115000、STRIDE=570262、4 折 rolling
- 全網格：3 臂 × 5 h × 3 c × 4 折 = **180 cell**

## 4. 指標

### 4.1 Prior correction（校準稅的處理，跑前凍結）

W1/W2 的訓練加權使模型機率對「三類均勻」的虛構先驗校準；在自然分佈 test 上
CE 機械性膨脹 → raw MI_LB 被壓低，先天偏向「無資訊增益」。因此**雙報**：

- **raw 機率**：供 per-class recall / argmax operating point / 經濟讀數
  （校準扭曲正是 oversampling 的作用本體，這些指標就是要觀測它）
- **corrected 機率**：`p_adj(k) ∝ p(k) × π_ref(k) / π_train_eff(k)` 後
  renormalize。π_ref = **該折訓練集的自然類別頻率**（不碰 test 標籤）；
  π_train_eff：W0 = π_ref（校正為恒等）、W1/W2 = (1/3,1/3,1/3)。
  供跨臂 IC/MI 比較與 null 判定。

先驗預測的可檢驗形式：**corrected 後 W1/W2 的 score IC / MI_LB ≈ W0**。

### 4.2 指標清單（每 cell）

1. **score IC（主橋接指標）**：score = P(+1) − P(−1)（corrected 機率），對
   r_h 的 Spearman rank IC；raw 版另記一欄
2. **MI_LB（3-class）** = H(y_te) − CE（nats），raw 與 corrected 雙報，
   另報 corrected 佔 H(y_te) 百分比（三類邊際隨 h,c 不同，絕對值不跨 cell 比）
3. **macro-AUC（ovr，raw 機率）** + per-class precision / recall
   （argmax raw；±1 類 recall 即 oversampling 的預期作用點）
4. 類別分佈：flat_frac（train）、move_frac（test）

## 5. 經濟讀數

### 5.1 主讀數（G3 用；逐筆固定 h 出場 = 最保守執行會計）

pred = argmax(raw p)；pred ≠ 0 才進場、方向 = pred、固定 t+h 出場：
`net_bps = mean(sign × r_h) × 1e4 − 10`；報 n_trades。
**守衛：n_trades < 50 → net_bps 記 NaN，G3 視為 fail。**

### 5.2 次要讀數一：top-q 同額度比較（非 gate）

每臂取 |score|（corrected）最高的 n_top 根 bar（n_top = 該折 test 自然
move 數 = Σ1{|r_h|>c}），方向 = sign(score)，同公式計 net_topq_bps。
用意：三臂同出手次數下比選股品質，解耦「出手變多」與「選得變準」。

### 5.3 次要讀數二：E2 倉位跟隨（非 gate；最便宜執行會計，與 5.1 兩端夾擊）

- 倉位映射（hysteresis）：pred=+1 → 持多；pred=−1 → 持空；
  **pred=0 → 維持現有倉位**（平倉也是動作也要付費）；初始倉位 0
- 成本：**5bps × |Δposition|**（每邊 5bps；0→±1 = 5、±1→∓1 翻轉 = 10，
  與主讀數 10bps round-trip 刻度一致）；test 窗結束強制平倉並計出場成本
- P&L 走 r_1 流：`e2_gross_bps = Σ pos[t]·r_1[t] × 1e4`；
  `e2_net_bps = e2_gross − 5×Σ|Δpos|`；另報 switches（half-turns）、
  time-in-market、per-round-trip net
- **跨 c ∈ {5,7,10} 比較是 E2 的核心問題**：c 控制在場時間與倉位串長度，
  倉位會計下成本攤薄的動態是逐筆會計測不到的
- **預登記詮釋規則：E2 median > 0 而 G3 < 0 → 本輪仍 NoGo，但自動立案
  執行層 follow-up（該情境下 triple-barrier / 出場軸才有立案價值）**

## 6. Null 與 positive control（過了才有資格解讀）

- **Null**：label-roll × 20 偏移（滾 3-class y_train，自動保留邊際分佈），
  fast-HGB（同前輪 FAST_KW，cap 120k），**W0 × fold 0** 校準後套用全格；
  對 MI_LB（W0 下 corrected = raw）與 |score IC| 各取 p95（score IC null
  為零成本副產品，一併記錄）
- **Positive control**：隨機特徵 **tercile 洩漏**（三等分 → 平衡 3-class），
  full-spec HGB，須收回 MI_LB ≈ H(y) ≈ ln3 ≈ 1.099 nats

## 7. 預登記三重 gate（錨定 c=10bps；cell = (arm, h)）

GO 需三條全過：

- **G1**：score IC（corrected，median across folds）> 前輪同 h 的同折基準
  median。**基準 = 前輪 TSV（`autoresearch/btcusdt_1min_gbdt_wf/
  gbdt_wf_results.tsv`）arm A 的 per-fold `rank_ic`**——即連續標籤 HGB
  Regressor 的 rank IC（PAPER 的 +0.067 即此欄），與 c 無關、fold 幾何相同，
  逐折直接配對，不重跑。勿用任何凍結年代數字。
- **G2**：per-fold 差值（本輪 score IC − 前輪 rank_ic）的 Q1 > 0（跨折一致）
- **G3**：任一臂 across-fold median net_bps（§5.1 主讀數）> 0；NaN = fail

c=5/7 的所有指標照報，列為次要比較（多重比較面不擴張）。

## 8. 回答性問題（非 gate）

- **Q-A**：W1/W2 相對 W0 的 ±1 類 recall 提升多少？corrected IC/MI 是否同步
  提升（資訊增加）還是不動（只動校準）？
- **Q-B**：3-class score IC 與前輪連續標籤 Regressor 在同折的差異，哪個
  horizon 最大？
- **Q-C（E2）**：倉位跟隨會計 + 跨 c 比較下，成本攤薄是否改變「經濟層死」
  的量級判定（10× 缺口縮到幾×）？
- **輔助 dose-response 檢核（預登記預期）**：W1/W2 效果（Δrecall±1、
  Δn_trades）應隨 flat 佔比單調——h=1（flat ~87% @c=10）最大、h=240
  （flat ~10%）趨零。若不單調，需解釋。

## 9. 執行紀律

- 不動 frozen test；不調參；三臂同 seed；W2 oversample 只作用於 fit，
  所有指標在自然分佈的 test 折上計算
- 資料走 npy 不走 SQL；單一程序 sequential（無並行訓練）
- 工具：`tools/feature_diagnostics/gbdt_3class_probe.py`（fold 幾何 / null /
  posctrl 骨架複用 `gbdt_wf_probe.py`）；gate 判定器
  `tools/feature_diagnostics/gbdt_3class_gate.py`
- commit 分層：工具 code / results / report 拆開
- 預估：180 cell + 15 格 null/posctrl 校準，約 2–4 小時
