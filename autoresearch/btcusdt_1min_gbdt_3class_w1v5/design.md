# design.md — BTCUSDT 1MIN 3-class × class_weight × 特徵集交互 probe（gbdt_3class 第三輪）

**狀態：FROZEN（2026-07-16，開跑前凍結；gate、fold 幾何、超參數、指標定義、近似替代規則不可事後修改）**

## 0. 目的與先驗預測

前兩輪分別關閉了兩條軸：L-3C02（v3 上 oversampling/reweighting = 純校準零資訊）、
L-3C03（v5-139 相對 v3-94 無新資訊，監督端不升級）。本輪為**使用者 2026-07-16
明示指令重開**，檢驗兩條 lesson 的**交集之外**是否存在交互項：

**使用者假說（本輪要檢驗的）**：v5 的 ResidualFeatures 等細節特徵在自然分佈下
被 flat 類主導的 loss 忽略；balanced weighting（W1）改變 loss landscape，讓 HGB
實際利用它們 → ±1 類**判別力**（非僅 recall）提升。即 W1 的作用在 v5 上
與在 v3 上不同 —— 交互項 ≠ 0。

**先驗預測（要被證偽的）**：

1. L-3C02 外推：W1 在 v5 上同樣只動校準——raw recall(+1) 大升（前輪 v3 上
   h1 10×、n_trades 37×），但 corrected 判別力（IC / MI / per-class AUC）不動
2. L-3C03 外推：v5 新維度無資訊，W1 再怎麼 reweight 也放大不出不存在的訊號
   → 交互項為 null
3. 若 corrected 判別力的交互項顯著為正且跨折一致 = 推翻兩條 lesson 的交集，
   重要發現

## 1. 2×2 設計（只新跑一臂 + 一次讀數補算重現）

| cell | 來源 | 新讀數欄 |
|------|------|---------|
| v3×W0 | 讀 `../btcusdt_1min_gbdt_3class/results.tsv`（arm W0） | 無（近似替代，見 §5.3） |
| v3×W1 | 讀同上（arm W1，前輪已跑，不重跑） | 無（近似替代） |
| v5×W0 | score_ic 等既有欄讀 `../btcusdt_1min_gbdt_3class_v5/results.tsv`（arm V5）；**新讀數欄由 V5W0R 重現補算**（見 §1.1） | 有（V5W0R） |
| **v5×W1** | **本輪唯一新實驗：5h × 3c × 4 折 = 60 cell**（arm 標籤 V5W1） | 有 |

標籤 / 幾何 / 超參數逐字凍結沿用前兩輪：y ∈ {−1,0,+1}，r_h = ln(C[t+h]/C[t])，
h ∈ {1,5,30,60,240}，c ∈ {5,7,10} bps（等號歸 0）；HGB（max_depth=4, max_iter=400,
lr=0.03, l2=5.0, min_samples_leaf=40, early_stopping=False, seed=42）不調參；
W1 = `compute_sample_weight("balanced")`（fit_arm 既有實作）；
v5 = `Datas/BTCUSDT_1min_v5.npy` 139 特徵 vintage（2026-07-15 驗收，勿重建）；
v5 fold 幾何 HEAD_DROP=3660 / DEV_END=2290888 / row offset=1340（`load_dev("v5")`
內建日曆 assert）；frozen test 2022+ 零接觸。

### 1.1 V5W0R 讀數補算重現（不是新實驗）

前兩輪 TSV 皆無本輪新讀數欄（§4）。GI-1/GI-3 需要 v5 側 W0 的新讀數
→ **重現跑 v5×W0 的 c=10 面（20 cell，arm 標籤 V5W0R）**，唯一目的 = 補算
新讀數欄。定位為 deterministic 重現而非重跑：同 seed 同幾何同資料，
**驗收 assert：V5W0R 的 score_ic 與前輪 V5 同 (h,c=10,fold) 逐 cell 一致
（|Δ| ≤ 1e-5，TSV 輸出 5 位小數應完全相同）**；任一 cell 不一致即中止並調查。
交互判準中 v5×W0 的 score_ic 等既有欄**仍以前輪 TSV 為 canonical**（兩者
已 assert 相等）。c=5/7 面不重現（GI gate 錨定 c=10；次要比較只用既有欄）。

## 2. 交互判準的計算形式

per-fold 配對（同折同 c）：

```
Δ_v5(m) = m(v5W1) − m(v5W0)          # 同折差
Δ_v3(m) = m(v3W1) − m(v3W0)          # 同折差
Δint(m) = Δ_v5(m) − Δ_v3(m)          # 交互項，per fold 一個值 → 4 折分佈
```

全部在 **prior-corrected 指標**上計算（Saerens 2002 機制沿用：
`p_adj(k) ∝ p(k) × π_ref(k) / π_train_eff(k)`，π_ref = 該折 train 自然頻率，
W0 恒等、W1 = (1/3,1/3,1/3)），校準稅剝離後比判別力。
AUC 類指標用 raw 機率（rank-based、prevalence-robust，不受校準位移影響，
直接測判別力）。

## 3. 本輪工具升級（pipeline P1/P2，隨 probe 交付，全部 flag-gated）

### P1：階層分解讀數（零額外 fit，從既有 3-class 機率導出；`--hier-metrics`）

分解 y 為幅度 × 方向兩通道：M = 1{y≠0}、D = sign(y)|M=1；
P(M) = P(+1)+P(−1)、P(D=+|M) = P(+1)/(P(+1)+P(−1))。每 cell 新增 4 欄
（**append 在 TSV 尾端，不改舊欄，向後相容**）：

| 欄 | 定義 | 機率 |
|----|------|------|
| `mi_lb_M` | binary H(M_te) − CE(M_te, P(M))，nats——幅度通道 | corrected |
| `mi_lb_D` | move bars（y_te≠0）上 H(D) − CE(D, P(D=+\|M))——方向通道 | corrected |
| `auc_ovr_p1` | AUC(1{y=+1}, p(+1)) | raw |
| `auc_ovr_m1` | AUC(1{y=−1}, p(−1)) | raw |

用意：假說主張「±1 類判別力提升」，必須落在 D 通道 / per-class AUC，
而非只有 M 通道的校準位移。

### P2：posctrl 修正（`--posctrl-strict`）

選欄 retry 條件加 **test 端非退化檢查**（test 折上三類皆存在），修 v5 輪
殘餘 3/15 NaN（test 端類別缺失）。預設關，`--pv v3` 預設行為 byte-identical。

### P3：臂放寬（`--allow-w1`）

`--pv v5` 現行 assert arms==["W0"]（L-3C02 關軸紀律）；加 flag 放寬允許
{W0, W1}，輸出 arm 標籤 V5W0R / V5W1。**不帶 flag 時行為不變**（assert 原樣）。

### P4：posctrl-only 模式（`--posctrl-only`）

只跑 phase 1 的 posctrl（受 --horizons/--thresholds/--folds 篩選）後結束，
供 P2 驗證 run 使用，不觸主網格。

## 4. Null / posctrl（沿用 + 驗證，不重跑 null）

- **Null 帶沿用 v5 輪 label-roll 校準**（同 X 同折；corrected 指標與 W0 同尺度，
  前輪已證 W1 corrected IC 與 W0 重合 Δ≤0.003 ≪ 折間 IQR）。引用值（c=10）：
  sic_null_p95 ≈ h1 0.013 / h5 0.011 / h30 0.029 / h60 0.026 / h240 0.068。
  交互判準是同折配對差，null 帶只用於絕對量級判讀（尤其 h240）。
- **不跑 junk 臂**：W1 vs W0 同維度（139 = 139），高維假象（L-KEMB-03）不適用
  ——2×2 交互對照本身即控制特徵集主效應。
- **posctrl 修正驗證 run**：`--pv v5 --posctrl-strict --posctrl-only`，
  fold 0 × {c=5, c=10} × 5h = 10 cell。驗收：前輪 3 個 NaN 格
  （(h1,c5)/(h5,c5)/(h5,c10)）修復後收回 ≈ ln3；非 NaN 格與前輪同量級。
  此 run 為工具驗證，非 gate。

## 5. 預登記 gate（錨定 c=10；cell = h，共 5）

### 5.1 主假說判準（GI-1/2/3 三條全過才算交互項成立）

- **GI-1（per-class AUC 交互）**：Δint((auc_ovr_p1 + auc_ovr_m1)/2) 的
  per-fold median > 0 且 Q1 > 0
- **GI-2（score IC 交互）**：Δint(score_ic corrected) 的 per-fold median > 0
  且 Q1 > 0（四 cell 全原生欄，唯一無近似的完整交互判準）
- **GI-3（方向通道特異性）**：Δ_v5(mi_lb_D corrected) 的 per-fold median > 0
  （v5 側內部差；v3 側無 D 通道讀數，不進 Δint——交互性由 GI-2 承擔，
  GI-3 驗證假說主張的「分類更準」確實落在 D 通道而非只有 M 通道校準位移）

### 5.2 經濟 gate 與 kill criteria

- **G3**：v5W1 argmax median net_bps > 0（§5.1 會計 = 逐筆固定 h 出場、
  10bps RT、n_trades < 50 → NaN=fail）；top-q 同額度與 E2 倉位跟隨
  （5bps×|Δpos|、r_1 流、窗末強平）兩端夾擊照報（非 gate）
- **K1（校準假象，先驗預測）**：raw recall(+1) 升（manipulation check——
  weighting 確實生效）但 GI-1/2/3 全不過 → **L-3C02 第三次確認，
  不平衡處理軸永久關閉、寫入 baseline 為終局**
- **K2（統計贏經濟死）**：GI 過但 G3 死 → 統計層工具性結論
  （W1×v5 供監督工作流），**不重開 RL**（根因 A 不變）

### 5.3 v3 側近似替代（預登記，差異與限制）

前兩輪 TSV 的 W0/W1 列無新讀數欄，v3 側以既有欄近似：

| GI | v5 側（原生） | v3 側（近似） | 限制 |
|----|--------------|--------------|------|
| GI-1 | (auc_ovr_p1+auc_ovr_m1)/2 | **macro_auc**（3 類 OvR 平均，raw） | 攙入 flat 類 AUC（1/3 權重）；若 W1 對 flat 類 AUC 有異向影響會汙染交互項。緩解：v5 側同時報 macro_auc 版 Δint 作同構 sanity（4 cell 同指標） |
| GI-2 | score_ic | score_ic | 無（原生） |
| GI-3 | mi_lb_D | **無**（不進 Δint） | v3 側 D 通道判別力以 Δ_v3(score_ic) ≈ 0（L-3C02 實測 ≤0.003）為既有事實引用，非重算 |

報告必須如實標註每條 GI 的近似成分。

### 5.4 輔助讀數（非 gate）

- **manipulation check**：v5W1 vs v5W0 的 raw recall(+1)、n_trades——W1 生效
  的證據（預期大升；「升」本身不構成任何判別力證據）
- **dose-response**：Δ_v5(recall_p1 raw) 應隨 flat 佔比單調（h1 最大、h240 趨零），
  與前輪 v3 上的單調型態對照
- **Q-R（Residual 假說直測）**：若 GI 有任何 h 過，對該 h 最佳折做家族
  permutation 歸因（V5W1 模型上 shuffle Residual 17 欄 / 其他家族），
  檢驗增益是否真來自 ResidualFeatures；GI 全不過則略（假說前提已死）
- c=5/7 全指標照報，列為次要比較（多重比較面不擴張）

## 6. 執行紀律

- 不動 frozen test；不調參；npy 不走 SQL；單一程序 sequential
- probe 改動 flag-gated（P1–P4），`--pv v3` 預設行為 byte-identical；走 /worktree
- 工具：`tools/feature_diagnostics/gbdt_3class_probe.py`（升級）+
  `tools/feature_diagnostics/gbdt_3class_w1v5_gate.py`（新，讀三個 TSV 出
  GI/G3/K 判定）
- 執行順序：posctrl 驗證 run → V5W0R（20 cell + 一致性 assert）→ v5W1 主網格
  （60 cell）→ gate → report
- commit 分層：code / design / results / report 拆開
- 產出：results.tsv（本目錄，V5W0R 20 + V5W1 60 = 80 列）→ report →
  closure（lessons 續 L-3C05+）→ baseline.md 與 research_tree 同步更新
- 預估：posctrl ~15min + V5W0R ~25min + 主網格 ~70min ≈ 2hr
