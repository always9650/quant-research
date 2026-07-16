# design.md — BTCUSDT 1MIN 動作型標籤（含平倉類）× 特徵集 probe（gbdt_3class 第四輪）

**狀態：FROZEN（2026-07-16，開跑前凍結；標籤定義、gate、fold 幾何、超參數、指標定義、E2 映射不可事後修改）**

## 0. 目的與先驗預測

前三輪關閉了不平衡處理（L-3C02/05）與特徵表徵 v5（L-3C03）兩軸，但確立
**標籤形態軸是監督端唯一有真統計增益的軸**（L-3C01：3-class robust label 破
連續回歸天花板）。前三輪 E2 倉位跟隨會計的 hysteresis 映射強制
time-in-market ≈ 100%（pred=0 → 維持倉位，模型無主動離場自由度）。

**本輪假說**：顯式「平倉」類補上 3C 缺失的出場自由度——若出場時機含獨立資訊，
統計層（出場通道判別力）與經濟層（E2 tim 下降、per-round-trip 成本結構改變）
應同時受益。

**先驗預測（要被證偽的）**：

1. L-3C01 延伸：標籤形態軸可能再給統計層小增益，但根因 A（觀測缺 edge）下,
   平倉類的出場資訊**與進場同源**（同一 r_h 的不同門檻化——見 §1 推導，此點
   在標籤構造上即為真；問題只剩「中幅度 band 的判別力是否超出 null」）
2. 經濟層：E2 的 tim 會機械性下降，但 net 轉正才是判準——七連敗先驗下 NoGo
   機率高；E2 結構性改善（tim↓、per-rt↑）而 net 仍負 → 只記錄，不自動立案
   （前兩輪邊界格已降級，需 median>0 級證據才立案）

## 1. 標籤定義（議定項 #1，凍結）

**選定方案：(a)≡(c) 的收斂形式——r_h 雙門檻量化，零路徑依賴、零洩漏。**

推導：位置條件標籤（方案 a）的三個假想狀態子問題各為 r_h 的單門檻化——
flat: {開多 r_h>+c / 開空 r_h<−c / 不動}（= 3C）；long: {平 r_h<−ε / 續持}；
short: {平 r_h>+ε / 續持}。三個子問題的資訊聯集 = r_h 在切點
{−c, −ε, +ε, +c} 上的量化。故單一 multiclass 模型學此量化 = 方案 (a) 的
無路徑依賴等價實現，同時就是方案 (c) 的具體化——「平倉 vs 續持的分界」
即內門檻 ε。方案 (b)（自洽模擬 / DP oracle）依 MCTS oracle NoGo 先驗
（L-MO11–16：oracle 型標籤 + 路徑依賴 + 洩漏風險）剔除。

**內門檻 ε = c/2（凍結）**。理由：進場須跨全 round-trip 成本（label 門檻 c
本即成本感知門檻），出場只付單邊 → 出場值得門檻 = 進場之半；對所有 c
scale-invariant 且非退化；等號歸內側（與 3C「等號歸 0」慣例一致）。

**5C（整數編碼；符號 = sign(r_h)，|2| = 進場級，|1| = 出場級）**：

| code | 語意 | 條件 |
|------|------|------|
| +2 | 買多（開/翻多） | r_h > +c |
| +1 | 平空（中幅度上行） | +c/2 < r_h ≤ +c |
| 0 | 不動 | \|r_h\| ≤ c/2 |
| −1 | 平多（中幅度下行） | −c ≤ r_h < −c/2 |
| −2 | 買空（開/翻空） | r_h < −c |

**4C（平倉不分方向 = 5C 的 ±1 bin 合併）**：

| code | 語意 | 條件 |
|------|------|------|
| +2 | 買多 | r_h > +c |
| 1 | 平倉 | c/2 < \|r_h\| ≤ c |
| 0 | 不動 | \|r_h\| ≤ c/2 |
| −2 | 買空 | r_h < −c |

與 3C 的可比性：**外圈 bin（±2）與 3C 的 ±1 逐字相同**（r_h 對 ±c 嚴格
不等）；3C 的 0 類被切成內圈 2–3 類。4C vs 5C 對照 = 出場類「方向無關 vs
方向感知」的資訊差。r_h = ln(C[t+h]/C[t])，h ∈ {1, 5, 30, 60}（剔 240，
前輪唯一貼 null 帶的 h，L-3C03）。

## 2. score 與橋接指標（議定項 #2，凍結）

- **主 score = P(+2) − P(−2)**（corrected；W0 下恒等 = raw）。平倉類機率
  不進主 score → 與 3C score = P(+1)−P(−1) 完全同構，G1/G2 逐折直接配對。
- **score_ic_full（5C 專屬次要欄）**：score_full = P(+2) + 0.5·P(+1) −
  0.5·P(−1) − P(−2) 對 r_h 的 Spearman IC。檢驗中幅度 bin 機率是否含
  超出主 score 的方向資訊。4C / 3C 列記 nan。
- 出場通道判別力不進 score，由階層分解 X 通道承擔（§4）。

## 3. 2×2 設計與網格（議定項 #4 瘦身，凍結）

操作變因 = 標籤形態 {4C, 5C} × 特徵集 {v3-94, v5-139}；臂 = W0 only
（L-3C05 終局關閉 weighting 軸）。3C 基準不重跑：v3 側讀 round-1 TSV
（arm W0）、v5 側讀 round-2 TSV（arm V5）。

**c 面瘦身**：c ∈ {5, 10, 20} bps（剔 7 與 15——7 與 5/10 過近零增量；
15 無錨定作用；{5,10,20} 保 4× 跨距供 E2 dose-response）。
**gate 錨定 c=10**（三輪連續性）；c=5/20 為次要面、**只跑 v3**
（L-3C03：v5 監督端無新資訊，v5 只留錨定面驗交互）。

| 面 | cells |
|----|-------|
| 錨定面：c=10 × {4C,5C} × {v3,v5} × 4h × 4 折 | 64 |
| c 面：c ∈ {5,20} × {4C,5C} × v3 × 4h × 4 折 | 64 |
| 3C baseline 補跑：c=20 × 3C × v3 × 4h × 4 折（c=5/10 讀舊 TSV） | 16 |
| **合計新 fit** | **144** |

arm 標籤（單一 TSV 內區分）：`4CV3 / 5CV3 / 4CV5 / 5CV5 / 3CV3`。

## 4. 凍結沿用 + 指標擴充

**逐字沿用**：fold 幾何（v3: HEAD_DROP=5000 / DEV_END=2292228；v5:
3660 / 2290888 / offset 1340 + `load_dev("v5")` 日曆 assert；TRAIN_LEN=460000
/ PURGE=1440 / TEST_LEN=115000 / STRIDE=570262 / 4 折）；HGB 凍結超參數
（max_depth=4, max_iter=400, lr=0.03, l2=5.0, min_samples_leaf=40, seed=42）；
frozen test 2022+ 零接觸；v5 = 139 特徵 vintage（2026-07-15，勿重建）；
prior correction = Saerens 2002 一般 K 類形式（W0 下恒等，機制保留）。

**K 類指標**：MI_LB = H(y)−CE（K 類 log_loss）；macro-AUC（K 類 OvR）；
per-class recall/prec（±2 與 0 類沿用舊欄語意；出場類記 `recall_cl`/`prec_cl`，
5C 為兩出場類平均）。**絕對 MI 不跨 form 比**（H(y) 不同）。

**階層分解擴充（--hier-metrics，凍結定義）**：

| 欄 | 定義 | 與 3C 可比性 |
|----|------|------------|
| `mi_lb_M` | M = 1{y=±2}，P(M)=P(+2)+P(−2)，binary MI（corrected） | 直接可比（外圈 bin 相同） |
| `mi_lb_D` | 進場方向：y=±2 bars 上 sign 的 binary MI | 直接可比 |
| `auc_ovr_p1`/`auc_ovr_m1` | AUC(1{y=+2}, p(+2)) / AUC(1{y=−2}, p(−2))（raw） | 直接可比 |
| **`mi_lb_X`（新，本輪主讀數）** | 內圈 bars（y∈{0,±1}/{0,1}）上「出場 vs 不動」binary MI：X = 1{y=出場類}，P(X)=P(出場)/(P(出場)+P(0))（corrected） | 3C 無此通道（假說本體） |
| `mi_lb_XD`（新，5C 專屬） | 出場 bars 上 平多 vs 平空 binary MI | 4C/3C 記 nan |
| `auc_cl`（新） | 出場類 OvR AUC（5C = 兩類平均，raw） | 3C 記 nan |
| `close_pred_frac`（新） | argmax 落在出場類的 test bar 比例 | operating-point sanity |

## 5. 經濟讀數與 E2 會計改寫（議定項 #3，凍結）

### 5.1 argmax 逐筆（橋接讀數，非本輪主 gate）

進場條件改 **\|pred\| = 2**（僅進場類觸發），固定 t+h 出場、10bps RT、
n_trades < 50 → NaN。與前三輪 net_bps 逐字同構可比。top-q 同額度照舊
（score 主定義、n_top = 自然 \|r_h\|>c 數）。

### 5.2 E2 倉位跟隨（**本輪主經濟 gate 載體**）

映射（凍結；成本 5bps × \|Δpos\| 同前、窗末強平同前、P&L 走 r_1 流同前）：

| pred | 效果 |
|------|------|
| +2 / −2 | 建/翻倉至 +1 / −1 |
| 0 | 維持現倉（hysteresis 同前三輪） |
| 平倉（4C code 1） | 強制歸零；**flat 時 = no-op（Δpos=0 零成本），不另設懲罰** |
| 平多（5C −1） | pos=+1 時歸零；**否則視同不動**（維持現倉） |
| 平空（5C +1） | pos=−1 時歸零；否則視同不動 |

新欄：`e2_rt_net` = e2_net / (switches/2)（per-round-trip net，switches<2
→ nan）。3C 對照的 e2 欄自前輪 TSV 同 (pv,h,c) 讀取（c=20 自本輪 3CV3）。

### 5.3 operating-point sanity（凍結詮釋規則）

某 (form,pv) 的 `close_pred_frac` 錨定面 median < 0.5% → 判「argmax 從不
出場」：該 form 的 E2 與 3C hysteresis 機械等價，經濟差異讀為 null，
假說只剩機率層讀數（GX）可答。此情形寫入報告，不構成任何 gate 通過。

## 6. Null 與 positive control（新 label 空間全部重校準）

- **Null**：label-roll × 20（滾 K 類 y_train，保留邊際），fast-HGB cap 120k，
  fold 0；**per (pv, form, h, c) 逐格重校準**（前三輪 3C 數字不可沿用）。
  副產品零成本擴充：同批 null fits 上同時取 \|score IC\|、MI_LB **與
  mi_lb_X** 的 p95 → 新欄 `x_null_p95`（GX 的判準線）。
  範圍：v3×{4C,5C}×{5,10,20}×4h + v5×{4C,5C}×{10}×4h + v3×3C×{20}×4h
  = 36 組。
- **Posctrl**：隨機特徵 **K-quantile 洩漏**（4C 四分位 / 5C 五分位 / 3C
  三分位），full-spec HGB，期望收回 MI_LB ≈ ln4 ≈ 1.386 / ln5 ≈ 1.609 /
  ln3 ≈ 1.099；`--posctrl-strict`（test 端非退化檢查）沿用 w1v5 P2
  （10/10 模板已無已知缺口）。錨定 c=10（3CV3 為 c=20）× fold 0 × 4h
  × 各 (pv,form) run。

## 7. 預登記 gate（議定項 #5，凍結；錨定 c=10；cell = (form,pv,h)，共 16）

- **G1（統計橋接）**：score_ic median（4 折）> 同 pv 3C 基準同 (h,c=10)
  median（v3 → round-1 W0；v5 → round-2 V5）
- **G2（跨折一致）**：per-fold Δ（本 form − 3C 基準）Q1 > 0
- **GX（出場資訊，本輪假說主判準）**：mi_lb_X median（4 折）> 該格
  `x_null_p95`
- **G3（經濟，本輪移錨到 E2）**：e2_net_bps median（4 折）> 0 且 4 折全
  finite。argmax net_bps 照報為橋接欄，不進 GO
- **GO = G1 ∧ G2 ∧ GX ∧ G3**

**Kill criteria（凍結）**：

- **K1（出場與進場同源，先驗確認）**：GX 0/16 且 G1+G2 無任何 cell 較 3C
  新增通過 → 動作型標籤軸（3C 以外的 label 形態細分）關閉，L-AL01 終局
- **K2（統計贏經濟死）**：GX 或 G1+G2 有 cell 過而 G3 全死 → 只更新監督
  工具性結論（出場通道供監督工作流），**不重開 RL**（根因 A 不變）
- **執行層 follow-up trigger（取代前兩輪邊界觀察慣例）**：任一錨定 cell
  E2 median > 0（4 折 finite）→ 自動立案執行層 follow-up。**結構性改善
  （tim↓ ≥20% 相對 3C 同格且 e2_rt_net median 改善）而 median net ≤ 0
  → 只記錄不立案**（前兩輪邊界格降級先例）

c=5/20 全指標照報，列次要比較（多重比較面不擴張；gate cells 16 已預先聲明）。

## 8. 回答性問題（非 gate）

- **Q-A**：mi_lb_X 集中在哪些 h？與「中幅度 band 樣本多寡」（h↑ band 質量↑）
  的機械關係如何分離？（讀數對 x_null_p95 已控樣本量）
- **Q-B**：5C vs 4C——出場方向感知（mi_lb_XD、score_ic_full）有無增量？
- **Q-C**：E2 跨 c ∈ {5,10,20}（v3 面）：出場自由度下 tim 與 per-rt net
  的 dose-response 型態 vs 3C hysteresis 的已知型態
- **Q-D**：v5 × 動作型標籤有無交互（錨定面 4 cell vs v3 同格）？
  先驗（L-3C03）= 無

## 9. 執行紀律

- 不動 frozen test；不調參；W0 only；npy 不走 SQL；單一程序 sequential
- probe 改動 flag-gated：`--label-form {3c,4c,5c}`（**不帶 flag = 舊行為
  byte-identical**；顯式帶 flag（含 3c）→ 新 TSV schema 附 AL 欄）；走
  /worktree；gate 工具新檔 `gbdt_actionlabel_gate.py`
- 執行順序：worktree 實作 + smoke（byte-identical 驗證 + 4C/5C 各 1 cell）
  → merge → 5 個 invocation sequential（4CV3 → 5CV3 → 4CV5 → 5CV5 →
  3CV3 backfill）→ gate → report
- commit 分層：design / code / results / report 拆開
- 產出：results.tsv（144 列 + AL 欄）→ report → closure（lessons 開
  **L-AL 系列**）→ baseline.md 與 Research_Tree 同步更新
- 預估：144 fit × ~75s ≈ 3h + null 36 組 ≈ 25min + posctrl ≈ 25min ≈ **4h**
