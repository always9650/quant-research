# BTC 1MIN × HGB Walk-Forward 監督式 probe — 預登記設計（開跑前凍結）

> 日期：2026-07-09（開跑前寫入並凍結；此後不得修改判準）
> 性質：Layer 1 離線 probe，不涉及 RL 訓練
> 上游：`feature_diag/btcusdt_1min/stat_tests/{feature_stability_report.md, ablation_plan.md}`、
> `feature_diag/btcusdt_1min/v3_feature_spec.md`、`feature_diag/btcusdt_1min/bclass/ic_composite.md`（對照）、
> `btcusdt_1min_mcts_v5_bigwindow/reports/gate_002.md`（walk-forward 先例）、
> `feature_diag/tw_1min_featfilter/PAPER.md` §4.3 T003（兩階段 MI 分解先例）

## 0. 研究問題

「OHLCV 衍生特徵的方向 rank-IC 在 ~0.06 飽和」這一負結論，在三項方法學修正下是否仍成立：
(1) DataProcessor v3 特徵集（94 特徵，B 類 audit 後）取代舊 v2
(2) Walk-forward 4 折 rolling 切分取代單一固定切分
(3) 成本感知標籤（|forward return| > 成本門檻才算有效訊號）+ 兩階段 activity/direction 分解

## 1. 資料（凍結）

- cache：`Datas/BTCUSDT_1min_v3.npy`（99 欄 = Date + OHLC + 94 特徵；配對 `.txt` 欄位清單）
- **特徵矩陣 = 94 特徵欄**；`Open/High/Low/Close` 四欄排除（未正規化原始價格，非平穩）；
  `Close` 只用於標籤計算
- 不重跑 process2npy / 不 force_raw：v3 正規化為 rolling zscore(100)，因果、跨 fold 無洩漏
- **頭部棄置 5000 bars**（v3 spec：warmup ffill 非真實區）
- **dev = row [5000, 2292228)**，即 2017-08-20 17:00 ～ 2021-12-31 23:59 UTC（2,287,228 bars）
- **frozen test（Date ≥ 2022-01-01 UTC，row ≥ 2292228）完全不接觸**：程式不讀取任何該區 row；
  dev 尾端 lookahead 不足 h 的 row 直接丟棄（標籤不跨入 test）

## 2. 三臂（沿用 ablation_plan.md，drop 清單照抄）

| 臂 | n_feat | 定義 |
|----|-------|------|
| A | 94 | 全集（對照組，唯一基準） |
| B | 47 | h5∩h30∩h60 stable 核心集（drop 47 欄，清單 = `ablation_plan.md` §B 臂全文） |
| C | 91 | 僅剔 `BB_Width_{20,50,100}` |

B 臂 drop 清單（47 欄，凍結）：
`BB_Width_20, BB_Width_50, BB_Width_100, RSI_Momentum_20, Momentum_Acceleration, BB_Position_Momentum_20, BB_Position_Momentum_50, BB_Position_Momentum_100, Volatility_Ratio, Momentum_Bear_Regime, Low_Position_vH20, Low_Position_20, MA_Distance_20, MA_Distance_50, Open_Position_vH100, Low_Position_vH100, Low_Position_100, MA_Distance_100, HL_Gap, Upper_Shadow, Lower_Shadow, Body, Gap_Volatility, Skew_State_20, Kurt_State_20, Skew_State_50, Kurt_State_50, Skew_State_100, Kurt_State_100, HL_Gap_x_Hurst, Regime_VolHigh_20, Regime_VolHigh_50, Regime_VolHigh_100, Skew_HLC3_State_20, Kurt_HLC3_State_20, Skew_HLC3_State_50, Kurt_HLC3_State_50, Skew_HLC3_State_100, Kurt_HLC3_State_100, MS_Range_1, MS_Range_5, MS_Range_30, MS_Range_240, MS_Range_1440, weekday, hour, minute`

## 3. Horizon 與 off-spec 標註

`h ∈ {1, 5, 30, 60, 240}` bars。**B 臂在 h=1 與 h=240 標 `off_spec=true`**（47 集由
h5∩h30∩h60 定義，h1/h240 不在定義域；h=240 從未進 stability battery）——照跑但
結果表與報告明確標註，解讀為「固定子集跨 horizon 泛化檢驗」而非對 B 臂的公平評估。

## 4. Walk-forward fold 幾何（凍結；rolling 非 expanding）

train = 460,000 bars / purge+embargo = 1,440 bars / test = 115,000 bars / stride = 570,262。

| fold | train rows [起,迄) | train 期間（UTC） | test rows [起,迄) | test 期間（UTC） |
|------|-------------------|------------------|------------------|------------------|
| 0 | [5000, 465000) | 2017-08-20 17:00 ～ 2018-07-08 20:30 | [466440, 581440) | 2018-07-09 20:31 ～ 2018-09-27 17:10 |
| 1 | [575262, 1035262) | 2018-09-23 10:13 ～ 2019-08-10 00:23 | [1036702, 1151702) | 2019-08-11 00:24 ～ 2019-10-30 05:03 |
| 2 | [1145524, 1605524) | 2019-10-25 22:06 ～ 2020-09-10 04:10 | [1606964, 1721964) | 2020-09-11 04:11 ～ 2020-11-30 00:50 |
| 3 | [1715786, 2175786) | 2020-11-25 17:53 ～ 2021-10-12 03:17 | [2177226, 2292226) | 2021-10-13 03:18 ～ 2021-12-31 23:57 |

- rolling（固定 train 長度）而非 expanding：避免樣本量效應混入 fold 間差異，IQR 才能解讀為 regime 不確定性
- purge+embargo 1440 bar > 最長 h=240，涵蓋標籤重疊
- 標籤 lookahead 一律限制在 dev 內：`t + h ≥ 2292228` 的 row 丟棄（fold 3 test 尾端每 horizon 各損失 h 個 row）
- 所有指標報 **median ± IQR across 4 folds**，不報單一數字

## 5. 標籤與兩階段分解（凍結）

forward log-return：`r_h(t) = log(Close[t+h] / Close[t])`；成本門檻 `c ∈ {5, 7, 10} bps`（1bp = 1e-4）：

```
y_activity  = 1{ |r_h| > c }                     # 全列，二元
y_direction = 1{ r_h > 0 }，僅在 |r_h| > c 子集   # 條件於 move，二元
```

- activity 層與 direction|move 層**分開訓練、分開報數**（沿用 tw_1min_featfilter T003）；不做 3-class
- 每個 (arm, horizon, threshold, fold) 格子必輸出 `move_frac`（test 集 y_activity 均值）

## 6. 模型（凍結；三臂共用、不調參）

sklearn `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`（不裝 LightGBM）：

```
max_depth=4, max_iter=400, learning_rate=0.03,
l2_regularization=5, min_samples_leaf=40,
early_stopping=False, random_state=42
```

- **Regressor**（連續 `r_h` 為目標）→ composite 分數，供 IC / Rank IC。與 threshold 無關 →
  每 (arm, h, fold) fit 一次，數值複製到該格子的 3 個 threshold row
- **Classifier × 2**（activity 全列 / direction 限 move 子集）→ AUC / MI / net_bps，每 (arm, h, c, fold) 各一

## 7. 指標定義（凍結）

| 指標 | 對象 | 定義 |
|------|------|------|
| `ic` | 連續 r_h | Pearson(regressor 預測, r_h)，fold test rows |
| `rank_ic` | 連續 r_h | Spearman(regressor 預測, r_h)，**有號**（模型 fit 目標即 r_h，好模型應為正；跨 fold 變號自然懲罰） |
| `best_single_rank_ic` | 連續 r_h | 同一 fold test rows 上，全部 94 特徵各算 Spearman，取 **max \|Rank IC\|**（與臂無關，三臂 row 複製同值）；`best_single_name` 記名 |
| `auc_activity` | y_activity | ROC AUC，全列 test |
| `auc_direction` | y_direction | ROC AUC，test 的真實 move 子集 |
| `mi_activity` / `mi_direction` | 兩層各自 | Barber–Agakov 下界 `MI_LB = H(y_test) − CE(y_test, proba)`，nats |
| `net_bps` | 經濟判準 | 在 `P(move) > 0.5` 的 test bar 上，方向 = sign(P(up) − 0.5)，`net_bps = mean(sign × r_h) × 1e4 − 10`；**round-trip 成本固定 10bps，與 label 門檻 c 解耦**；無預測交易 bar → NaN |

## 8. Null 與 positive control（凍結）

鏡像 `tw_supervised_lstm_probe.null_band` 既有 harness：

- **label-roll null × 20 偏移**：train 標籤循環位移（等距 20 個 offset），特徵凍結，refit
  （fast-HGB：max_iter=60, lr=0.1, max_leaf_nodes=15, l2=1；null_cap=120k 抽樣），
  在真實 test 標籤上讀 MI_LB → 取 **p95**
- **成本控制**：null 只在 **arm A × fold 0** 對每個 (h, c) × 兩層計算（20 offsets × 15 格 × 2 層 = 600 次 fast refit）；
  其 p95 套用至同 (h, c) 的所有臂/fold row。論據：null 帶由 (n, 標籤 marginal, 模型規格) 決定，
  跨臂/fold 恆定；arm A = 最大特徵集 = null 帶最寬 = 最保守
- **positive control**：合成標籤 = 當列隨機特徵的中位數二值化（activity 層）/ move 子集同法（direction 層），
  arm A × fold 0 × 每 (h, c) × 兩層，full-spec HGB；MI_LB 應逼近 H(y)（balanced 時 ~ln2），
  證明 probe 在此 n 有 power
- MI「過 null」判定 = `MI_LB > max(mi_null_p95, 0)`（context 用，非主 gate）

## 9. 預登記主 gate（凍結，之後不得修改）

**單因子基準必須在同一批 fold 內重算**：每折各自計算全部 94 個特徵的 OOS Rank IC，
取 `max |Rank IC|` 為該折的 `best_single`。

> **主 gate — 三者缺一即 NoGo**（gate cell = (arm, horizon)；任一 cell 三條全過 → 該 cell GO）
> 1. HGB composite 的 walk-forward **median Rank IC > 同 fold 的 best_single median Rank IC**
> 2. `composite − best_single` 的 per-fold 差值，**IQR 不跨 0**（4 折差值的 Q1 > 0）
> 3. **`net_bps_per_predicted_trade` > 0**：該 cell 存在至少一個 c ∈ {5,7,10} 使
>    across-fold **median net_bps > 0**（報告記明是哪個 c）

- 條件 1、2 用 regressor 的有號 rank_ic（threshold 無關）；條件 3 用兩階段 classifier 的經濟讀數
- 全部 15 個 cell 無一通過 → campaign NoGo
- 歷史數字 `RSI_100 Test Rank IC = 0.0577` 僅作報告 context，**不是 gate**（v2 processor +
  固定切分 + 全 4M bars，三變數同時不同，直接比會得出假勝負）

## 10. 交付物

- `gbdt_wf_results.tsv`：180 列 = arm{A94,B47,C91} × h{1,5,30,60,240} × c{5,7,10} × fold{0..3}；
  欄位：`arm, n_feat, horizon, threshold_bps, fold, off_spec, move_frac, ic, rank_ic, best_single_rank_ic, best_single_name, auc_activity, auc_direction, mi_activity, mi_direction, mi_null_p95, mi_posctrl, net_bps`
- `reports/gbdt_wf_001.md`、`research_tree.md`（含 backlog：v3 核心家族長窗延伸
  RSI_256/512/1024、Regime_Trend_1024 未掃過）、`closure.md`（收斂時）
- 程式碼：`tools/feature_diagnostics/gbdt_wf_probe.py`（新檔，不動既有 Layer 1 工具）

## 11. 誠實預期（開跑前寫下）

前置證據強烈指向 NoGo（`bclass/ic_composite.md`：XGB 70 特徵 Test Rank IC 0.0376 <
單因子 0.0577，4× Train 過擬合；gate_002：walk-forward 修正悲觀但 gross ≪ 成本）。
本輪真正新的是成本感知標籤 + 兩階段分解：若結果為「activity 可預測、direction 不可預測」
（residual_vol_ic 同構），即為乾淨負結果，直接寫 closure，不搶救。
