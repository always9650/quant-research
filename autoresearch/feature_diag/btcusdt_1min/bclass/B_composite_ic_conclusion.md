# B 類延伸 — 複合因子 / XGBoost 二次組合能否把 OHLCV |IC| 推離單因子天花板？

> Config `btcusdt_1min` ｜ processor `v2`（B1 移除 Autocorr 後 70 特徵）｜ 2026-06-05
> Branch `feat/bclass-ic-mi-features`
> 工具 [tools/feature_diagnostics/ic_composite.py](../../../../tools/feature_diagnostics/ic_composite.py)
> 原始數據 `ic_composite.csv` / `ic_composite.md`
> rows: train 1,604,529 / valid 687,599 / test 1,752,300

## 任務與真實標竿

任務：「使 OHLCV |IC| > 0.03」，用兩個尚未試過的方法——(1) 深度特徵工程／複合因子、(2) XGBoost 二次組合。

**先釐清標竿**：B6+B8 後，**單因子早已過 0.03**——h=30 Test 有 11 個特徵 |IC|>0.03，最高 `RSI_100 = 0.0577`。所以「過 0.03」對單因子是已達成的門檻。本研究真正要回答的是：**組合／非線性能否把複合訊號推到「明顯高於最佳單因子（0.058）」**，亦即逼近過去定的 oracle-MI gate（~0.1）方向。三個 horizon（30/60/240）皆嚴格 **Train fit、Test 量測**，並回報 Train→Test 過擬合落差。

## 結論（一句話）

**兩種方法都能過 0.03，但都無法突破單因子天花板：XGBoost 非線性組合嚴重過擬合、OOS（~0.04）反而低於 RSI_100 單因子（0.058）；手工複合最多 +5%（0.058→0.061）且純為共線趨勢因子的分散化零頭。OHLCV 衍生特徵的 rank-IC 在 ~0.06 飽和——組合與非線性都打不破，實證背書「根因 A：observation 缺 edge」。**

## 數據（h=30 Test，Layer 1 gate horizon）

最佳單因子：`RSI_100` |IC| = **0.0577**

| 方法 | 訊號 | Train IC | Valid IC | **Test IC** | vs 最佳單因子 |
|---|---|---:|---:|---:|---:|
| **M2 XGBoost** | 全 70 特徵 | +0.1545 | +0.0409 | **+0.0376** | **−0.0201** ❌ |
| M2 XGBoost | top-15 | +0.1194 | +0.0390 | +0.0373 | −0.0204 ❌ |
| M2 Ridge(rank) | 全 70 特徵 | +0.0936 | +0.0344 | +0.0306 | −0.0271 ❌ |
| **M1 複合** | `RSI_100 + Regime_Trend_100`（符號對齊和）| — | — | **+0.0606** | **+0.0028** ✅(微) |
| M1 複合 | `rsi_ensemble`（RSI 20/50/100）| — | — | +0.0601 | +0.0024 |
| M1 複合 | `blend_aligned_top5` | — | — | +0.0600 | +0.0022 |
| M1 變換 | `tanh/sqrt/signed(RSI_100)` | — | — | +0.0577 | ±0.0000 |
| M1 複合 | `blend_aligned_top20`（含弱特徵）| — | — | +0.0479 | **−0.0098** ❌ |

橫跨 horizon 一致：

| horizon | 最佳單因子 | XGBoost(full) Test | M1 最佳複合 Test |
|---|---|---|---|
| h=30 | RSI_100 0.0577 | 0.0376（OOS↓）| rsi100+regimetrend100 **0.0606** |
| h=60 | RSI_100 0.0558 | 0.0378（OOS↓）| rsi100+regimetrend100 **0.0599** |
| h=240 | RSI_100 0.0384 | 0.0247（OOS↓）| best = tanh(RSI_100) **0.0384**（無增量）|

## 三個關鍵發現

1. **XGBoost 非線性組合是負結果（決定性）**：Train IC 0.15 vs Valid 0.04 vs Test 0.038 → **4× 過擬合**，且 Valid≈Test 確認 OOS ~0.04 穩定。三個 horizon 的 XGBoost OOS **全部低於最佳單因子**。精簡到 top-5/10/15 也救不起來。→ **這個 OHLCV 特徵空間沒有可被樹模型利用的非線性交互**；XGBoost 只是把噪音記進 Train。

2. **手工複合只有共線分散化的零頭**：最佳複合 = 兩個最強趨勢因子的符號對齊和；但 `RSI_100 vs Regime_Trend_100` Spearman 相關 = **0.704**（高度共線），`RSI_100 vs RSI_50` = 0.641。+0.0028（+5%）是兩個近重複趨勢估計子的去噪，**不是新訊號維度**。h=240 連這點增量都消失。

3. **加入弱特徵會稀釋 IC**：`blend_aligned_top20`（0.048）< `top5`（0.060）< 最佳單因子線。多即是少——印證特徵集的有效自由度極低，訊號全集中在「長窗趨勢/RSI」單一維度。

## 對主線研究的意義

- **OHLCV rank-IC 天花板 ≈ 0.06**，組合與非線性都打不破，距 oracle-MI gate（~0.1）仍有結構性差距。這直接背書 [[project_exposure_cost_axes_exhausted]] 的「根因 A：observation 缺 edge」——edge 瓶頸在**資料模態**，不在特徵工程手法。
- **不建議落地任何新核心特徵**：XGBoost meta-feature OOS 比 RSI_100 還差（不能加）；手工複合增量在雜訊內、且僅短 horizon 有、又與既有 RSI 家族高度共線（加了等於重複計權）。本研究是「**收**」而非「落地改 core processor」。
- **下一步方向不變**：把資源投在新資料模態（order-flow / Kronos / 跨市場 basis），先過離線 oracle-MI gate ~0.1 再投 RL；OHLCV 純特徵組合軸可標飽和。

## 方法學備註

- 防前視：所有符號／權重／模型只用 Train 擬合；複合的 sign-align 取自 Train IC 符號。
- XGBoost：400 trees / depth 4 / lr 0.03 / subsample+colsample 0.7 / reg_lambda 5 / min_child_weight 50（已偏保守仍過擬合）。Ridge 跑在 rank 標準化特徵上作線性組合對照。
- macOS 需 `brew install libomp` 才能載入 xgboost；腳本另含 sklearn HistGradientBoosting fallback。
