# uni_004 — Phase A2（G2）：zero-shot universality，leave-one-symbol-out

> 日期：2026-06-11　|　decision：**Keep（G2 PASS——但載體是規則，GBDT 無增量）**
> 工具：`tools/universal_probe/loso_probe.py`　|　per-fold 全表：[uni_004_g2_loso.tsv](uni_004_g2_loso.tsv)

## 1. 假設與 Gate

design.md §2 G2：跨標的存在結構性通則 ⟺ K−1 標的訓練可 zero-shot 轉移到第 K 標的。
Gate：held-out net@maker>0 於 ≥5/9 標的 + transfer_ratio ≥ 0.7。

## 2. 方法

- 4H 主力（Q1）；**dev only**（< 2024-12-11），OOS 完全不碰（Q2）。
- 特徵（Q4）：vol-scaled multi-horizon returns（24h…90d）+ vol ratio + range position + MA distance（純 OHLC、unitless）。標籤 = 未來 24h 方向（binary GBDT）。
- WF 4 folds（valid 鋪滿 2021-01→2024-12，train = 起點→valid−purge 546 bars）。
- 三臂同一 eval grid（stride 24h，turnover cost 口徑同 G1）：
  **loso**（8 標的訓練）/ **inuniv**（9 標的含自身，posCtrl）/ **rule**（`sign(vsr_42)` ≈ L=168h TSMOM，零參數）。
- Null（L-KEMB-02 強化版）：24 個 circular-shift offset 的 **pooled** null 分布（per-fold null 僅參考——單 fold 數百 bets 噪音 ±150bps，pooled 才是與 real 同口徑）。

## 3. 結果

**形式 gate：PASS**——held-out net@maker median > 0：**8/9 標的**（唯 TRX −1.5）；transfer_ratio = **1.589**（loso +11.07 vs inuniv +6.97 pooled breakeven）≥ 0.7。

但三臂對照揭露更重要的結構：

| 臂 | pooled breakeven (bps) | vs 24-offset pooled null | 判定 |
|---|---|---|---|
| GBDT loso | +11.07 | null min/med/max = −12.3/−0.8/**+14.1** → percentile 0.88 | **未脫離噪音帶**（p≈0.12 單尾） |
| GBDT inuniv（posCtrl） | +6.97 | 更弱 | 含自身資料反而退步 |
| **rule `sign(vsr_42)`** | **+44.52** | （同族已過 G1 全歷史 4-fold + 四檢查 + beta 剔除） | **8/9 標的正，4× 於 GBDT** |

輔助觀察：GBDT 兩臂 MI_LB 全負（機率失準，與 kronos probe 同形態）；transfer_ratio>1（loso 優於 inuniv）= 含 held-out 自身歷史反而引入 per-symbol 過擬合噪音——通用成分才是可學的主成分。

## 4. 結論（誠實版）

1. **Zero-shot universality 成立，且以最強形式成立**：載體是**零參數規則**（無訓練 = 按構造完美轉移），在從未「見過」任何標的下 8/9 正。ML 的 LOSO 形式 gate 同樣通過，但其邊際完全被規則涵蓋。
2. **GBDT 在這些特徵上無可學增量**：+11 vs 規則 +44（同 grid 同成本），且未脫離自身 null 帶。與 [[project-ohlcv-composite-ic-ceiling]]（組合/非線性打不破單因子）跨 campaign 一致——這次在 4H 跨標的設定下複現。
3. 對後續的含義：**A4 特化與任何 Phase B 載體應以規則族為核心**；ML 層只在引入新資訊模態時才值得重試（L-KEMB-01 同訓）。

## 5. Caveats

- 規則 +44.52 的「null 裁決」繼承自 G1（全歷史、breakeven 數百 bps margin、四檢查、beta 剔除），本報告未對 rule 臂重算 24-offset null；其 margin 與 G1 一致性使誤判風險低。
- TRX 連續兩 gate 偏弱（G1 per-sym 多次負、G2 唯一負）——G3/A4 中觀察是否該從 universe 降權。
- dev 期 2021-2024 的 edge（+44）明顯低於全歷史（G1 L=168/H=4 = +26.6 net 但含 2017-2019 肥年；口徑不同勿直比），時代衰減方向與 uni_003 一致：慢速尚健在。
