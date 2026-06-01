# Path B / OQ-29 — Cross-TF Oracle-MI Curve (4H start gate)

_Generated: 2026-06-01 (worktree `worktree/higher-tf-oracle-mi`)_

> phase3_decision.md §6 選 **Path B（高 TF 取樣，4H 起步）為主投**；§9 OQ-29 問
> 「4H oracle MI 是否介於 1MIN(0.0135) 與 1D(0.047) 之間」。本報告以泛化 TF 探針
> （`tools/mcts_oracle/oracle_mi_tf.py`）跑完整 TF 曲線回答，並決定 B campaign 的起始 TF。

方法：1MIN raw → resample TF → V4 features（V2 strong-core + V4 signed/frequency 家族，MTF off，
TF-適配 lookback）→ bounded-depth DP oracle（`dp_solver`, D=20 TF-bars）→
`mutual_info_classif(best_target_flat, feature)`（同 oracle_analyzer_1d，可比 L-MO07）+
forward-return Spearman IC。Split：train ≤ 2020-09-09 / valid / test ≥ 2022-01-01。

## §1 跨 TF Oracle-MI 曲線（valid split, D=20）

| TF | n_bars | n_valid | **best oracle MI** | lift vs 1MIN | best MI（V4 新家族）| max\|IC\|@h30 | 判定 |
|----|------:|------:|------:|:---:|------:|------:|---|
| 1h | 67,429 | 11,476 | 0.0132 | 0.98× | 0.0132 | 0.084 | insufficient |
| 4h | 16,874 | 2,873 | 0.0239 | 1.77× | 0.0178 | 0.093 | insufficient |
| 6h | 11,255 | 1,915 | 0.0390 | 2.89× | 0.0256 | 0.153 | borderline |
| **12h** | 5,630 | 957 | **0.0546** | 4.04× | 0.0212 | 0.169 | **Go ≥0.05** |
| **1D** | 2,816 | 478 | **0.0591** | 4.38× | 0.0591 | 0.318 | **Go ≥0.05** |

參考：1MIN oracle MI = 0.0135（L-MO01）；1D oracle MI = 0.047（L-MO07）。
本工具 1D = 0.0591（V4 vs L-MO07 用 V3，同數量級，工具一致性 OK）。

## §2 OQ-29 解答

✅ **4H MI = 0.0239，確實介於 1MIN(0.0135) 與 1D(0.047) 之間**；MI 隨 TF **單調上升**，
與 L-MO05-rev 的 IC 單調上升一致。**首次跨過 0.05 Go 門檻在 12h（0.0546），1D 達 0.0591。**

但出現決定性的張力：

> **沒有任何單一 TF 同時滿足「MI ≥ 0.05」與「樣本充足」。**
> - MI 跨門檻的 TF（12h n_valid=957 / 1D n_valid=478）→ phase3 §6 B1 的「n_train 過小 → 過擬合」風險直接命中。
> - 樣本充足的 TF（4h n=2873 / 6h n=1915）→ MI 僅 0.024 / 0.039（未達 / borderline）。

**phase3 建議的「4H 起步」MI 偏低（0.024，1.77×）**；資料顯示真正的 MI/樣本權衡甜蜜點偏向 **6h**
（MI 0.039、n_valid 1915、full dataset 11k bars 可訓）。

## §3 重要發現：V4 新家族在高 TF「復活」

V4 的 signed/frequency 家族在 1MIN 全面 no_power（feature_diag_report_v4.md），但隨 TF 升高轉強：

| TF | 該 TF 最強 oracle-MI 特徵 | 是否 V4 新家族 |
|----|---|:---:|
| 6h | Regime_Quadrant_100 (0.039) / **ATRNormReturn_20 (0.026)** | 第 2 名為新家族 |
| 1D | **Wavelet_D2 (0.0591, #1)** / Open_Position_vH100 (0.047) / **ATRNormReturn_5 (0.034)** | **#1 與 #3 為新家族** |

**1D 的單一最強 oracle-MI 特徵就是 V4 的 `Wavelet_D2`**。這精準驗證 L-MO12 的 TF-依賴性假設：
> 頻域/有號家族不是沒有訊號——是 **1MIN 取樣把它們的低頻 alpha 淹沒**；在 1D 取樣下，
> Wavelet/ATRNormReturn 成為最強特徵。**任務 1（V4 頻域家族）與任務 2（高 TF 取樣）在此交會。**

## §4 對 Path B 的決策建議

| 選項 | TF | MI | n_valid | RL 樣本 | 取捨 |
|---|---|---:|---:|---|---|
| A（phase3 原案）| 4h | 0.024 | 2,873 | ~16.8k bars | MI 未達標，不建議 |
| **B（建議起步）** | **6h** | 0.039 | 1,915 | ~11.2k bars | **MI/樣本最佳平衡**（borderline MI，但樣本仍可訓）|
| C（MI 優先）| 12h | 0.055 | 957 | ~5.6k bars | 過 Go 門檻但樣本 marginal，需多標的補樣本（OQ-31）|

**建議**：
1. **B1 campaign 從 6h 起步**（非 phase3 原訂 4h）——MI 0.039 是 4h 的 1.6×、樣本仍 11k bars 可訓。
2. **平行準備 12h + 多標的（BTC+ETH+...）合併**（OQ-31）以在高 MI 下補樣本量。
3. 訓練配置繼承 baseline.md §A 冠軍 PPO/Network；observation 用該 TF resampled V4（或 V3）cache。
4. **保留嚴格 kill-gate**（phase3 §8 B1）：3M 後 CAGR ≤ 0 且 train>>valid → 評估 1D 或 pivot 標的。

## §5 建議新增 Lesson

> **L-MO13（建議）**：完整跨 TF oracle-MI 曲線（D=20, valid）：1h 0.013 → 4h 0.024 → 6h 0.039
> → 12h 0.055 → 1D 0.059，**單調上升，首次過 0.05 Go 門檻在 12h**。但 MI 與樣本量反向權衡——
> 過門檻的 TF（12h n=957 / 1D n=478）樣本不足，樣本充足的 TF（4h/6h）MI 未達標。
> **phase3 建議的 4H 起步 MI 僅 0.024（未達標）；6H（MI 0.039, n=1915）是 MI/樣本最佳平衡點。**
> 另：**V4 signed/frequency 家族在高 TF 復活**——1D 最強 oracle-MI 特徵為 `Wavelet_D2`(0.059)，
> `ATRNormReturn_5` 居第 3，印證 L-MO12「頻域家族受取樣率天花板限制，非本質無訊號」。
> Path B campaign 建議從 6H 起步 + 平行 12H 多標的補樣本（OQ-31）。

## §6 工具

`tools/mcts_oracle/oracle_mi_tf.py`：泛化 TF oracle-MI + forward-IC 探針（向量化單次 processor pass/TF；
高 TF bar 數小故秒級完成，無 1MIN fragmentation 成本）。
新增依賴 `scikit-learn`（既有 oracle_analyzer_1d 已 import 但未宣告 → 本次補進 pyproject/requirements）。
產出：`oracle_mi_cross_tf_summary.tsv` + per-TF `oracle_mi_{tf}_D20_valid.tsv`。
