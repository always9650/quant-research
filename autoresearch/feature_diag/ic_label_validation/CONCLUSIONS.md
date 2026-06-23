# IC Label 設計驗證結論（cost-aware / vol-normalized / bounded）

驗證問題：把 IC 的 label 從 raw forward log return 換成「成本感知 + 風險標準化 +
有界」的參數化版本（`compute_label`），是否在 US / TW / crypto 上**實質提升特徵排序力**？

方法：每市場 pool 多檔（US 25、TW 12、crypto 9，processor V3 特徵），每特徵對各
label variant 算一個 pooled Spearman IC。比較 `mean|IC|`、`n_strong`(|IC|≥0.02) 與
`rank_corr`（與 baseline 的特徵 IC 向量秩相關，1.0=排序未變）。in-sample，無 split。

## 三市場結果摘要（ratio = mean|IC| / baseline）

| variant | US h5 | US h20 | TW h5 | TW h20 | crypto h5 | crypto h20 |
|---|---:|---:|---:|---:|---:|---:|
| L1_cost（純成本 deadband） | 1.000 | 1.000 | 0.988 | 0.999 | 1.000 | 1.000 |
| L2_userspec（固定%界+一週vol窗） | 0.877 | 1.093 | 0.893 | 0.943 | 1.046 | 0.965 |
| L3_principled（成本+長vol窗60+clip4+TW硬限） | 0.972 | **1.164** | 0.906 | 0.861 | **1.077** | **1.042** |

rank_corr 全程多在 0.95–0.98（L2 US h20 一次掉到 0.612，是短 vol 窗注入雜訊所致）。

## 結論：**邊際、依市場而異、從不具決定性 → 不作為日線 IC label 的通用替代**

1. **成本 deadband 在日線幾乎零作用**（ratio 0.99–1.00、rank_corr≥0.998）。原因：日線
   典型波動遠大於成本，門檻砍不到東西。唯一略動的是 TW（來回 60bps）。
   → 這個想法本身合理，但**測在錯的時間尺度**。它真正會咬的是 **1-min**（典型波動 ≈
   成本），也正是本專案 crypto / cross_asset 的主戰場。應改在 1-min 驗證。

2. **使用者字面規格（L2，一週 vol 窗）不穩、常傷**：US h5 強特徵 45→29、TW 兩 horizon
   皆降。5–7 bar 的 vol 窗統計上太短 → 標準化雜訊化（US h20 rank_corr 0.612 即症狀）。
   → 印證設計討論的預測：window 必須長（≥60），不能用字面「一週」。

3. **「principled」版（L3）只在 crypto 與 US 長 horizon 小幅加分**（+4~+16% mean|IC|，
   n_strong 微升），但 **TW 兩 horizon 都變差（−9%/−14%）**。
   → vol 標準化**並非普世有益**：TW 小型股 + ±10% 漲跌停（漲跌停鎖死日 vol≈0 → 標準化
   退化）會讓它倒打。固定 %-界對 US（無日限）亦屬人為失真。

4. **沒有 surface 出新訊號**：rank_corr 幾乎都 ≥0.95，三市場的 top feature 完全不變
   （US=MS_BodyRatio/Regime_VolHigh、TW=MS_Return_30、crypto=BB_Width_100）。label 換法
   只是輕微銳化既有排序，沒有打開新的可預測性維度。

## 可行動的建議

- 日線 IC 診斷**維持 baseline `compute_log_returns`** 為預設（簡單、無市場相依副作用）。
- **成本 deadband 改在 1-min 重驗**（這才是它有意義的 regime）。
- 若要用 vol 標準化：**用長窗（≥60），不要字面一週**；且 **TW（有漲跌停/低流動）應豁免**。
- `compute_label` 已參數化保留於 `_lib.py`，作為未來 1-min / 跨資產 sizing label 的工具，
  非日線方向 IC 的升級。

> 與既有 lesson 一致：成本是 binding 軸（[[project_cross_asset_alloc_closure]]、
> cross_asset maker 2bps 刀鋒），但其作用尺度在 intraday 而非日線；表徵/label 微調
> 打不破特徵天花板（[[project_ohlcv_composite_ic_ceiling]]）。
