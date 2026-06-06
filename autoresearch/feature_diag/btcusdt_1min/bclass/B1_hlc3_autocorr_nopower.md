# B 類 — B1-HLC3：Autocorr_HLC3_State no-power → 移除（v3 專屬）

> Config: `btcusdt_1min` ｜ processor_version: **`v3`** ｜ 2026-06-06
> Branch: `feat/bclass-ic-mi-features`
> PRE: `ic_full_v3_pre.csv`(107) ｜ Returns 版: `ic_full_v3_ret.csv` ｜ POST: `ic_full_v3_post.csv`

## 結論（一句話）

**`statistical_features_hlc3.py` 的 `Autocorr_HLC3_State` 是 B1 的 v3 平行版：原碼用 `df["HLC3"]`（typical 價格，連 docstring 都寫錯成 returns）算 lag-1 autocorr → autocorr≈+1；HLC3 價格版與修正後的 Returns_HLC3 版**兩者皆 no-power**（v3 max |IC| 0.015 / 0.010，皆 <0.02），完全鏡像 B1 → 移除。**

## bug

[statistical_features_hlc3.py](../../../../modules/processors/core/statistical_features_hlc3.py)：`_calc_skew_state`/`_calc_kurt_state` 正確用 `Returns_HLC3`，唯獨 `_calc_autocorr_state` 用 `df["HLC3"]`（價格）。docstring 宣稱「on HLC3 returns」與實作不符。

## 量測（v3，鏡像 B1 的「兩輸入皆測」）

| Autocorr_HLC3_State | HLC3 價格版 max\|IC\| | Returns_HLC3 版 max\|IC\| |
|---|---|---|
| _20 | 0.0152 | 0.0066 |
| _50 | 0.0119 | 0.0099 |
| _100 | 0.0082 | 0.0073 |

兩版皆 < 0.02 strong_test → no-power。與 B1 結論一致（1-min 報酬 lag-1 autocorr ≈ 0，efficient market；HLC3 為平滑價、其報酬 autocorr 同樣 ≈0）。

## 落地（同 B1：移除 + 註記）

- `statistical_features_hlc3.py` `compute()` / `get_feature_definitions()`：不再 emit `Autocorr_HLC3_State_{w}`（v3 num_columns 107→104）。
- `_calc_autocorr_state`：**保留 + NO-POWER 註記**（內含已修正的 `Returns_HLC3`），但不被呼叫。
- 修正 module / class docstring（移除 Autocorr 描述、記錄 no-power）。
- `Skew_HLC3_State` / `Kurt_HLC3_State`（正確用 Returns_HLC3）**不動**。

## 影響

- v3 / v3_mtf（繼承 v3）：observation −3。v2 / v4 不含 HLC3 → 不受影響。
- ⚠️ Follow-up：`tools/mcts_oracle/{multi_tf_broadcast_mi,oracle_analyzer_v3}.py`（已結案）hardcode `Autocorr_HLC3_State_{50,100}`；讀 cache 故無立即破壞，重建 v3 cache / 重啟 MCTS 需改。

## 驗證

POST `ic_full_v3_post.csv`：107→104，僅移除 3 個 Autocorr_HLC3_State，Skew/Kurt_HLC3 與其餘 IC 不變。

## 後續

剩版本專屬待辦：B5（HLC3 共線精簡，v3）、B9（資料缺口/embargo，與 W1 連動）。
