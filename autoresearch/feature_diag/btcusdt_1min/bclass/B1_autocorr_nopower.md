# B 類 IC/MI 研究 — B1：Autocorr 家族 no-power → 移除

> Config: `btcusdt_1min` ｜ processor_version: `v2` ｜ 2026-06-05
> Branch: `feat/bclass-ic-mi-features`
> PRE（B6+B8 後）: `ic_full_post.csv` ｜ Returns 版: `ic_full_b1.csv` ｜ 移除後: `ic_full_b1_removed.csv`

## 結論（一句話）

**Autocorr_State 家族在 raw-Close 與 Returns 兩種輸入下皆 no-power（BTC 1MIN，Test |IC| h=30 < 0.005）；audit B1 的「改 Returns 修死特徵」假設被資料否決 → 改為自源頭移除並永久註記。**

## 假設與方法

- audit B1 原意：`_calc_autocorr_state` 對 **raw Close** 算 lag-1 autocorr → 價位高度自相關（≈+1）→ state 塌縮；改用 **Returns** 應能救起訊號。
- 單變因對比：PRE = B6+B8 後（Close 版 autocorr）；POST = 同碼僅把 `Close` → `Returns`。
- 量測：`ic_dump.py`，v2，`force_raw=True` live 套用 processor。

## 資料（Test split，Layer 1 gate 依據）

| 特徵 | h=30 PRE(Close) → POST(Returns) | |IC| 變化 |
|---|---|---|
| Autocorr_State_20  | -0.0052 → +0.0011 | **掉 0.004** |
| Autocorr_State_50  | -0.0017 → +0.0004 | ~0 |
| Autocorr_State_100 | +0.0013 → -0.0017 | ~0 |
| Autocorr_20_Stability | -0.0003 → -0.0000 | ~0 |

- PRE 與 POST 在 **Test 全部 |IC| < 0.005（no_power）**。改 Returns 沒有救起 IC；Autocorr_State_20 h=30 反而從 -0.0052 掉到 ≈0。
- Validation 的 `Autocorr_State_100` h=30 有孤峰 +0.012，但 Test 對應 -0.0017 不背書 → 噪音，非訊號。
- **理論一致**：1-min BTC 報酬的 lag-1 自相關本就 ≈0（efficient market / 微結構），故 Returns 版 no-power 是預期內的。

→ Layer 1 gate（Test |IC| h=30 ≥ baseline+0.005）**未通過**。

## 決策與落地（用戶 2026-06-05 拍板：移除 + 註記）

採「保留 func、源頭不呼叫、永久註記」較輕做法：

1. [statistical_features.py](../../../../modules/processors/core/statistical_features.py) `compute()`：不再 emit `Autocorr_State_{w}` 與 `Autocorr_20_Stability`。
2. 同檔 `get_feature_definitions()`：移除上述定義（num_columns −4：74→70）。
3. 同檔 `_calc_autocorr_state`：**保留函式**並加 NO-POWER 註記（兩種輸入皆探索過、供其他資產/未來參考，但本路徑不呼叫）。
4. [Fit_Model.yaml](../../../../modules/Fit_Model.yaml) BTCUSDT `drop_column`：刪除 4 個 Autocorr 項（已不存在於 processor，保留會在 [make_env.py:60](../../../../modules/make_env.py#L60) `total_feature_dim = feature_dim - len(drop_column)` 重複扣維度）。BTCUSDT **淨 observation 維度不變**（它本就 drop 這 4 欄，Trial 017 結論）。

## 對其他資產 / 版本的影響

- **BTCUSDT**：訓練淨維度不變（原本就 drop）。
- **Tw_Daily**（drop_column=[]）：observation 由含這 4 欄 → 不含，維度 −4。屬非本 campaign 標的；特徵 no-power 故移除無損。
- **V3 `Autocorr_HLC3_State`**：獨立類別（`statistical_features_hlc3.py`），本次**未動**；若未來進 V3 campaign 需單獨對 HLC3 報酬版重測。
- **Cache**：`BTCUSDT_1min_v2.npy` 舊 cache 仍含 Autocorr 欄；若進 Phase B 訓練需重建 cache（本 campaign 只到 Layer 1，暫不影響）。

## 後續

逐項續做 B2（砍連續 Hurst_100、保 Hurst 互動）、B3（Regime_Quadrant one-hot）。對照起點 = 本次移除後狀態（`ic_full_b1_removed.csv`，70 特徵）。
