# B 類 — B5：HLC3 共線家族精簡（v3 專屬）

> Config: `btcusdt_1min` ｜ processor_version: **`v3`** ｜ 2026-06-06
> Branch: `feat/bclass-ic-mi-features`
> PRE: `ic_full_v3_post.csv`(104) ｜ POST: `ic_full_v3_b5.csv`
> 共線量測: `collinearity_hlc3.csv` ｜ 工具: `tools/feature_diagnostics/collinearity_hlc3.py`

## 結論（一句話）

**v3 的 10 個 BB/RSI/Momentum_HLC3 與 Close 對應版高度共線（|spearman| 0.95–0.999），是冗餘複製 → 移出輸出（整個 `TechnicalIndicatorsHLC3` group 退出，104→94）。Close 版保留全部訊號（含 RSI 的 strong_test IC）。6 個 Skew/Kurt_HLC3（非共線、雖 no-power）依用戶拍板保留。**

## 方法（feature-feature 共線性，非 IC）

B5 的判據是 HLC3 特徵與 Close 對應版的**直接相關**（共線=冗餘），故新增 `collinearity_hlc3.py` 量 corr(HLC3, Close版) over v3 Train split。

## 共線性結果（Spearman，乾淨雙峰）

| HLC3 特徵 | Close 對應 | spearman | 判定 |
|---|---|---|---|
| BB_Width_HLC3_{20,50,100} | BB_Width_{w} | 0.989 / 0.997 / 0.999 | **砍** |
| RSI_HLC3_{20,50,100} | RSI_{w} | 0.983 / 0.992 / 0.996 | **砍** |
| BB_Position_HLC3_{20,50,100} | BB_Position_{w} | 0.952 / 0.980 / 0.990 | **砍** |
| Momentum_HLC3 | Momentum | 0.974 | **砍** |
| Skew_HLC3_State_{20,50,100} | Skew_State_{w} | 0.43 / 0.46 / 0.42 | 非共線（保留）|
| Kurt_HLC3_State_{20,50,100} | Kurt_State_{w} | 0.30 / 0.36 / 0.34 | 非共線（保留）|

- BB/RSI/Momentum 在 HLC3 vs Close 幾乎相同（typical price 對平滑指標幾乎等同 Close）→ 冗餘。
- Skew/Kurt 高階矩在兩報酬序列上分歧較大（r 0.3–0.46）→ 非共線。

## 範圍決定（用戶拍板：只砍 10 共線）

- **砍**：10 個高共線 BB/RSI/Momentum_HLC3（= `TechnicalIndicatorsHLC3` 全部輸出）。
- **保留**：6 個 Skew/Kurt_HLC3_State（非共線；雖 max|IC| 0.005–0.016 no-power，但不屬「共線」範疇，另計）。

> 補充：Skew/Kurt_HLC3 與其 Close 版**皆** no-power（Close Skew/Kurt_State max|IC| 0.008–0.012）。屬 B1/B4 式 no-power 議題，非本 B5「共線」字面範圍。

## 落地

- [technical_indicators_hlc3.py](../../../../modules/processors/core/technical_indicators_hlc3.py)：`compute()` 改 no-op（無下游讀這些欄）、`get_feature_definitions()` 回 `[]`；calc 方法保留供參考 + class docstring 記錄。
- v3 num_columns 104→94。RSI_HLC3 雖有 strong_test IC，但 = RSI(Close) 同訊號，砍掉不丟 alpha。
- v3/v3_mtf only；v2/v4 不含 HLC3。⚠️ `tools/mcts_oracle/{oracle_analyzer,multi_tf_broadcast_joint,joint_v3_mtf_funding}.py` hardcode `RSI_HLC3_100`/`Regime_Quadrant_100` 等（讀 cache，follow-up）。

## 驗證

POST `ic_full_v3_b5.csv`：104→94，僅移除 10 個 BB/RSI/Momentum_HLC3，Skew/Kurt_HLC3 與 Close 版指標 IC 不變。

## 後續

剩 B9（資料缺口 reindex / train-test embargo，與 W1 連動，偏資料切分非特徵 IC）。
