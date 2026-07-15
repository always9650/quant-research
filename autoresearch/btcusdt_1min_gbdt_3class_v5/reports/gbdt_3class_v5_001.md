# gbdt_3class_v5_001 — v5-139 特徵集 3-class 監督 probe 主網格報告

> 設計：[../design.md](../design.md)（FROZEN 2026-07-15）；原始數據：[../results.tsv](../results.tsv)
> 執行：2026-07-15；主網格 60 cell 56.7 min + junk 臂 20 cell ~14 min，單程序 sequential

## 0. TL;DR

**0/5 GO（V5 臂，錨定 c=10）；K1 高維假象 kill criterion 在 h5/h30/h60 觸發。**
v5-139 未破前輪 v3-94 天花板（W0/h30/c10 median 0.1263 → V5 0.1282，
但 per-fold 差值 Q1 全負）；唯一 per-fold median 正增量在 h240（+0.0102）
卻跨折不一致（[−0.0214, +0.0315, +0.0241, −0.0037]）且貼近 label-roll null 帶
（|sic| p95 = 0.068）。三種經濟會計照例全負。**監督 probe 排序基準維持
v3-94 + 3-class score，不升級 v5。**

## 1. 前置驗收（全過）

| 項目 | 結果 |
|------|------|
| cache 重建 | 139 特徵（94 V3core + 8 Signed + 3 Ehlers + 1 Spectral + 9 Wavelet + 17 Residual + 7 MTF），與 spec 逐家族吻合；2 死欄消失 |
| 死欄修復 | `multi_tf_broadcast.DEFAULT_SPECS`（7435aa5）+ `params.py` 預設值（1cd17c2，**發現 DataConfig 另存一份 9 條清單且優先生效**，第一次重建仍 141 欄因此重跑） |
| NaN/inf/恆零 | dev 段（rows 0–2290888）零異常 |
| fold 幾何 | row offset 恆 1340；HEAD_DROP=3660 / DEV_END=2290888；四折 train 起點/test 起訖 epoch 與前輪逐一同刻（載入時 assert） |
| MTF 頭部零區 | `MTF_Open_Position_vH100_1D` 首非零 row=424711（warmup 100 日 + vH100 自身 100 日）→ **fold 0 train ~92% 為填充零**，比 design §3 預估（~144k）嚴重；其餘 1D 欄 ~143k、12h ~71k、6h ~35k。fold 0 test 與 folds 1–3 不受影響 |
| Layer 1 QA | 97 strong_test / 203 no_power（QA 記錄用）/ 8 regime_flipped；無 pipeline 紅旗；修復 `_lib.py` 缺 v5 dispatch（d32a620，原 fallback V1 crash） |

## 2. Null / posctrl 重校準（V5 X × fold 0）

- **mi_null_p95 全負**（−0.007 ~ −0.038）；**sic_null_p95 隨 h 單調上升**：
  h1 ~0.008–0.013 → h30 ~0.018–0.029 → **h240 0.056–0.073**（overlap 使有效樣本
  縮水）——h240 的任何 |score IC| ≲ 0.07 都不能宣稱超越 null
- **posctrl 12/15 收回 ≈ ln3**（1.081–1.099）→ probe powered；3 cell NaN
  （(h1,c5)/(h5,c5)/(h5,c10)）：ties 修正已保證 train 端 tercile 非退化，殘餘
  NaN 來自 test 端類別缺失（欄位分佈跨窗漂移），與前輪 3/15 同源、非 power 問題

## 3. 主 gate（c=10；V5 vs 前輪 W0 同折）

| h | med sic V5 | med prior | per-fold diff | diff Q1 | med net_bps | G1 | G2 | G3 |
|---|---|---|---|---|---|---|---|---|
| 1 | +0.0756 | +0.0768 | [−0.0087, −0.0025, −0.0001, +0.0033] | −0.0040 | −9.40 | fail | fail | fail |
| 5 | +0.0996 | +0.1032 | [+0.0001, −0.0109, +0.0038, −0.0097] | −0.0100 | −9.21 | fail | fail | fail |
| 30 | +0.1282 | +0.1263 | [−0.0092, −0.0009, +0.0130, −0.0087] | −0.0088 | −8.56 | PASS | fail | fail |
| 60 | +0.1122 | +0.1121 | [−0.0220, −0.0094, +0.0112, −0.0062] | −0.0125 | −8.34 | PASS | fail | fail |
| 240 | +0.0716 | +0.0643 | [−0.0214, +0.0315, +0.0241, −0.0037] | −0.0081 | −8.89 | PASS | fail | fail |

**0/5 GO。** G1 的三個 PASS 全為邊際（h60 +0.0001、h30 +0.0019）且是
「median 對 median」的配對假象——**per-fold 配對差的 median 在 h1/5/30/60 全負**
（見 §4）。h240 median +0.0073 是唯一真正的正位移，但 4 折中 2 折為負、
Q1 = −0.0081，且觀測值（0.0716）距 null 帶（0.068）僅 0.004。
fold 0（MTF 部分失能折）並非唯一負折——folds 1–3 同樣混合，
預登記詮釋規則（§3 caveat）不改變任何判定。

## 4. K1 junk-dimension kill criterion（c=10；Δ = score_ic − prior per fold 的 median）

| h | med Δ_V5 | med Δ_JUNK | Δ_V5 − Δ_JUNK | 判定 |
|---|---|---|---|---|
| 1 | −0.0013 | −0.0064 | +0.0051 | PASS（但兩者皆負） |
| 5 | −0.0048 | −0.0017 | −0.0032 | **ARTIFACT** |
| 30 | −0.0048 | −0.0012 | −0.0036 | **ARTIFACT** |
| 60 | −0.0078 | −0.0010 | −0.0068 | **ARTIFACT** |
| 240 | +0.0102 | +0.0003 | +0.0099 | PASS |

junk 臂（94 真欄 + 45 roll/shuffle 假欄）幾乎不動基準（|Δ| ≤ 0.006）——
**45 個純噪音維度在 HGB 下近似 no-op**，代表 v5 的 45 個新維度若有增益就必須
顯著超過 ~0。實際上 h5/30/60 的 V5 反而**劣於** junk（新特徵佔用 split 稀釋了
V3core），h240 的 +0.0099 是唯一超過 junk 的增量——但被 G2（跨折不一致）與
null 帶（§2）雙重削弱，不足以宣稱訊號。

## 5. 經濟層（G3 與兩端夾擊，全負，第六次「統計層無論死活、經濟層死」）

- argmax 逐筆：median net −8.3 ~ −9.4 bps（與前輪 −8.3 ~ −10.2 同量級）
- top-q 同額度：−7.96 ~ −8.94（junk −8.30 ~ −9.92，兩臂無別）
- E2 倉位跟隨（最便宜會計）：全 15 (h,c) cell median < 0
- **Q-D：前輪邊界觀察不複現**——前輪 W0/h1/c10 E2 per-fold
  [−12557, −6066, **+2325, +2701**]（2/4 折正）；V5 同格
  [−5645, −188, −2446, −23972]（**0/4 折正**）。該邊界格進一步降級為
  fold-artifact 疑似，執行層 follow-up 立案價值再降

## 6. Q-C：家族 permutation 歸因（h30/c10/fold2 = V5 最佳折；30k test 子樣本）

base score_ic +0.1195；整家族欄同時 shuffle 後的 sic 下降：

| 家族 | 欄數 | Δsic |
|------|------|------|
| **V3core** | 94 | **+0.1098**（~92% 訊號） |
| MTF | 7 | +0.0179 |
| Wavelet | 9 | +0.0049 |
| Residual | 17 | +0.0031 |
| Spectral | 1 | +0.0012 |
| Ehlers | 3 | +0.0011 |
| Signed | 8 | −0.0006 |

模型**有**使用 MTF（唯一有真實小貢獻的新家族，與 L-MO08/09「MTF 是唯一
被驗證槓桿」一致），但其貢獻在最佳折也只有 +0.018 且跨折不穩（h30 4 折
diff 僅 fold2 為正）；其餘新家族（含 Residual 17 欄）≈ 零——與
v5_bigwindow gate_004（殘差方向零增量）、L-3C 系列完全一致。

## 7. 次要面（c=5/7，非 gate）

h1–h60 與 c=10 同型（median 差 ±0.004 內、跨折不一致）。h240 的
median 增量在 c5（+0.0834 vs 0.0649）/c7（+0.0784 vs 0.0661）看似更大，
但 per-fold diff 同樣 2/4 折為負（c5 Q1=−0.0060、c7 Q1=−0.0042），
且 null 帶更寬（c5 0.056 / c7 0.073）——與 c=10 同一結論，不構成獨立證據。

## 8. 判定

- **G1/G2/G3 = 0/5 GO**；**K1 於 h5/30/60 觸發（高維假象/稀釋）**
- **K2 未觸發**（統計層本身就沒贏），但 K2 的工具性問題有了答案：
  **監督 probe 排序基準不升級 v5，維持 v3-94**
- frozen test（2022+）全程零接觸；不重開 RL（根因 A 不變）
