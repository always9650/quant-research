# cae_alloc_005 — A1 診斷：valid IC ~0.05 是分布差異還是無訊號？

## 1. 觸發 / 假設

用戶問：valid IC 僅 ~0.05 是「無訊號」，還是「train/valid 輸入特徵分布差太大」使 train 學到的關係在 valid 失效？
用 cae_004 快取樣本量三件事（秒級）：① domain-classifier AUC（covariate shift 大小）② per-feature PSI
③ per-feature IC train vs valid（concept drift / 關係是否變號）。工具 `alloc_a1_shift.py`。

## 2. 結果（cae_alloc_005_shift_v3.tsv）

| | Split A（valid=2022熊；cae_002/004 valid IC≈0） | Split B（valid=牛；valid IC+0.04） |
|---|---|---|
| ① domain AUC | 0.636（中度 shift） | 0.690（中度 shift） |
| ② PSI 顯著(>0.25)/中度 | 2 / 11（共112） | 5 / 8 |
| top 漂移特徵 | MS_Range_1440, MS_Return_1440, Bear_Regime | weekday, MS_BodyRatio_1440, MS_Return_1440 |
| ③ top10 \|train-IC\| 在 valid 變號 | **4/10** | 2/10 |
| 全特徵 IC(train) vs IC(valid) 相關 | **+0.251（關係漂移）** | **+0.429（關係穩定）** |
| label fwd_radj μ | tr +0.10 / va +0.08 | tr +0.10 / va +0.24 |

## 3. 判讀（修正用戶假設：分布差異真實但非主因）

1. **covariate shift 只有中度（AUC 0.64–0.69，非 0.9+）。** 99/112 特徵分布穩定；漂移集中在少數長尺度
   趨勢/range 特徵（MS_*_1440）與日曆/regime tag。→ **不是「train/valid 輸入完全不同、模型看不到 valid」。**
2. **真正限制 = concept drift（regime 條件化關係），且 valid IC 直接跟著它走：**
   - Split A（bull-train → bear-valid）：4/10 強特徵在 valid 變號、IC(train,valid) 相關僅 +0.25
     → feature→return 關係部分反轉 → valid IC 崩到 ≈0。
   - Split B（regime 較接近）：僅 2/10 變號、相關 +0.43（關係穩）→ valid IC 還有 +0.04。
   - **valid IC 追隨「關係穩定度」而非「輸入分布相似度」** → 這是答案。
3. **意涵**：~0.05 天花板**不是特徵不足 / 純分布偏移可解**，而是**訊號 regime-conditional**——同一動量/特徵
   配置在牛市預測 +return、熊市則否（momentum crash，文獻已知）。樣本內只有 1 個大熊市（2022），
   **無法訓練穩定的「熊市選股器」= 小樣本 regime 問題**，非資料覆蓋或特徵工程問題。

## 4. 決策

`Refine`（診斷，不改 A1 NoGo 結論但精緻化根因）。A1 valid IC 天花板的根因從「無訊號」精緻化為
**「訊號 regime-conditional + regime 樣本過少（1 個熊市）」**。這與 saga 的 regime-flip 教訓（cross_asset L-CA）一致。

## 5. 對下一步的意涵

- **純加特徵 / 修分布無解**（covariate shift 中度、非主因）。
- 低先驗的可能避法：(a) regime-aware 條件化（但需可預測 regime + 足夠 bear 樣本，本池只 1 個）；
  (b) 拉更長歷史 / 更多資產跨更多 regime cycle（美股可回 2000，但 crypto 無法）。
- **Path B（組合權重）對此有部分免疫**：它不靠 selection IC，而靠「equal-weight 附近 risk-aware tilt」，
  regime-flip 對小幅 tilt 的傷害遠小於對 k=1 集中選股。→ 若續探，Path B 仍是最合理一步。
