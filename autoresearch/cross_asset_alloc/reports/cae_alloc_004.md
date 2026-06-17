# cae_alloc_004 — Stage A1（RL proxy 臂）：完成 sup∥RL 對照

## 1. 觸發 / 假設

用戶裁示：不復活未驗證的 multi-target 訓練管線（cae_003 盤出需動 4 個 shared 檔），改用**離線 RL proxy**
補 sup∥RL 對照。proxy = full-feedback policy gradient（softmax over 候選 + per-group baseline + entropy 探索），
與 cae_001/002 **完全相同**的池/109 特徵/TSMOM 方向/reward/portfolio gate，唯一差別 = 學習範式：

- supervised（cae_002）：GBDT「預測」下期風險調整報酬 → argmax（pointwise regression）。
- RL proxy（本臂）：policy 直接「最佳化 reward」J = Σ_i π_i(r_i−b) + β·H(π)，不預測 r。

> P-RL-01/07/08（reward）+ P-RL-05（action space）對齊：reward = 方向化前瞻 H 日風險調整報酬（與
> supervised target 同口徑）；動作 = k=1 單倉輪動選股。多 seed（RL 對 seed 敏感）報 mean±std。

## 2. 結果（cae_alloc_004_rl_proxy_v3.tsv，5 seeds × 300 epochs）

| split | k | **RL valid Sharpe** | equal(gate) | supervised(cae_001) | policy IC tr/va |
|---|---|---|---|---|---|
| A | 1 | +0.169 ± 0.306 | +0.497 | — | +0.138 / **+0.002** |
| A | 3 | +0.278 ± 0.184 | +0.497 | — | |
| A | 5 | +0.484 ± 0.137 | **+0.497** | +0.529 | |
| B | 1 | +0.555 ± 0.482 | +1.000 | — | +0.155 / +0.043 |
| B | 3 | +0.479 ± 0.402 | +1.000 | +1.004 | |
| B | 5 | +0.723 ± 0.466 | **+1.000** | — | |

## 3. 判讀（sup∥RL 雙範式收斂同一 NoGo）

1. **RL proxy FAIL equal-weight gate（兩切法）。** 最佳 k：A k=5 +0.484 vs equal +0.497（Δ−0.013，noise 內）；
   B k=5 +0.723 vs equal +1.000（Δ−0.277，明顯低）。**RL ≤ supervised**（B 明顯更差），且 seed variance
   極大（±0.3~0.48）= RL 典型不穩，印證用戶「RL reward 需多次迭代」先驗。
2. **天花板 model-and-paradigm agnostic。** policy valid IC = +0.002（A，2022 熊市 regime 翻，同 GBDT −0.001）
   / +0.043（B），與 GBDT valid IC（~0.045）**完全同量級**——儘管 RL policy 過擬合遠輕（train IC 0.14 vs
   GBDT 0.82）。**不同學習器、不同範式、不同過擬合程度，valid IC 都收斂到同一 ~0.05 牆** → 牆是訊號的性質，
   非學習器缺陷。reward 調參無法榨出不存在的訊號（perfect 上界存在但不可預測，cae_001）。
3. **sup∥RL 對照完成**：兩範式皆未過 equal-weight gate、皆卡同一 IC 天花板 → **Stage A1 確定性 NoGo**。

## 4. 決策

`GateFail`（sup∥RL 雙確證）。**Stage A1（Path A k=1 單倉輪動）整體 NoGo**——supervised 與 RL proxy
兩條獨立路徑在兩種 frozen 切法皆未贏 equal-weight，且 selection 訊號天花板（valid IC ~0.05、regime 翻）
為範式無關的結構性事實。

## 5. 下一步

A1 收束。Path B（組合權重，保留分散）是對 equal-weight 唯一有結構性勝算的路徑——但它不依賴 selection
IC（A1 已證 ~0.05），而是靠「在 equal-weight 附近做小幅 risk-aware tilt 不輸、偶爾小贏」。或依 Stage 0
（equal-weight 已強、opt headroom 靠集中）+ A1 雙否證，重議「模型贏配置」命題是否續探。待用戶定。
