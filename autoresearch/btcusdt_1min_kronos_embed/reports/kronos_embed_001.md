# kronos_embed_001 — 單標的臂 Phase 0a + 1/2（NoGo）

## 設定
- 抽取：Kronos-**base**（d_model=832），`decode_s1` post-norm hidden state，last position；
  lookahead-safe（anchor i 只看 data[i−511:i+1]），**無 autoregressive 生成**（比 forecast 便宜 ~pred_len×）。
- anchor：dev split (<2022-01-01) stride=300 → 7,640，對齊 V5 grid 後 7,636。
- probe：baseline = v5(151)+CS(18)=169 dims；augmented = +PCA64(embedding)；GBDT，4-fold walk-forward。
- 主信號 MI_LB（Barber-Agakov 下界）增量；shuffle-null（embedding circular-roll）裁決。

## Phase 0a 消毒（PASS）
- normalized 重建 RMSE=0.094；**close 1-bar return recon corr=+0.973** → 量化保留微結構，7bps 風險解除。

## Phase 1/2 結果

| D | MI_LB base | MI_LB aug | Δ real | **Δ shuffle-null** | net_edge base | 判讀 |
|--:|--:|--:|--:|--:|--:|---|
| 60 | −0.0367 | −0.0305 | +0.0062 | **+0.0105** | −13.75 bps | null ≥ real |
| 240 | −0.0311 | −0.0278 | +0.0033 | **+0.0249** | −21.34 bps | null ≫ real |

## 判定：**單標的臂 NoGo（嚴格）**

1. 絕對 MI_LB 兩臂皆負、bal_acc~0.36≈3 類隨機 → 即使 v5+CS+embedding，OOS 預測**不贏先驗**。
2. 真實 ΔMI_LB（+0.003~0.006）落在 L-KRONOS-09「<0.015 不可信」區，**且 ≤ shuffle-null Δ** →
   正號增量全是 GBDT 多吃 64 維自由度的 overfitting artifact，**embedding 零真實增量 MI**。
3. net_edge 兩臂深度為負（−14~−21bps），遠在 7bps cost 牆下。

→ 路徑 B 假設「embedding 救回純量 forecast 丟掉的非線性」在單標的上**證偽**；
與路徑 A 結案、DPI、專案 cost wall 三方一致。賭注移交 cross-sectional 臂（待 alt OHLCV）。

## Lessons 候選
- **L-KEMB-01**：hidden embedding 在單標的 BTC 方向零真實增量 MI（shuffle-null 裁決，real ≤ null）；
  確認 DPI——同源 OHLCV 的高維表徵打不破單標的天花板。降維/非線性表徵 ≠ 新資訊。
- **L-KEMB-02**：高維 embedding 進 GBDT 必配 shuffle-null。此設定噪音地板 ΔMI_LB ~0.01–0.025；
  真實增量未超地板即 artifact。cross-sectional 臂沿用同裁決。
