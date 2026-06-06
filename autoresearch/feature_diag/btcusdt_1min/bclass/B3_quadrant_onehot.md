# B 類 IC/MI 研究 — B3：Regime_Quadrant nominal-as-float → one-hot

> Config: `btcusdt_1min` ｜ processor_version: `v2` ｜ 2026-06-06
> Branch: `feat/bclass-ic-mi-features`
> PRE（B2 後）: `ic_full_b2.csv`(69 特徵) ｜ POST: `ic_full_b3.csv`(78 特徵)

## 結論（一句話）

**float `Regime_Quadrant_{w}`（0..3）的 IC 不是純序數假象——拆成 4 個 one-hot binary 後，符號完全連貫（多頭象限負、空頭象限正，趨勢均值回歸），四象限 h=30 多數跨 strong_test。one-hot 是更穩健的表徵（不依賴任意標籤排序）→ Keep one-hot。**

## 假設

audit B3：`Regime_Quadrant_{w}` 以 float 0..3 餵網路 → 隱含假序數（BullHigh<BullLow<BearHigh<BearLow），Spearman IC（Test h=30 0.032~0.046, IR~0.33 看似 strong）可能是序數編碼的 artifact。改 one-hot 重測以分辨真訊號 vs 假象。

## 量測（Test split, h=30）

| window | float PRE IC | one-hot: BullHigh / BullLow / BearHigh / BearLow |
|---|---|---|
| 20  | +0.0315 | -0.0175 / **-0.0245** / **+0.0213** / **+0.0215** |
| 50  | +0.0397 | **-0.0249** / **-0.0273** / **+0.0270** / **+0.0258** |
| 100 | +0.0456 | **-0.0263** / **-0.0331** / **+0.0293** / **+0.0311** |

（粗體 = |IC| ≥ 0.02 strong_test。h=1 同向但量級較小，符號一致。）

## 解讀

1. **符號連貫**：兩個多頭象限（Close>SMA）IC 一致為負（→未來跌）、兩個空頭象限（Close<SMA）一致為正（→未來反彈）。這是清楚的**趨勢均值回歸**，與 B6（signed Return 均值回歸）同向，互相印證 BTC 1-min 的回歸結構。
2. **float IC 非純 artifact**：float 0,1=bull / 2,3=bear 的編碼恰好與 bull→bear 軸單調，故 ordinal rank-correlation 撞對了 trend 效應。
3. **但 one-hot 更穩健**：float IC 依賴標籤排序的巧合——若把 BearHigh 編成 0、BullHigh 編成 2，float IC 會塌而真訊號不變。one-hot 暴露每象限自身符號、去除這種脆弱性。
4. **vol 維度增量**：象限內多頭 High vs Low 有 ~0.007 差（w=100），空頭幾乎無差 → 主軸是 trend，vol 提供少量調節。與既有 `Regime_Trend_{w}` 部分重疊，但 one-hot 多了 vol-conditioning，留給網路利用。

→ Layer 1：one-hot 各 binary 跨 strong_test，**通過**。

## 落地

- [regime_features.py](../../../../modules/processors/core/regime_features.py) `RegimeFeatures.compute()`：`Regime_Quadrant_{w}` float → 4× `Regime_Quad_{w}_{BullHigh,BullLow,BearHigh,BearLow}` binary。
- 同檔 `get_feature_definitions()`：對應改 4 個 one-hot 定義。num_columns **69→78**（+9：移 3 float、加 12 one-hot）。
- `compute_regime_metadata()`（診斷工具共用，產 int Quadrant）**不動**。
- RegimeFeatures 僅 V2/V3/V4（不涉 V1-frozen）。

## Follow-up flag（不阻塞本 campaign）

`tools/mcts_oracle/*`（已結案子專案）hardcode 讀 `Regime_Quadrant_100` 欄。它們讀 **cache npy**；本 campaign 只到 Layer 1、不重建 cache，故舊 cache 仍含該欄、無立即破壞。若未來重建 v2 cache 或重啟 MCTS 分析，需把那些工具的欄名改為 one-hot。

## 後續

B7（Gap_Volatility 正規化）、B10（252 窗具名 config，D3 已拍板）。對照起點 = `ic_full_b3.csv`（78 特徵）。
