# crypto_1min_gbdt_wf_pool — Campaign 結案

> 日期：2026-07-10｜Verdict：**NoGo（0/15 cell 過預登記三重 gate；G3 經濟判準 15/15 全滅）**
> 單一 trial 收斂（pool_001）；設計凍結於 [design.md](design.md)，全數據
> [pool_results.tsv](pool_results.tsv)（420 列）＋ [persym_results.tsv](persym_results.tsv)
> （1,305 列），詳報 [reports/pool_001.md](reports/pool_001.md)

## 結論（四子問題）

觀測宇宙 1 → 9 標的（BTC/ETH/BNB/ADA/TRX/XRP/DOGE/SOL/AVAX，SHIB 無 raw 剔除），
其餘規格照前輪凍結；fold = calendar 窗 per-symbol 對齊、標籤 per-symbol 連續序列
先算再 pool（L-FF01）、入折規則 test cov ≥0.99 ∧ train cov ≥0.50（池 3/6/7/9）：

1. **(a) Δ_BTC：pooled 訓練不改變 BTC 的 IC——13/15 Noise，唯二過門檻者皆負向**
   （A/h240 −0.0097、B/h30 −0.0173）。「更多資料=正則化」與「跨標的污染」在
   walk-forward 下互相抵消於 Noise 帶；v5 gate_006a「pooling 只助泛化不產生 edge」
   在 rank-IC 刻度複現。**pooled 時序訓練軸關閉。**
2. **(b) h=1 組合破天花板 = 部分共性**：嚴格跨折一致 6/9（<7/9 判準），但
   composite − best_single 的 med diff **9/9 全正**；BTC 自己的破功格是 2021 年代
   邊緣輸 0.0017 = 前輪「優勢至 2021 趨近零」同象。廣泛但非普遍，與 bid-ask bounce
   微結構通性假說方向一致。
3. **(c) 單因子天花板：pooling 幫不可交易的、傷可交易的**——pooled best_single
   h1 0.068 vs BTC 0.044（+54%，OC_Gap 家族），h≥5 全部 −18～−26%（RSI 家族
   regime 條件性跨標的異質被稀釋）。
4. **(d) L-GW01 升級為 crypto 1MIN 市場共性**：年代單調衰減 6/6 標的（P_full）＋
   3/3（P_fix 恆定 {BNB,BTC,ETH} 組成）Kendall τ<0——**非組成 artifact**。
   P_fix h1 逐折 +0.197→+0.114→+0.053→+0.025。

新統計事實：**G1+G2 從 h=1 擴展到 h=5**（A/C 臂、4 折 diff Q1>0；前輪 h5 G2 敗）
——pooled 統計層優勢真實擴張，但 net 全部 −7.8～−9.9bps，**經濟層 0/15 紋絲不動**
（「統計層活、經濟層死」第五次確認）。

預期外事件：SOL h240 net median +1bps → 依凍結條款停下重驗 → **單折運氣**
（僅 fold 3、重疊校正 t≈1.06、mi_direction<0、AUC 0.533、B 臂同格為負）。
非 always-short regime bet（該窗 SOL +15.8%，always-short 反虧）。

## Lesson（L-GP01）

**Pooled 多標的時序訓練在 walk-forward 下對單標的 IC 是中性操作**：v5 gate_006a 的
「池化=正則化」增益全部來自固定分割的過擬合基線；當切分本身已正確（walk-forward），
池化無殘餘價值，且在方向訊號最弱的格子（h240、off-spec 子集）微幅為害。同時
**pooling 系統性重塑單因子天花板的 horizon 結構**（微結構格子↑、regime 格子↓）——
未來任何跨標的統計必須 per-horizon 分開解讀，不可用單一「pooled 天花板」概括。

## 方法學遺產

- **calendar-窗 fold + per-symbol timestamp 對齊**可精確保持與 row-index fold 的
  可比性（BTC 切片 best_single 與前輪 TSV 逐位相同）——跨宇宙擴展的標準做法。
- 入折規則凍結時把「test 覆蓋 100%」詮釋為 ≥0.99 被事後證實必要：fold 1 全員
  test cov = 0.996（Binance 全所維護），字面 100% 會清空整折。
- per-symbol × 單折格子的 net>0 必然出現（1σ 波動 × 大格子數）；預登記「停下重驗」
  條款 + 重疊校正 t + 跨臂交叉檢查是正確的防衛組合。
- P_full/P_fix 雙宇宙設計成功把「年代衰減」與「組成漂移」解耦，成本僅 +25% regressor。

## RL / roadmap 影響

- **RL NoGo 不變**（根因 A：經濟量級）。OHLCV 單標的監督端（前輪四軸）＋ pooled
  多標的時序軸（本輪）皆窮盡。
- 唯一前進 = 新資料模態（order book L2 / on-chain）先過離線 oracle-MI gate；
  橫斷面軸已由 cross_asset campaign 另案判 effectively NoGo。
- frozen test（2022+）未消費（全程 dev 內 walk-forward；標籤不跨 2022 邊界）。
- 資產：9 標的 `_raw`/`_v3` cache 已 materialize（`Datas/`，不進 git），
  可重用於任何後續 crypto 多標的 Layer 1 工作；工具 `gbdt_wf_pool_probe.py` +
  `gbdt_wf_pool_gate.py` + `pool_phase_a.py`（前輪 BTC-only 工具零改動）。
