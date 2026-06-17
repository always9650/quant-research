# cae_alloc_015 — 時序窗 (temporal window K) sweep：input 是否漏掉時序維？

## 1. 觸發

用戶質疑：input 是 (樣本, 112 特徵) 單時點 snapshot，無顯式時間維（GBDT 必為 2D；RL proxy 也用 2D MLP，
丟掉真實 env 的 (slide_window, features) 序列）。問是否需測 time_freq 大小。用 GBDT 顯式堆疊過去 K 個
rebalance 快照，sweep K∈{1,2,3}，看 Path B tilt Δ / valid IC 是否隨時序深度改善。工具 `alloc_b1_tempwin.py`。

## 2. 結果（cae_alloc_015_tempwin_v3.tsv）

| K | 特徵數 | 樣本數 | tilt Δ vs equal | valid IC(pooled WF) |
|---|---|---|---|---|
| 1（snapshot，現況） | 112 | 2290 | +0.128 | −0.028 |
| 2（+前1期） | 221 | 1841 | +0.148 | −0.024 |
| 3（+前2期） | 330 | 1510 | **−0.119** | −0.020 |

## 3. 判讀

1. **顯式時序維幾乎不加分**：K=2 Δ+0.148 僅比 K=1 +0.128 高一點（噪音內）；K=3 直接崩到 −0.119
   （330 特徵 / 1510 樣本 = 過擬合）。valid IC 三者皆 ~0（pooled 含 regime-flip fold）。
2. **V3 多尺度特徵已吸收時序訊號**：BB_20/動量_120/MS_Return_[1,5,30,240,1440] 等已內建多 lookback；
   再堆疊過去快照只是加**冗餘相關特徵**燒自由度 → 小資料（2290→1510）必過擬合。
3. **input 表徵不是瓶頸**：snapshot 充分。暗示**忠實的序列 RL（LSTM/Transformer 吃 3D）也難改變結論**——
   時序訊號已在特徵裡，綁定約束是 signal 天花板 + regime cycle 數 + 小資料，非「snapshot vs 序列」。

## 4. 對 GBDT/RL input 結構的釐清

- **GBDT input 必為 2D（樣本×特徵）**：樹模型吃 tabular，時間維只能攤平成特徵——本實驗描述正確。
- **RL proxy 用 2D MLP = 簡化**：真實 MultiTargetEnv obs 是 (m, slide_window, features) 3D 序列。本實驗以
  GBDT 堆疊代理測「時序深度是否有料」→ 無料 → 真實序列 RL 的時序維**先驗無增量**（且 env 未驗證、先驗 NoGo）。
- **kline_freq（日/週/分鐘 bar 頻率）為另一獨立軸**：本 campaign 固定日線；該軸已由 crypto_universal
  L-UNI-01 覆蓋（頻率/成本 regime = saga 首個破牆軸，但屬慢頻跨標的、與本配置問題正交）。

## 5. 決策

`Saturate`（input 表徵軸飽和）。時序窗 K>1 不加分（K=2 噪音內、K=3 過擬合）→ snapshot 充分、表徵非瓶頸。
新增 **L-CAA09**：小資料 + 多尺度特徵已內建時序下，顯式堆疊時序窗只增過擬合不加 edge；GBDT 2D snapshot
與真實序列 RL 在此問題上表徵等價——表徵不是天花板，regime/sample 才是。
