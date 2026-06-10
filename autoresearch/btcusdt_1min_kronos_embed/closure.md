# Closure — btcusdt_1min_kronos_embed

> 狀態：**兩臂全 NoGo，campaign 結案**（停在 Phase 2 離線 gate，未投 RL，符合停損設計）。
> 路徑 B（hidden-state-as-embedding）假設「embedding 保留純量 forecast 丟掉的非線性增量」**證偽**。

## 立項與方法

承接 `kronos_forecast`（路徑 A）結案：base@1min IC_edge 強（0.07–0.11）但 MI_edge 全負
=「線性排名器、無非線性增量」。本 campaign 測 hidden state（`decode_s1` 第二回傳值，
d_model=832，無需生成、lookahead-safe、比 forecast 便宜 ~240×）是否帶回那塊非線性。

Probe：v5(151)+CS(18) baseline vs +embedding(PCA64)，GBDT 4-fold WF，主信號 MI_LB（Barber-Agakov）增量，
**3-offset shuffle-null 裁決 + positive control（v5→+CS 已知真訊號）驗證偵測力**。
7,636 BTC anchor（stride 300, dev<2022）；CS 臂 6,400 五標的全齊 anchor，emb 特徵 = rel(BTC−alts)+basket。

## 結果

| 臂 | D | real ΔMI_LB | null Δ 分布 | 判定 |
|---|---|---|---|---|
| posCtrl（v5→+CS） | 60 | **+0.0131** | −0.0141 | 分離 0.027 → **probe 有偵測力** |
| 單標的 embed | 60 | +0.0062 | {+0.009~+0.019} | 落在 null 內 → NoGo |
| 單標的 embed | 240 | +0.0033 | {+0.001~+0.017} | 落在 null 內 → NoGo |
| **CS embed（賭注）** | 60 | +0.0058 | {−0.012~+0.008} | 落在 null 內 → **NoGo** |
| **CS embed（賭注）** | 240 | **−0.0096** | {−0.009~+0.001} | 為負 → **NoGo** |

Phase 0a：量化重建 close-return corr=+0.973（微結構保留，量化非死因）。
其他：bal_acc 增量全臂 ≈0 或負；net_edge 絕對值深負（−12~−42bps）；per-fold ΔMI_LB 擺幅 ±0.03。

## 結論

Kronos-base hidden embedding **零真實增量 MI**（單標的 + 橫斷面皆然，shuffle-null 裁決 + powered probe）。
與三方一致：路徑 A 結案、DPI（同源 OHLCV 表徵有界）、cross_asset 結案（手工 CS 已近飽和 MI lift +0.021，
embedding 連這條飽和線都沒摸到）。**Kronos 對本專案的兩條路徑（forecast / embedding）至此全部關閉。**

## Lessons（baseline.md §C 候選）

- **L-KEMB-01**：同源 OHLCV 的 foundation-model hidden embedding 打不破單標的/橫斷面天花板
  （DPI 實證）；「高維非線性表徵」≠ 新資訊，預訓練先驗在此 domain 無可轉移增量。
- **L-KEMB-02**：高維 embedding 進 GBDT 必配 **多 offset shuffle-null + positive control**；
  本設定噪音地板 ΔMI_LB ~±0.02、per-fold ±0.03，未同時過兩關的正 Δ 即 artifact。
- **L-KEMB-03**：baseline 過擬合（絕對 MI_LB<0）時，加高維垃圾因隱性正則化推高 OOS MI_LB
  且隨維度放大（64 維 PCA 垃圾 > 18 維垃圾）——增量評估不可只看 Δ 正號。

## 未測殘軸（先驗均低）

- mean-pool / 多層 hidden / raw-832 無 PCA / per-symbol PCA 的 CS 構造變體；
- 全量 anchor（stride=1）重跑——posCtrl 已證現 n 有偵測力，動機弱；
- Kronos fine-tune on BTC（成本高、且 DPI 上界不變）。

## 工具資產（可重用）

- `tools/kronos_embed/extract_kronos_embed.py`：任意 symbol/anchor-ts 的 hidden embedding 抽取（MPS ~30 anchor/s）。
- `tools/kronos_embed/kronos_embed_probe.py`：增量 MI gate harness（多 offset null + positive control +
  per-fold + stride-safe net_edge）——**任何未來高維特徵候選（不限 Kronos）皆可直接套用**。
