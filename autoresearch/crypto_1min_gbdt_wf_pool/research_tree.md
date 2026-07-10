# crypto_1min_gbdt_wf_pool — Research Tree

> Campaign：BTC 池化 → 9 標的 crypto 1MIN × HGB Walk-Forward pooled 監督式 probe
> 上游：btcusdt_1min_gbdt_wf（前輪凍結規格）；v5 gate_006a/b（pooled/橫斷面先例）
> 唯一新變數 = 觀測宇宙（1 → 9 標的）

## 樹

```
ROOT: pooled 多標的訓練是否改變 IC 結構？
├─ Phase A 資料工程                                        [DONE 2026-07-09]
│  ├─ 8 標的 _raw 派生（_OHLCV 剝 Volume）                  [DONE, 8/8]
│  ├─ v3 materialization（94 特徵同構）                     [DONE, 8/8 exit=0]
│  ├─ 硬性驗證 gate（99 欄逐行、BTC 幾何重現）               [PASS 9/9]
│  └─ SHIB：無 raw cache，重建需 SQL → 剔除                 [CLOSED（design §1）]
├─ pool_001：P_full/P_fix 全網格（單 trial 收斂）           [DONE 2026-07-10 → NoGo]
│  ├─ (a) Δ_BTC：13/15 Noise、2 格改變↓、0 正向             [CLOSED：pooled 軸中性偏微負]
│  ├─ (b) h=1 共性：6/9 嚴格一致（<7/9）、med diff 9/9 正   [CLOSED：部分共性]
│  ├─ (c) 天花板：pooled best_single h1 +54%、h≥5 −18~26%   [CLOSED：pooling 幫不可交易傷可交易]
│  ├─ (d) L-GW01：6/6 P_full + 3/3 P_fix τ<0                [CLOSED：升級 crypto 共性、非組成 artifact]
│  ├─ 經濟 gate：0/15 GO、G3 15/15 全滅                     [CLOSED：NoGo]
│  ├─ 新統計事實：G1+G2 擴展至 h=5（A/C，4 折 Q1>0）        [記錄；經濟絕緣]
│  └─ 預期外：SOL h240 net>0 → 重驗                         [CLOSED：單折運氣 t≈1.06、MI<0、跨臂不穩]
└─ backlog（不立案，先驗低）
   ├─ per-horizon 重篩 stable 集（pooled 版 B 臂）——上限被 G3 全滅蓋住
   ├─ pooled + 橫斷面特徵混合——橫斷面軸已由 cross_asset campaign 判 effectively NoGo
   └─ SHIB 補建 raw（需 SQL）——9 標的結論已收斂，無邊際價值
```

## 判定摘要

| Gate | 結果 | 依據 |
|------|------|------|
| 主 gate（G1+G2+G3） | **0/15 NoGo** | pool_results.tsv + gbdt_wf_pool_gate.py |
| Probe power | powered | posctrl ≈ ln2、null p95 ≤ +0.0001 |
| BTC-only 可比性 | 逐位重現 | BTC 切片 best_single 與前輪 TSV 相同值 |

Lesson：**L-GP01**（見 closure.md）。
