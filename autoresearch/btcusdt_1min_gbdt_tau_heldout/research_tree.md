# research_tree — btcusdt_1min_gbdt_tau_heldout(第十一輪,2026-07-21)

```
源起:L-XD01(第十輪:in-sample 選點偏置雙向,train-tail 面關閉)
的處方執行——「train 側門檻」唯一誠實定義 = 與 fit 零重疊持出段
= 第七輪凍結 inner 切割(343,560/1,440/115,000)之 inner-val
│
├─ design FROZEN(6805fd8,裁決點 A–J 全預設;載體 v3_C00 錨,
│   訊號層零需求;新 fits 僅 8 = C00 × 4 折 × h{60,30} inner)
│
├─ 幾何紅利:inner-val ≡ 第十輪 train-tail 同段 bars
│   (345,000 = 343,560+1,440)→ heldout/insample 逐 bar 配對,
│   in-sample 偏置量測零混淆(pos_iv==pos_tr 8/8 assert)
│
├─ smoke 6/6 PASS(inner 幾何/網格⊂第十輪 87 點/battery 玩具/
│   選點規則/鄰點同號玩具/insample+test spot check 逐位)
│   → merge b2007da
│
├─ Phase 1:三面 frontier(主命題,描述性)
│   ├─ inner 8/8:h60 score_ic 對第七輪 literal 逐位
│   │   (+0.12039/+0.11639/+0.08588/+0.04861);h30 新錨
│   │   (+0.12857/+0.12195/+0.12614/+0.06176,首 fit);
│   │   npz 補 p_iv/r_iv/pos_iv(三面 p 流齊備,零事故第八度)
│   ├─ frontier:12 τ × 3 面 × 8 cells → results_frontier.tsv
│   │   (288 列;insample/test 192 列對第十輪 TSV 逐位)
│   ├─ 主命題答案:held-out 面 med≥+10 @ τ≈0.600(test 真值
│   │   0.620 差一格);insample 面 0.450 = 幻覺(差 4 格)
│   ├─ in-sample 偏置首個逐點刻度(同段配對 Δ,4 折 med):
│   │   τ0.400 +8.79 → τ0.700 +63.10 bps,隨門檻單調放大
│   └─ 映射誤差:E_f=[−0.100,+0.170,−0.020,+0.050],
│       med|E| 0.075 vs 折間 IQR 0.070 = 形式 LARGE(貼線);
│       主源 f1(heldout 自 0.480 ≥+10、test 0.650 才轉正)
│
└─ Phase 2:GT-F′(修正版選點 gate,h60 p_side)
    τ* = min{τ: inner-val net@mk2≥+10 & n≥200}
       = [0.700, 0.480, 0.620, 0.600]
    ├─ ① test net@mk2 [+30.62,−1.29,+14.39,+6.47] Q1 +4.53 ✓
    ├─ ② tk10 med +2.43 ✓
    ├─ ③ n_live [342,29871,523,2510] ≥50 ✓
    ├─ ④ 鄰點 lo/hi med +7.40/+6.87 與 med* +10.43 同號 ✓
    └─ => 4/4 PASS = R-TH01 立案(saga 首次部署誠實選點過 gate)
        ├─ caveat 1:映射誤差貼線(L-XD02 限 fail 分支,未觸發)
        ├─ caveat 2:叢集去重會計 [+24.72,−1.45,−1.97,+3.04]
        │   Q1 −1.58 = 部署單位下弱化(L2 範圍)
        ├─ caveat 3:f1 承諾 +11.67 → 實現 −1.29(組合層保證
        │   非逐折;MTF 死區折第五次同型)
        └─ h30 transfer(記錄):τ*₍h30₎ → test 3/4 正 Q1 +7.45
```

## 判定

| Gate | 結果 | 產出 |
|---|---|---|
| Phase 1 三面 frontier | 描述性完成 | 部署誠實門檻 ≈0.600(test 0.620);in-sample 偏置刻度 +8.79→+63bps;三面同框協定 = 選 τ 宣稱標準模板 |
| GT-F′ | **4/4 PASS** | **R-TH01**:持出段選點可部署立案;R-TQ01 operating point 升級(inner-val 選點,p_side 絕對座標) |

不觸發:L-XD02(限 fail 分支)、RL/sizing/已關軸不重開;不加冕
(叢集去重弱化 + 出場腿 R-XD01 均屬 L2)。
詳見 [closure.md](closure.md) 與 [reports/round11_report.md](reports/round11_report.md)。
