# Round 9 Phase 1 報告 — top-q 深尾 battery + GT-E(maker 執行域)

**日期**:2026-07-20|**design**:FROZEN 2026-07-20(commit 7e539dc)|
**工具**:`gbdt_topq_probe.py` + `gbdt_topq_gate.py`(import 復用
g3/h7/h8 三凍結工具零改動)|**smoke**:ALL PASS(battery 手算玩具例、
seed 42/43 雙採樣器、32 引用 cell、v5/junk C00 f0 bit-identical、
posctrl MI_LB=ln3)

## 1. 執行摘要

**GT-E 裁決:v3_C00 四條件 4/4 全過 → 「maker 執行域可行性」立案
(僅立案,不加冕)。** 這是 gbdt saga 九輪(以及更早 RL 線)以來
**經濟層 gate 第一次過**。v5_C00 3/4 fail(E1 被 f1 肥尾折壓死)。
容量前提不變:top1% ≈ 每天 4–6 叢集、中位長 1–2 分鐘,滑價/佇列/
maker 成交率三層未解,均不在本輪範圍(design §4.5 明文)。

- 重生面:24 full fits(v5 C00+S36 16 + v3 C00 8)score_ic 全數
  bit-identical(五度零事故,L-3C05 模式);battery 為零 fit numpy
  後處理;錨點 proba npz 16 件入 repo(28MB)。
- null 翼:20 offsets × 兩載體(cap 120k),tail 統計量帶
  v3 [p5 −7.71, p95 +3.09]、v5 [−5.30, +1.96]。

## 2. GT-E 主表(C00,h60,c=10,maker2 RT;門檻=部署誠實形)

### v3_C00(4/4 PASS)

| 條件 | per-fold | 統計量 | 門檻 | 裁決 |
|---|---|---|---|---|
| E1 top1% net@mk2 Q1>0 | +24.10 / +16.51 / +5.64 / +11.95 | Q1=+10.37 | >0 | **PASS** |
| E2 top5% med>0 | +13.96 / +0.61 / +4.05 / +3.81 | med=+3.93 | >0 | **PASS** |
| E3 f0 top5% > null p95 | +13.96 | vs +3.09(n=20) | real>p95 | **PASS** |
| E4 top1% 叢集去重 med>0 | +20.47 / +9.46 / +3.80 / +6.64 | med=+8.05 | >0 | **PASS** |

輔助讀數(記錄):top1% net@**taker10** per-fold +16.10 / +8.51 /
−2.36 / +3.95(med +6.23,3/4 折正)——v3 深尾在 taker 假設下都只差
f2 一折;hit(move-only)0.706 / 0.715 / 0.602 / 0.586;n_live
979 / 648 / 1053 / 843(< 名目 1150,v3 的 train 尾段門檻方向偏緊)。
h30 transfer 同向(top1% mk2 +14.32 / +8.38 / +10.37 / +9.72,
4/4 正)。maker4 敏感度:E1 向量 +22.10 / +14.51 / +3.64 / +9.95,
Q1 仍 >0(結論對 2→4bps RT 不敏感)。

### v5_C00(3/4 FAIL;E1 killed)

| 條件 | per-fold | 統計量 | 裁決 |
|---|---|---|---|
| E1 top1% Q1>0 | +9.36 / **−8.85** / +12.15 / +2.27 | Q1=−0.51 | **FAIL** |
| E2 top5% med>0 | +4.82 / −3.55 / +5.47 / +1.21 | med=+3.02 | PASS |
| E3 f0 top5% > null p95 | +4.82 vs +1.96 | | PASS |
| E4 叢集去重 med>0 | +5.98 / −4.84 / +1.76 / +0.36 | med=+1.06 | PASS |

**f1 指定觀察 cell**(design §3.3):top1% hit=0.700(七成命中)但
net@mk2 −8.85、叢集去重後 −4.84——2026-07-20 逐筆分解 session 的
「hit 72.2% 但瀑布肥尾」在部署誠實門檻下完整複現。**session 分解的
載體是 v5(第八輪 preds);v3 載體的深尾此前從未被逐筆分解過,
本輪首測即 4/4。**

## 3. 關鍵發現

1. **「排序活、尾巴死」需要載體限定詞**:v5-139 尾巴死(f1 肥尾),
   v3-94 尾巴在 maker 假設下活(四折全正、null 帶外、叢集去重後仍
   med +8.05)。與 L-3C03/L-HP02(v5 監督端雙重終局、排序基準維持
   v3-94)方向一致——v5 的高維稀釋不僅傷 score_ic,也傷深尾品質。
2. **門檻校準讀數(裁決點 B 記錄件)**:v5 側 train-分位門檻比
   test-分位**鬆**(f0 h60 q1%:n=2603 vs 名目 1150,net +9.36 vs
   +14.41)→ design §2B「in-sample 偏置方向為保守」的先驗在 v5 側
   **被否證**(score 分佈整體右移使門檻偏低);v3 側方向相反(n_sel
   < 名目)。兩版差異已入 smoke log;gate 一律用部署誠實形,不受此
   影響。
3. **S36 記錄件(非 gate)**:第八輪 score_ic 選出、test score_ic
   輸給 C00 的 S36,其 v5 深尾 h60 top1% mk2 四折 +14.55 / +17.54 /
   +32.59 / +11.33 全正——**含 f1**。score_ic 排序與尾部經濟排序
   明顯脫鉤,正是 Phase 2「經濟判準選擇軸」要正式檢定的現象(其
   junk 對稱協定將提供選擇噪音帶)。
4. **經濟 NoGo 敘事更新**:前九輪「每筆 +1.6bps ≪ 10bps taker」的
   均值敘事,對 v3 深尾 + maker2 不成立;但立案≠可交易——容量
   (~5 叢集/天 × 2min)、滑價、maker 未成交風險為明文未解前提。

## 4. 產出物

- `results_topq.tsv`(72 battery 列:2 載體 × {C00,S36} × 2h × 4 折
  × 3q,S36 僅 v5)/`results_null.tsv`(40 列)/`preds/`
  (16 npz,錨點限定)。
- 全程 fits:24 full + 40 capped ≈ 33 min(投影 50 min 內)。
