# btcusdt_1min_label_redesign — research tree

```
方向 2:label engineering(project_ic_label_cost_vol_validation 留下的 1-min 縫隙)
│
├─ Phase 0 校準讀數(零 fit,isotonic on p_iv/r_iv)
│    τ* spread 0.220 → π* spread 0.096(≥0.05:非主要校準漂移)
│    f1–f3 近純漂移(0.031)/ f0 真離群;π̄=0.511 四折 heldout 全正
│
├─ Phase 1 標籤族網格(30 = TB 5 × CUSUM 3 × uniq 2;hysteresis k 零 fit 軸)
│    smoke 4/4(退化極限 bit-identical;k=1 錨重現 round-11 literal)
│    ├─ Stage A fold0(30 fits):top-4 全 CUSUM OFF;tb2x1 領先 +27.90
│    ├─ Stage B(12 fits):tb2x1 死於 f2 無選點;冠軍 tb1.5x1.5_cu0_uw1 k=3
│    │    heldout med₄ +19.17,τ*=[0.68,0.48,0.60,0.58]
│    └─ champion test 單讀(4 fits):n_clu 38/2125/36/237;mk2 NaN/−1.21/NaN/+7.85
│         R1-a ①③ FAIL → 判定樹分支一
│
└─ 判定:NoGo(L-LR01)。tape/競爭檢定零消費;R2–R4 不立案;
   R-DC01 維持唯一存活操作點。橋接讀數:型態(a) 佔 29–38% 為真,
   但標籤層不可分離(details → closure.md)
```
