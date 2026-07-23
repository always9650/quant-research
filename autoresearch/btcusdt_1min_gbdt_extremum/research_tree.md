# research_tree — btcusdt_1min_gbdt_extremum

```
L-TT01 終局軸記名重開(用戶指示):極值事件進場軸
└── gbdt_extremum(2026-07-23,一日結案;R-XT01 + L-XT01)
    ├── design FROZEN(1252ee6;A–J 全預設 + 用戶修訂 a/b)
    │   ├── A: DEF1 單邊未來窗 / DEF2 雙邊置中 / DEF3 zigzag(訓練 cell=DEF×天然量法)
    │   ├── B: θ=10 log-bps 主(=成本尺度);20 僅 G0a 敏感度
    │   ├── C: W ∈ {30,240,1440}
    │   ├── D: G0 四 gate;null p99 裁決/p95 雙報/[p95,p99) 灰帶記名
    │   └── F/G: R-TH01 min-τ 選點 + vol-matched null;test 單點消耗記名
    ├── G0 零 fit(smoke 6/6;<1min)
    │   ├── guard 8/9 PASS(kill switch 未觸發;DEF2×1440 容量淘汰 427<500)
    │   ├── G0b: DEF1 方向 corr 0.50→0.20;DEF2/DEF3 0.02–0.18
    │   └── G0d: nowcast 洩漏發現(DEF3 IC 0.57 掛在 Return_1)
    ├── S1(24 fits,C00)stat 6/6 過;選點面 med≈+10=停止規則機械產物
    │   ├── 事故①: τ=0 巨型叢集 break bug →「24/24 無解」artifact,修正後全網格掃描
    │   └── frontier=高原非尖峰(DEF2×240 f1 全 22 格 med≥+11.9)
    ├── S1b A/B 硬化(56780/1440/56780;≥3 折;記名收緊)
    │   ├── PASS: DEF1×240 / DEF2×30 / DEF2×240(B 面 real > vm p99)
    │   ├── GREY: DEF1×1440;FAIL: DEF1×30 / DEF3(僅 f1 一折)
    │   └── 事故②③: npz f3 尾 58 列(pre-flight 攔截,test 零耗)/cwd 漂移(argparse 攔截)
    ├── s1t 一次性 test 驗證(單次消耗強制;12 重生 IC 錨 5e-5)
    │   ├── DEF2×240: 4/4 折 [+8.36,+8.00,+9.77,+8.78] 逐折勝 p99;tk10 +0.57
    │   ├── DEF2×30: 3 折 comb +8.74(p99 +0.70);tk10 +0.74
    │   ├── DEF1×240: h60 comb +4.84(f2 折層未過);hW240 +13.04/tk10 +5.04(taker-robust)
    │   └── 方向重疊 corr(s, R-TH01 score) 0.20–0.74(記錄不裁決)
    └── 判定:R-XT01 記錄件(不加冕)+ L-XT01
        ├── nowcast 半死(DEF3/DEF1×30 折廣度)/forecast 半立記錄
        └── 前進選項:正交化輪 / L2(兩客戶)/ 記名補充輪;RL 不重開
```
