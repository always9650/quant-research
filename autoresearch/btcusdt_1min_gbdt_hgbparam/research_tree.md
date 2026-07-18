# research_tree — btcusdt_1min_gbdt_hgbparam(gbdt 監督 probe 第七輪)

```
gbdt 一~六輪(wf → 3class → 3class_v5 → w1v5 → actionlabel → tte → tte_reg;HGB 超參數自第一輪全程凍結)
└── 本 campaign(方法學保險絲):唯一修改軸 = HGB 超參數空間;假說 = 六輪「統計活、天花板低」是否部分為凍結點 artifact(欠擬合側?)
    ├── 設計凍結(3b50478):random N=30(seed 42 採樣器 + 全精度 literal + cost guard 8×)/ 載體 3C c10 h60 調參 + h30 transfer + qdiag 翼 / train 側 inner-val 選擇(343560/1440/115000,兩段式 top-8)/ 配對 Δ-null 取代 null-of-max(test 側立論=單一預固定 config,curse 方向保守)/ GT-H1 三條件 + GT-H2(<0.90/<0.95)/ 判定樹 K-OF/K-R/GO-minor/GO-major + IC→bps 經濟免疫翻譯 + 換錨規則預寫死
    ├── smoke ×2 環境 ALL PASS:採樣器復現、inner assert、posctrl@H04 ln3、C00 f0 bit-identical(+0.14627)、成本校準 ratio 1.33
    ├── Stage A(31 config × fold0 inner,15.3min):top-8 全部比 C00 輕(2.5–16 有效單位);高 boosting/容量墊底(H02/H05/H14/H18/H20 = 0.069–0.086 vs C00 0.120,近單調)→「欠擬合側」假說反向
    ├── Stage B(27 fits):winner H22(d3/8 葉/120 it/lr 0.024,~2.8 單位)inner med +0.10741 vs C00 +0.10114(Δ+0.00627,在 Δ-null 帶 ±0.02 內);top-8 全 > C00 但全距僅 0.0063 = 平坦高原;posctrl 修 tied-column retry 後 ln3
    └── 判定:NoGo K-OF(test 16 fits + null 40 + qdiag 6,~11min)
        ├── C00 test 8/8 bit-identical(L-3C05 三度)
        ├── GT-H1 0/3:配對 Δ h60 med −0.00217(Q1 −0.00432)、h30 −0.00408 vs null p95 +0.01891;inner→test 收縮 −0.0084(curse 直測)
        ├── GT-H2 fail:winner ratio 0.9703/0.9847 > C00 錨 0.9528(逐位復現)——輕模型壓縮條件 IQR 更少,τ 條件熵對容量雙向不敏感(L-TT03 三次確認,tte 復活條件未觸碰)
        └── 經濟翻譯分支未觸發;錨不換
```

結論:**L-HP01** —— 容量軸關閉;凍結點位於平坦高原(非欠擬合側,
容量向上單調有害);前六輪統計層結論獲容量免疫背書;跨市場第三例
「容量非瓶頸且反向有害」(TW bias-variance / L-3C03 / composite
ceiling 同族)。詳見 [closure.md](closure.md)。
