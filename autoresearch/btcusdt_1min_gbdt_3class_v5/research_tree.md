# Research Tree — btcusdt_1min_gbdt_3class_v5

```
btcusdt_1min_gbdt_3class（0/15 NoGo；L-3C01 robust label / L-3C02 oversampling 關閉）
└── 本 campaign：操作變因 = 特徵集 v5-139 取代 v3-94（3-class score 排序基準工具鏈是否升級）
    ├── 前置
    │   ├── MTF 死欄剔除不替換（DEFAULT_SPECS 7435aa5 + params.py 1cd17c2，9→7 specs）→ v5 = 139 特徵
    │   ├── cache 重建 ×2（第一次只修 fallback 白跑）＋逐欄驗收（家族數吻合、無 NaN/inf/恆零）
    │   ├── fold 幾何 Date 重對齊（offset 1340；HEAD_DROP 3660 / DEV_END 2290888；四折 epoch assert）
    │   ├── MTF fold0 頭部零區 caveat 預登記（vH100_1D 非零起點 row 424711）
    │   └── Layer 1 QA（97 strong_test；_lib.py v5 dispatch 修復 d32a620）
    ├── 主網格 V5 W0 × 5h × 3c × 4 折 = 60 cell（null/posctrl 於 v5 X 重校準；posctrl 12/15 ≈ ln3）
    ├── junk 對照臂（94 真 + 45 roll/shuffle 假欄，c=10 × 5h × 4 折 = 20 cell）
    └── 判定：0/5 GO
        ├── G1 h30/60/240 邊際過 = median 配對假象；per-fold diff median h1/5/30/60 全負
        ├── G2 0/5（Q1 全負，跨折不一致）
        ├── G3 0/5（argmax −8.3~−9.4bps；top-q / E2 同負）
        ├── K1 觸發（h5/30/60 Δ_V5 < Δ_JUNK = 稀釋劣於純噪音）；h240 唯一超 junk 但貼 null 帶 0.068
        ├── Q-C：V3core ~92% 訊號；MTF 唯一真小貢獻（+0.018 最佳折）跨折不穩；Residual/其餘 ≈ 0
        └── Q-D：前輪 E2 邊界格（h1/c10 2/4 折正）0/4 不複現 → L-3C04
```

結論：**L-3C03**（特徵表徵軸 v3→v5 監督端關閉；排序基準維持 v3-94）+
**L-3C04**（E2 邊界觀察降級）。詳見 [closure.md](closure.md)。
