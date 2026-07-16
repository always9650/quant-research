# Research Tree — btcusdt_1min_gbdt_3class_w1v5

```
btcusdt_1min_gbdt_3class（L-3C01 robust label ✓ / L-3C02 weighting 關）
btcusdt_1min_gbdt_3class_v5（L-3C03 表徵軸關 / L-3C04 E2 邊界格降級）
└── 本 campaign（使用者 2026-07-16 明示重開）：操作變因 = class_weight（W1）× 特徵集（v3-94/v5-139）交互項
    ├── 假說：v5 細節特徵（Residual 等）被 flat 主導 loss 掩蓋，balanced weighting 解鎖 → ±1 判別力（非僅 recall）提升
    ├── 前置
    │   ├── probe flag-gated 升級（--allow-w1 / --hier-metrics / --posctrl-strict / --posctrl-only；v3 預設路徑 A/B smoke byte-identical）
    │   ├── posctrl strict 驗證 10/10 ≈ ln3（前輪 3 NaN 格全修復）
    │   └── V5W0R 讀數補算重現 20 cell：score_ic 與前輪 V5 bit-identical（max|Δ|=0）
    ├── 主網格 V5W1 × 5h × 3c × 4 折 = 60 cell（唯一新實驗；v3W0/v3W1/v5W0 讀前兩輪 TSV）
    └── 判定：0/5 GO；GI 交互 0/5；K1 觸發
        ├── GI-1（per-class AUC 交互）0/5：Q1 全負；h1 Δauc_p1/m1 在 W1 下反降（−0.010/−0.016）
        ├── GI-2（score_ic 交互）1/5 邊際（h5 +0.0020 ≈ IQR/28）不構成訊號；h240 交互顯著負（−0.0153）
        ├── GI-3（方向通道）2/5 微正但量級 ≈ H(D) 的 0.04%；h1/h5 MI 位移集中在 M 通道（校準鄰接）
        ├── manipulation check 過：h1 rec+1 6.1× / n_trades 21.4×，dose-response 隨 flat 佔比單調（與 v3 前輪同構）
        ├── G3 0/5（argmax −8.3~−11.4bps）；top-q W1−W0 <0.1bps；E2 30/30 負、W1 h1 switch 成本爆炸（第七次經濟死）
        └── Q-R 依預登記略過（GI 全不過，假說前提死）
```

結論：**L-3C05**（weighting×表徵交互 = null 到負；不平衡處理軸終局關閉，
未來 operating point 一律 prior correction / threshold 移動）。
詳見 [closure.md](closure.md)。
