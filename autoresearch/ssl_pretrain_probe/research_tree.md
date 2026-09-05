# Research Tree — ssl_pretrain_probe（自監督預訓練探針，價格內唯一未開方向）

ROOT：4H PIT 語料（333 標的含下市，≤ 2024-12-10，逐折截斷）自監督預訓練 → 凍結 encoder → 日線 crypto 池 r5/cs5/pool5 同 HGB 讀出（沿用 xasset 讀出器/null/Go）。零 RL、零 frozen 讀取。

├─✓ P0 | 語料建構 + PIT 審計 | 1.62M bars / 333 標的 / 25 檔 dev 內下市納入；截斷=dev 決策點；因果性 max|Δ|=0；9 幣 perp/spot corr ≥0.995 | Keep → [report](reports/p0_corpus_audit.md)
├─✗ P1 | S1/S2/S3 vs A/A+/C（逐折預訓練，null 20） | 15 格點 Go 0 / folds_pass 0；S1/S2 ≈ null ±0.005；S3 r5/pool5 深負（自信錯誤轉移）；C ≈ S | GateFail → [report](reports/p1_ssl_probe.md)
│  ├─✓ P1_flat | 六臂 3/3 | 讀出管線有效 |
│  ├─✓ P2 must-fail | 六臂 ≤ null | encoder 無橫向通道（結構） |
│  └─✓ P3 | 植入 regime 可學性 | S1 +0.415 / S2 +0.364 / S3 +0.583 ≫ 0.10 | CtrlPass → reports/p3_plant_plant.tsv
└─○ P2 消融 | 語料規模 / epoch / 微調 | 未進（STOP；val 對語料規模已飽和） | — → [closure](closure.md)
