# Research Tree — well_gen8（棄權 meta-label 一般化；北極星「校準+棄權」井，用戶裁決順序第二）

ROOT：第一模型（W1 規則）判方向、第二模型只判「這段值不值得持有」——label = 段 maker+funding 淨損益符號 y_net（主）/ sig·seg_fwd 三分位 y_mag（次）；臂 K0（wg2 五段特徵）/ K1（+日線 14 + vol_size）/ K2（+wg7 二階 OOS 機率）；棄權 τ 由校準切片 MSP 分位定；對照臂含 W1v2_full。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 e800990。

├─✓ P0 | 段 label 與對映審計 | y_net 會計 = wg7 basket / wf1 arm_net 逐段零差；purge 1 日 ≥ 段視界 24h；日線列對映零前視（陳舊 0–20h）；y_net ≠ y_wg2 僅 0.47% 段（funding 翻轉）；K2 只在 fold 1/2 可讀 | Keep → [report](reports/wg8_p0_audit.md)
├─✗ P1 | K0/K1/K2 × y_net/y_mag × fomc / \|r_168h\| 分層（null 20） | **y_net 三臂全 ≤ null**（K0 −0.003、0/3 折）；y_mag K0 +0.016（2/3）形式 Go；K1 − K0 = −0.015 / −0.009；K2 − K1r = +0.008 / +0.002 但 K2 ≤ null；唯一 > null 層 = r168_hi（P-5 反預測） | y_mag Go(formal) → [report](reports/wg8_p1_probe.md)
│  ├─✓ P1_flat | K0 線性植入 | +0.409 3/3 | 管線有效 |
│  └─✓ P3_plant | K0 非線性弱植入（真實量級） | +0.032 3/3 | +0.03 級訊號可讀 → y_net 讀數 = 無訊號 |
└─✗ P2 | 棄權 overlay 對 W1v2 / W1v2_full（q 0.1/0.2/0.3、MSP 帶、shuffled-keep null 300 + ex-2021 null） | @W1v2：y_net +0.017 ≤ null；**y_mag +0.24～+0.35 過 gate（5 seed 5/5，≈ wg2 keep +0.27）**；@**W1v2_full：全 ≤ null**（y_net −0.110、y_mag −0.140、msp −0.081；5 seed 0/5）；MSP top 1% = 最好段（+97 bps，P-4 成立）；歸因：y_mag 棄權 = 高 vol / 過度延伸段，被 agree 或 keep 任一吸收 | **GateFail（= 重做 keep）** → [report](reports/wg8_p2_econ.md) · [closure](closure.md)
   └─⚠ supp | wg2 keep 程序消融 | 年度 WF → K=3：+0.27 → +0.05；正則化+校準讀出器 → ≈ 0；年度 WF 換 HGB seed → +0.05～+0.32（gate 3/5） | **keep 的 dev 邊際落在程序擾動離散帶內** → live 並列監測 keep vs no-keep（待裁決） |
