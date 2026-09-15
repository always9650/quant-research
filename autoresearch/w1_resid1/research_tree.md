# Research Tree — w1_resid1（W1 段級 meta-label × 1-min 殘差；零訓練）

ROOT：09-14 方案表第 7 項——「W1 當訊號、1 分鐘當殘差特徵」在配置層的最後一格；wg12 模態 gate 骨架逐字沿用，新模態 C6 = 決策時刻 1-min 殘差八欄。spec 凍結 256b8a6。

├─✓ P0 | C6 覆蓋 / PIT | 19,978 段 100% 有限、staleness 0 → [p0](reports/w1r1_p0_audit.md)
├─✗ P1 | C6 + N0 + 控制 × y_net / cs24 / vs5 × 3 折 | C6 Δ 中位 y_net −0.0057、cs24 −0.0025、vs5 −0.0104，folds_pass 0/9；N0 噪音錨 +0.004/+0.000/+0.003 > C6；植入控制過（flat +0.30～+0.42）→ [summary](reports/p1_main/summary.tsv)
└─○ P2 | 不開 → [closure](closure.md)
