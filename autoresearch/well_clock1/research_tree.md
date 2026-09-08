# Research Tree — well_clock1（兩時鐘井；用戶六點裁決 2026-09-07 開井）

ROOT：決策 / 觀測 / 執行三時鐘拆開量測——P1 W1 決策時刻分鐘級相位掃描（1-min 反應速度的經濟價值）；P2 oracle-conditional 三分解（事件內方向 MI / 事件可辨識 MI / 稀釋比）；P3 vol / 成交額 / CUSUM 事件時鐘 vs 固定 4h（T4 更新過程 null）；P4 兩時鐘裁決表。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。

├─✓ P0 | 1-min↔4h 對齊、funding 對齊、v5 PIT、事件基率、時鐘校準 | 對齊 9/9 幣 1.000、funding 1.000、v5 尾端無 NaN / 未來相關 −0.007；事件基率：H24 q0.90 valid onsets 150/58/60（僅 fold0 達 150 floor → 主讀數改認 pooled-valid，其餘觀察格）、H168 ≤ 23；**偏差記錄：固定 θ 校準 valid 間距偏 1.5–3.5× → 改 trailing-90d PIT 校準 8/9 格在 ±25 %** | PASS → [report](reports/wc1_p0_audit.md)
├─✓ P1 | 相位掃描 Φ × (整體 / 純延遲) × (nokeep / full / sig-only) + 翻倉子集 + bootstrap | **平坦**：nokeep Δ(±60) +0.09 / −0.06 皆在 CI95 內、不單調、曲線極差 0.26 < shuffled-sign p95 0.56–0.68；唯一 CI 排除 0 的 φ=+5（−0.17）鄰點 +1/+15 在 CI 內 = 孤立點；full 於 φ ≤ −120 轉差 = keep 錯位 artifact；純執行延遲翻倉 8,528 段 Δ 全在 ±1 bps、斜率 −0.006 bps/h | **P-1 成立** → [report](reports/wc1_p1_phase.md)
├─✓ P2 | Q_A / Q_B（全欄 / 去 vol、vol-matched、lead-time）/ Q_C + 控制 + 補充 | **Q_B 去 vol main +0.003（< +0.01）、lead ≥ 15 0/18、P3b 全負**；Q_A 4/4 過 Go 但 = onset 選擇機械效應（單邊 pseudo-onset q0.5/0.7 同 AUC 0.65–0.79、lead 60 歸零、onset 前逆向 dip 隨門檻單調）；Q_C pooled MI ≈ 0 / \|IC\| ≤ 0.08；U9 4h S0 全 null | **P-3/P-5 成立、P-2 機制性反預測** → [report](reports/wc1_p2_oracle.md) · [supp](reports/wc1_p2_supp.md) · [supp2](reports/wc1_p2_supp2.md)
├─☐ P3 | T0–T3 × (epoch / wall-clock) × U9 + T4 null + P3b | 待執行
└─✓ P4 | 裁決表 → closure | 第一列：1-min 於方向層收口（L-WC1-01）；前進 = well_gen12 新模態 gate | [closure](closure.md)
