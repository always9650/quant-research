# Research Tree — well_clock1（兩時鐘井；用戶六點裁決 2026-09-07 開井）

ROOT：決策 / 觀測 / 執行三時鐘拆開量測——P1 W1 決策時刻分鐘級相位掃描（1-min 反應速度的經濟價值）；P2 oracle-conditional 三分解（事件內方向 MI / 事件可辨識 MI / 稀釋比）；P3 vol / 成交額 / CUSUM 事件時鐘 vs 固定 4h（T4 更新過程 null）；P4 兩時鐘裁決表。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。

├─☐ P0 | 1-min↔4h 對齊、funding 對齊、v5 PIT、事件基率、時鐘校準 | 待執行
├─☐ P1 | 相位掃描 Φ × (整體 / 純延遲) × (nokeep / full / sig-only) + 翻倉子集 + bootstrap | 待執行
├─☐ P2 | Q_A / Q_B（全欄 / 去 vol、vol-matched、lead-time）/ Q_C + 控制 | 待執行
├─☐ P3 | T0–T3 × (epoch / wall-clock) × U9 + T4 null + P3b | 待執行
└─☐ P4 | 裁決表 → closure | 待執行
