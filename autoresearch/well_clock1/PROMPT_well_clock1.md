延續 RLHF_Quant autoresearch 研究（branch: autoresearch；上一輪 well_gen10 / well_gen11 結案，北極星生成清單 (a)–(d) 全測畢、價格內模態於 4h/日線窮盡）。回答與文件用繁體中文，git message 用英文。

先讀：autoresearch/_common.md §★、baseline.md ⚠️ 與 §C 的 L-MO13 / L-S6B-01 / L-LR01 / L-WG7-01 / L-WG9-01 / L-WG11-01、autoresearch/well_clock1/design.md（預登記已凍結）、well_gen11/closure.md、btcusdt_1min_l2_exec/closure.md（R-L201）、memory feedback_icmi_balanced_method / feedback_confidence_msp_standard。

本輪：執行 well_clock1（兩時鐘井）。用戶六點裁決（2026-09-07）：兩時鐘設計、事件驅動採樣入實驗、不做加權/不重做段級第二模型、量 1-min 反應速度對 W1 的經濟價值、oracle-conditional IC 重測、機會於時間軸與 vol-time 軸皆稀疏。用 /worktree 開 campaign，目錄 autoresearch/well_clock1/、工具 tools/well_gen/wc1_*.py（import wf1_run / wg7–wg10 common）。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。執行前檢查無其他 tools/well_gen 或 main.py 程序在跑。

Phase 與 STOP：P0 審計（1-min↔4h 對齊、funding 對齊、v5 cache PIT、事件基率、時鐘校準）→ P1 相位掃描（Φ 13 相位 × 整體平移 / 純執行延遲 × 三載體 + 翻倉子集 + paired block bootstrap）→ P2 三分解（Q_A 事件內方向 / Q_B 事件可辨識含去 vol + vol-matched + lead-time / Q_C 稀釋比 + P1_flat / P3_plant 控制）→ P3 事件時鐘（T0–T3 × 兩變體 + T4 更新過程 null + P3b）→ P4 裁決表 → 每 Phase report 後 STOP；預測 P-1～P-6 已凍結，report 附對照表。

紀律：單變因；code flag-gated 預設關；commit 分 code / spec / report；每 Phase 寫 reports/wc1_*.md、更新 research_tree.md 與 wc1_results.tsv；結案 closure.md（<3KB）+ baseline L-WC1-01 + MEMORY；worktree 合併需用戶裁決。
