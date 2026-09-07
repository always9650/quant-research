延續 RLHF_Quant autoresearch 研究（branch: autoresearch；上一輪 well_gen9 結案 L-WG9-01、W1 段級第二模型三目標全收口）。回答與文件用繁體中文，git message 用英文。

先讀：autoresearch/_common.md §★、baseline.md ⚠️ 與 §C 的 L-WG9-01 / L-WG8-01 / L-XDA01 / L-SSL01、autoresearch/well_gen10/design.md（預登記已凍結）、well_gen9/closure.md、xasset_daily_attention/closure.md、memory feedback_confidence_msp_standard。

本輪：執行 well_gen10（path/log-signature 編碼 × 關係型 label：cs24 主、ll24 / csrank24 次、dir24 參照；S0 / SIG / SIG+S0 三臂；P2 為 W1v2_full 橫斷面 tilt 與純橫斷面 L/S）。用 /worktree 開 campaign，目錄 autoresearch/well_gen10/、工具 tools/well_gen/wg10_*.py（import wg8_common / wg9_common）。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。執行前檢查無其他 tools/well_gen 或 main.py 程序在跑。

Phase 與 STOP：P0 審計 → P1 三臂 × 四 label × |r_168h| / BTC 衝擊分層 + P1_flat / P3 Lévy-area 植入 → P2（僅 cs24 於 SIG 臂過 Go 且邊際成立）→ 每 Phase report 後 STOP；預測 P-1～P-5 已凍結，report 附對照表。

紀律：單變因；code flag-gated 預設關；commit 分 code / spec / report；每 Phase 寫 reports/wg10_*.md、更新 research_tree.md 與 wg10_results.tsv；結案 closure.md（<3KB）+ baseline L-WG10-01 + MEMORY；worktree 合併需用戶裁決。
