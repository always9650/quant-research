延續 RLHF_Quant autoresearch（branch: autoresearch；上一輪 well_gen10 結案 L-WG10-01，價格內編碼軸對關係型標籤收口）。回答與文件用繁體中文，git message 用英文。

先讀：_common.md §★、baseline.md ⚠️ 與 §C 的 L-WG10-01 / L-WG8-01 / L-UNI-03 / L-WG6-01、well_gen11/design.md（預登記已凍結）、well_gen2/reports/wg2_read.md（agree 720h 正典）、crypto_universal/closure.md。

本輪：執行 well_gen11（多尺度一致：H={72,168,336,720,1440}h 符號投票，A0 agree720 參照、A3 vote 主、A1/A2/A4/A5/A6/A7 只報；三載體 w1v2 / nokeep / full；shuffled-multiplier + shifted-sign 兩種 null + ex-2021）。用 /worktree，目錄 autoresearch/well_gen11/、工具 tools/well_gen/wg11_*.py。零 RL、零 frozen 讀取。執行前檢查無其他 tools/well_gen 或 main.py 程序在跑。

Phase 與 STOP：P0 符號對齊審計 → P1 投票單調性 + 各 horizon 單獨 agree vs shifted-sign null → P2 八臂 × 三載體經濟 gate（主判定 A3@full：兩 null、ex-2021、逐年、曝險 ≥ 0.35、逐幣 ≥ 6/9）→ 每 Phase report 後 STOP；預測 P-1～P-5 已凍結，report 附對照表。

紀律：單變因；code flag-gated；commit 分 code / spec / report；每 Phase 寫 reports/wg11_*.md、更新 research_tree.md 與 wg11_results.tsv；結案 closure.md（<3KB）+ baseline L-WG11-01 + MEMORY；worktree 合併需用戶裁決。
