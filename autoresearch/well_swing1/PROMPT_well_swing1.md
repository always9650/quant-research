延續 RLHF_Quant autoresearch 研究（branch: autoresearch；上一輪 w1_resid1 / s6_maker1 / rulelib_htf1 結案，2026-09-15 用戶裁決開新井）。回答與文件用繁體中文，git message 用英文。

先讀：autoresearch/_common.md §★、baseline.md ⚠️ 與 §C 的 L-S5-01 / L-S5-02 / L-S6-02 / L-S6B-01 / L-RL1-01 / L-WSAT1-01 / L-WG7-01 / L-WG8-01 / L-WG11-01 / L-XT01 / L-S6M-01 / L-W1R1-01、autoresearch/well_swing1/design.md（預登記已凍結，spec commit 3168ebb）、rulelib_htf1/closure.md、well_sat1/closure.md、memory feedback_icmi_balanced_method / feedback_confidence_msp_standard / feedback_audit_instrumentation。

本輪：執行 well_swing1（波段物件井）。用戶九點裁決（2026-09-15）：標籤軸當實驗軸且 gate 只認經濟讀數、提案 1 狀態 / 位置同框消融偏好位置且 leg 狀態逐 bar 因果重算、提案 2 成本倍數強度 × t 期限結構、觀測視窗配對視界、對稱 bracket 載體、成本 14 bps 來回與 S5 一致、n ∈ {1,2,3,5,8}、U9 照舊主報 BTC / ETH、pooled 多標的 + LOSO。用 /worktree 開 campaign，目錄 autoresearch/well_swing1/、工具 tools/well_gen/wsw1_*.py（import 重用 wg8_common / rl1_common / wsat1_common / s6m_engine）。零 RL、零 frozen 讀取（dev < 2024-12-11，含視界尾端）。執行前檢查無其他 tools/well_gen 或 main.py 程序在跑。

Phase 與 STOP：P0 審計 + 存活分析（對齊 / 標籤逐 bit 重建 200 / PIT 時戳斷言 / 基率 / KM–NA hazard × 替身 block bootstrap null × 幅度與時間兩座標 × per-bar 口徑 / 成本表；區塊 P kill 條件）→ P1 無條件 bracket 25 格基線 + 單向對照 → P2 二十五頭 HGB × 臂 F / 臂 H × 配對子臂 × 消融 base/+S/+P/+S+P × LOSO × BTC 1-min 成交複核（替身 null 300、shuffle 20、噪音錨）→ P3 對 W1 獨立性（ts+1 日對齊、corr / 尾部共現、疊加 bootstrap）→ P4 裁決表 → 每 Phase report 後 STOP；預測 P-1～P-7 已凍結，report 附對照表。

紀律：單變因；code flag-gated 預設關；commit 分 code / spec / report；每 Phase 寫 reports/wsw1_*.md、更新 research_tree.md 與 wsw1_results.tsv；結案 closure.md（<3KB）+ baseline L-WSW1-01（campaign #65）+ MEMORY；worktree 合併需用戶裁決。
