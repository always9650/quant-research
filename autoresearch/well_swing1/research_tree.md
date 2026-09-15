# Research Tree — well_swing1（波段物件井：成本倍數強度期限結構 × 對稱 bracket 載體 × 波段狀態 / 位置消融；零 RL、零 frozen）

ROOT：2026-09-15 用戶九點裁決開井（spec 凍結 3168ebb，design.md）。打破「標籤 = 買賣時點」與「幅度必須經由方向變現」：每根 4h 決策 bar 對五個視界 t 問「t 內以成本 c = 14 bps 為單位的有號強度是幾倍」（S_t ∈ {0,1,2,3,5,8}，ordinal，事件嵌套），以**對稱 bracket**（不帶方向觀點）直接變現幅度；提案 1 波段狀態（S）/ 位置（P）以特徵區塊消融同框；gate 一律經濟讀數。P0 存活分析為區塊 P 的母體前置 gate。

├─⌛ P0 | 對齊 / 逐 bit 重建 / PIT 截斷斷言 / 基率 / KM–NA hazard × 替身 / per-bar / 成本表 | （執行中） → [p0](reports/wsw1_p0_audit.md)
├─⌛ P1 | 無條件 bracket 25 格 + 單向對照（零模型） | （執行中） → [p1](reports/wsw1_p1_bracket.md)
├─⌛ P2 | 25 頭 HGB × 臂 F / 臂 H × 配對 × 消融 × LOSO × 替身 300 × shuffle 20 × 1-min 複核 | （執行中） → [p2 main](reports/p2_main/report.md) · [p2 u8](reports/p2_u8/report.md)
├─○ P3 | 對 W1 獨立性 + 疊加 | 待 P2 → [p3](reports/p2_main/p3_report.md)
└─○ P4 | 裁決表 | 待 P3 → [closure](closure.md)
