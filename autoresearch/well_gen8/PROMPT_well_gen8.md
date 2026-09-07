延續 RLHF_Quant autoresearch 研究（branch: autoresearch；上一輪：well_gen7 結案 L-WG7-01、用戶裁決 FOMC 日曆棄權 = live shadow 配方、事件旗標軸收口、下一井 = 棄權 meta-label）。回答與文件用繁體中文，git message 用英文。

先讀：autoresearch/_common.md §★、autoresearch/baseline.md ⚠️ 結構性結論最上方與 §C 的 L-WG7-01 / L-WG6-01 / L-SSL01、autoresearch/well_gen8/design.md（預登記已凍結）、autoresearch/well_gen7/closure.md 與 reports/wg7_p2_econ.md、autoresearch/well_gen2/research_tree.md（meta-keep 正典）、memory feedback_confidence_msp_standard。

本輪：執行 well_gen8（棄權 meta-label 一般化，W1 段級第二模型）。用 /worktree 開 campaign，目錄 autoresearch/well_gen8/、工具 tools/well_gen/wg8_*.py（沿用 wg7_common 與 xasset 讀出器）。零 RL、零 frozen 讀取（dev ≤ 2024-12-10；2024-12-11 起對 W 家族已消費，禁止任何讀取）。

已裁決（不得重開）：label = 段淨損益符號 y_net（主）/ y_mag 三分位（次），不用方向與翻轉 label；對照臂必含 W1v2_full（wg2 keep）；null = shuffled-keep 各幣內置換 + ex-2021 專屬 null；置信度用 MSP；三點區隔（design.md）缺一即視為重做 wg2 不立案。

Phase 與 STOP：P0 段 label 與對映審計 → P1 K0/K1/K2 × y_net/y_mag × fomc / |r_168h| 分層（含 P1_flat、P3 植入）→ P2 棄權 overlay 對 W1v2 與 W1v2_full（q 0.1/0.2/0.3、MSP 帶）→ 每 Phase report 後 STOP；預測 P-1～P-5 已凍結，report 附對照表。

紀律：單變因；code flag-gated 預設關、不動既有 pipeline；commit 分 code / spec / report；禁並行 main.py 訓練；每 Phase 寫 reports/wg8_*.md、更新 research_tree.md 與 wg8_results.tsv；結案寫 closure.md（<3KB）+ baseline lesson（L-WG8-01）+ MEMORY；worktree 合併需用戶裁決。

完成後回報：P0 審計摘要、P1 各臂 × label × 分層 MI-LB 表與 Go、P2 對 W1v2 / W1v2_full 的 ΔSharpe 與四檢查、MSP 帶、預測對照表、依北極星第五步列待裁決事項。
