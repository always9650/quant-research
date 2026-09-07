延續 RLHF_Quant autoresearch 研究（branch: autoresearch；上一輪：well_gen8 結案 L-WG8-01、wg2 keep live shadow 並列裁決）。回答與文件用繁體中文，git message 用英文。

先讀：autoresearch/_common.md §★、autoresearch/baseline.md ⚠️ 結構性結論最上方與 §C 的 L-WG8-01 / L-WG7-01 / L-XO01 / L-TM01 / L-LR01、autoresearch/well_gen9/design.md（預登記已凍結）、autoresearch/well_gen8/closure.md 與 reports/、autoresearch/btcusdt_1min_exit_oracle/closure.md、autoresearch/btcusdt_1min_tailmgmt/closure.md、memory feedback_confidence_msp_standard。

本輪：執行 well_gen9（止損柵欄 first-passage meta-label 井，W1 段級路徑型第二模型）。用 /worktree 開 campaign，目錄 autoresearch/well_gen9/、工具 tools/well_gen/wg9_*.py（wg7_common / wg8_common 段表與對映、xasset 讀出器、wg8_p2_econ 經濟 gate 以 import 重用，不複製）。零 RL、零 frozen 讀取（dev ≤ 2024-12-10；W1 段 ts + h ≤ 2024-12-11）。執行前與每 Phase 前檢查無其他 tools/well_gen 或 main.py 程序在跑，否則暫停等待（不互搶運算資源）。

已裁決（不得重開；以 design.md 凍結版為準）：
- 主 label `sl_hit(k=1.5,h=24h)`：W1 段自 ts+4h 起，依 sig 方向以 4h High/Low 路徑計不利偏移，h 內先觸 −k·σ_d（σ_d 與 W1v2 σ 同源）記 1、時間柵欄到期記 0；不設止盈。網格 k∈{1.0,1.5}×h∈{24h,72h} 只作穩健性。次 label `mae24` 連續。seg_sign24 已取消（= wg8 y_net 不可學）。禁止任何以標的未來報酬為目標的 label。
- 臂：A（wg7 日線 own feats + 段入場相對量 |r_168h|/σ、σ*/σ、距翻轉天數）vs A-path（A + 4h 路徑特徵：前 24/72h MAE/MFE/σ_d、前段觸柵、hl_4h/σ_d、週末旗標 raw）。不設 S 臂、不用事件旗標。
- 經濟臂：棄權 P(sl_hit)>τ / sizing f(P(sl_hit)) / mae24 回歸 sizing / 機械止損對照（執行層 −k·σ_d 硬止損，零模型）/ sl_hit × |r_168h| 高三分位交集；τ = fold-train 校準切片 0.8 分位；置信度用 MSP；基準 W1v2_full，另報 W1v2_nokeep 與 W1v2。

Phase 與 STOP：
- P0：4h 路徑 PIT 審計（U9 全在、ts 對齊決策時刻、缺口 > 8h 記錄、σ_d 同源、柵欄以 High/Low 判定、label 與 wf1 會計逐段一致、無前視）；label 基率、σ_d 分佈、sl_hit 與 |seg_fwd| / σ*/σ 相關 → report 後 STOP。
- P1：兩臂 × 五 label × |r_168h|/σ 三分位分層；讀出器沿用 wg7_p1_probe（HGB + 時序校準、label-roll null 20、WF K=3 expanding）；Go = > null p95 ∧ > +0.002 ∧ 多數折；A-path 邊際 > +0.002；主判定只認 sl_hit(1.5,24h)。正控制：P1_flat + 植入 first-passage 結構（≥ 2.5× 尺度，A-path 必解）→ report 後 STOP。
- P2（僅 sl_hit(1.5,24h) 過 Go）：五臂經濟 gate，讀數同 wg8_p2_econ（ΔSharpe_mf 對 shuffled-keep / shuffled-multiplier null 300、ex-2021 專屬 null、四檢查、成本解耦、左尾共現、CVaR5、MSP 帶、5 seed）；硬條件：棄權臂 Δ > 機械止損對照 Δ；尾部宣稱先過 worst-5% 集中度 ≥ 50%；keep rate ≥ 0.75；立案以 W1v2_full 為準 → report 後 STOP。
- 預測 P-1～P-5 已凍結於 design.md；report 必附預測對照表，不符才是資訊。

紀律：單變因；code flag-gated 預設關、不動既有 pipeline；commit 分 code / spec / report；禁並行 main.py 訓練；每 Phase 寫 reports/wg9_*.md、更新 research_tree.md 與 wg9_results.tsv（四層治理格式）；結案寫 closure.md（<3KB）+ baseline lesson（L-WG9-01）+ MEMORY；worktree 合併需用戶裁決。

完成後回報：P0 審計摘要與 label 基率、P1 兩臂 × label × 分層 MI-LB 表與 Go 判定、P2（若進）五臂對 W1v2_full / W1v2_nokeep / W1v2 的 ΔSharpe 與四檢查、機械止損對照與歸因線讀數、預測對照表，以及依北極星第五步列出待裁決事項。
