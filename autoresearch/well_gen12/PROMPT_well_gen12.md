延續 RLHF_Quant autoresearch 研究（branch: autoresearch；上一輪 well_gen8 / well_gen10 / well_gen11 結案 L-WG8-01 / L-WG10-01 / L-WG11-01，北極星生成清單 (a)–(d) 全測畢、價格內模態窮盡；用戶裁決議新 observation 模態並開 well_gen12）。回答與文件用繁體中文，git message 用英文。

先讀：autoresearch/_common.md §★（含末段新井生成協定）、autoresearch/baseline.md ⚠️ 結構性結論（2026-09-07 全測畢註記）與 §C 的 L-MG01 / L-WG7-01 / L-WG8-01 / L-WG10-01 / L-WG11-01、autoresearch/observation_modality_inventory.md、autoresearch/well_gen12/design.md（預登記已凍結）、tools/feature_diagnostics/modality_gate_probe.py 的 docstring（fetch-m1 的 Vision DNS 繞過作法）、tools/well_gen/wg8_common.py 與 wg10_common.py（段表 / 折界 / 讀出器 / cs24 label）、memory feedback_icmi_balanced_method 與 feedback_confidence_msp_standard。

本輪：執行 well_gen12（新 observation 模態 gate，C1 Deribit DVOL / C2 CFTC COT / C3 DefiLlama 穩定幣 / C4 blockchain.info 鏈上 / C5 Binance Vision liquidationSnapshot + bookDepth **五模態同框**；免費模態優先，需 API key 者可用 .env 既有 binance key 或請用戶提供）。用 /worktree 開 campaign，目錄 autoresearch/well_gen12/、工具 tools/well_gen/wg12_{fetch,common,p0_audit,p1_gate,p2_econ}.py（import wg8/wg9/wg10 common，不複製），資料落 Datas/external/wg12/（gitignored；fetch_log.tsv 記來源 / 窗口 / 抓取時間）。零 RL、零 frozen 讀取（dev ≤ 2024-12-10；資料可抓到今日但 dev 後不讀）。執行前檢查無其他 tools/well_gen 或 main.py 程序在跑。

已裁決（不得重開；以 design.md 凍結版為準）：每模態特徵清單預先指定 ≤ 6、對齊到 W1 段決策時刻 ts+4h、PIT 規則（COT 以公佈日、日線 shift 1 日、Vision 取已收盤 bar）；基線觀測 K1（wg8）；臂 K1 / K1+Cx / K1+all；label vs5 / y_net / cs24，主判定只認 y_net 與 cs24；報讀 +0.005 且 > null p95 ≥ 2 折、立案 +0.01 且 3/3 折；同構 null = 模態序列各幣內循環平移 30–90 段；P2 僅對過立案線者開，基準 W1v2_full，null 對含既有濾網的參照構造。

Phase 與 STOP：P0 抓取 + PIT / 覆蓋審計（每模態歷史起訖、公佈 lag、覆蓋率、陳舊度、與價格特徵相關；取得失敗記「不可得」不補替代）→ P1 gate（5 模態 × 3 label × 3 折 + P1_flat / P3 植入 + 兩種 null）→ P2（僅過立案線）→ 每 Phase report 後 STOP；預測 P-1～P-5 已凍結，report 附對照表。

紀律：單變因；code flag-gated 預設關、不動既有 pipeline；commit 分 code / spec / report；禁並行 main.py 訓練；每 Phase 寫 reports/wg12_*.md、更新 research_tree.md 與 wg12_results.tsv；結案 closure.md（<3KB）+ baseline lesson（L-WG12-01）+ MEMORY；worktree 合併需用戶裁決。

完成後回報：P0 各模態可得性 / PIT / 覆蓋表、P1 五模態 × 三 label 邊際 MI 表（兩種 null）與報讀 / 立案判定、P2（若進）對 W1v2_full 的 ΔSharpe 與四檢查、預測對照表，以及依北極星第五步列待裁決事項（含付費模態是否進採購、若全 null 是否轉 live-forward）。
