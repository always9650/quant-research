延續 RLHF_Quant autoresearch 研究（branch: autoresearch，最新 commit 見 git log；上一輪：ssl_pretrain_probe 結案 L-SSL01、event_news_probe 記錄件、well_gen7 設計凍結）。回答與文件用繁體中文，git message 用英文。

先讀：autoresearch/_common.md §★ 北極星、autoresearch/baseline.md「⚠️ 結構性結論」最上方三條（09-05 裁決）與 §C 的 L-SSL01 / L-XDA01 / L-TM01 / L-FOMC 條目、autoresearch/well_gen7/design.md（預登記已凍結）、autoresearch/event_news_probe/record.md（兩輪）、autoresearch/xasset_daily_attention/closure.md、autoresearch/ssl_pretrain_probe/closure.md。

本輪：執行 well_gen7（vol 狀態 label 井，北極星 (a)，用戶裁決順序第一）。用 /worktree 開 campaign，目錄 autoresearch/well_gen7/、工具 tools/well_gen/wg7_*.py。零 RL、零 frozen 讀取（dev ≤ 2024-12-10；2024-12-11 起對 W 家族已消費，禁止任何讀取）。

已裁決（不得重開）：
- Q1 label：`vs5` = log(RV_fwd5 / RV_60) 三分位（fold-train 分位）為主；`rev24` / `rev72` = W1 sign(r_168h) 於未來 24h / 72h 翻轉的二分為次。純 vol 面，不用方向 label（L-SSL01 紅線：禁方向回歸作任何預訓練/aux 目標）。
- Q2 載體：W1 於 USDT-M 永續（crypto_universal live 定義：4H sign r_168h、reb 24h、U9 等權、maker 2 / taker 7 bps 解耦、funding 實算），vol 狀態只作 W1 的 sizing 與棄權。**sizing 與棄權兩條路都做**，對照 W1v2 clip(σ*/σ)。不做獨立 vol 交易。
- Q3 事件旗標：PIT 排程旗標（FOMC / CPI / NFP / Fed 演講 / 月結算，日期檔在 autoresearch/event_news_probe/dates_*.txt）同時作分層變數與 HGB 特徵；surprise（CPI actual−consensus）只在能 PIT 取得時加入，否則不用並記錄。

Phase 與 STOP：
- P0：資料與旗標 PIT 審計（日線 panel 沿用 tools/xasset_daily/build_panel.py；4h 語料沿用 Datas/external/ssl_pretrain/corpus_4h.npz；旗標日期全為工作日且 ≤ dev）→ report 後 STOP。
- P1：三臂同讀出器（A own feats / A+ = A + 旗標 + surprise / S = ssl S1 凍結嵌入 + 旗標，讀出器沿用 tools/xasset_daily/probe_three_arm.py：HGB + 時序 temperature 校準、label-roll null 20 offsets、Go = > null p95 ∧ > +0.002 ∧ > A+ + 0.002 ∧ 多數折）× 兩 label（vs5、rev24/72）× fomc_window in/out 分層；WF K=3 expanding 同 xasset 折界。正控制沿用 P1 tabular-flat；新增 P3 型可學性控制（植入已知 vol regime，A 臂必解）。→ report 後 STOP。
- P2（僅 P1 任一 label 過 Go）：經濟 gate 兩條路——(i) sizing overlay：pos × f(P(vs5=high))，對照 W1v2 clip(σ*/σ)；(ii) 棄權 overlay：P(rev24/72) > τ 或 fomc_window 時平倉；τ 只用 fold-train 定。讀數：ΔSharpe 對 shuffled-z null、四檢查（median / %pos / ex-2021 / 逐年）、成本解耦、左尾共現（L-ES-02）、funding 實算。→ report 後 STOP。
- 預測已凍結於 design.md（P-1～P-4），report 必附預測對照表；不符才是資訊。

紀律：單變因；code flag-gated 預設關、不動既有 pipeline；commit 分 code / spec / report；禁並行 main.py 訓練（探針不受限）；每 Phase 寫 reports/wg7_*.md、更新 research_tree.md 與 wg7_results.tsv（四層治理格式）；結案寫 closure.md（<3KB）+ baseline lesson（L-WG7-01）+ MEMORY；worktree 合併需用戶裁決。

完成後回報：P0 審計摘要、P1 各臂 × label × 分層 MI-LB 表與 Go 判定、P2（若進）sizing 與棄權兩條路的 ΔSharpe 與四檢查、預測對照表，以及依北極星第五步列出待裁決事項。
