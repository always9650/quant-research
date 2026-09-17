# PROMPT — rulelib_htf1 P6（regime × 橫斷面排名）與 P7（成交量調變趨勢臂）

> 用途：新對話貼入即可接續。兩個實驗**嚴格串行**（P6 完整結案並裁決合併後才開 P7），任何時刻只允許一個背景 python 程序。

## 背景（已完成，勿重做）
- 專案：RLHF_Quant，branch `autoresearch`。研究脈絡見 `autoresearch/rulelib_htf1/{design,closure,research_tree}.md` 與 `autoresearch/baseline.md` §C-5 的 L-RL1-01 / 02 / 03。
- 2026-09-16 從 Binance Square 文章（crypto阿鬼，post 24448250921585）出發，rulelib_htf1 已補格 P2–P5 共 196 cells、立案 0：
  - L-RL1-01 趨勢/突破族在 4h–1D 全是 W1 載體；反轉在所有週期關閉。
  - L-RL1-02 Sharpe 高原 = 回看 **60–800 小時**（非 bar 數）；固定 bar 參數跨圖 = 小時軸的縮放投影。
  - L-RL1-03 時鐘不變性只有兩條路：零延遲權重 ≈ 0 的核（價格 EMA 差 / MACD）或遲滯死區（帶狀進出）；RSI / SMA 距離 / 矩形核同級。
- 文章規則只剩一條未驗證：「上漲行情做多最強幣、下跌行情做空最弱幣」= regime × 橫斷面排名（P6）。指標軸唯一未關閉的子類 = 成交量作為輸入（P7）。
- 用戶 2026-09-17 裁決：開 P6 與 P7，串行執行，不搶算力。

## 共用座標（沿 P1–P5，逐字）
- 資料：U9 `Datas/universal/{SYM}_4hour.npy`（含 Volume），1D 由 4h 曆法重採樣；dev < 2024-12-11、統計窗 2020–24；**零 RL、零訓練、零 frozen 讀取**。
- 會計：bar t 收盤確認 → 作用於 t→t+1 收盤報酬；|Δpos| × maker 2 / taker 7 bps；basket 逐日等權（4h 六根加總）；Sharpe 年化 √365。
- Null：倉位序列逐幣 circular shift（k ∈ [30, N−30]）400 抽；α_family = 0.05 / 該 TF 該家族臂數。
- Gate：econ = maker Sharpe > 0.5 ∧ p < α ∧ 年 ≥ 4/5 ∧ 幣 ≥ 6/9；indep = econ ∧ corr(W1) < **0.3**（P6 從嚴，預先宣告）∧ 最差 5% 日共現 < 2×。W1 日損益用 `tools/well_gen/rl1_common.w1_daily()`，**對齊 ts+1 日**（L-RL1-01 儀器教訓）。
- 孤立峰規則：同家族鄰參數或鄰 TF 至少一格同過才立案。
- 工具沿用：`tools/well_gen/rl1_common.py`（load_4h / resample / pnl / w1_daily）、`rl1_p1_replay.py`（basket / sh / null 流程）、`rl1_p4_freqgrid.py`（run_cell）。新工具命名 `rl1_p6_csregime.py`、`rl1_p7_volume.py`。
- 流程：每個 P 先在 `design.md` 追加「預註冊」節（座標、臂、判準、凍結預測）並 **commit**，再寫工具、跑、出 `reports/rl1_p{6,7}_*.{tsv,md,png}`，追加 `rl1_results.tsv` / `research_tree.md` / `closure.md` / `baseline.md`（campaign #62 行 + 新 lesson 一行索引），commit，AskUserQuestion 裁決合併。
- 圖表：出圖前載入 `dataviz` skill；調色沿 P4/P5（#2a78d6 / #eb6834 / #1baf7a / #eda100 / #e87ba4）。
- Worktree：CLAUDE.md 強制，`git worktree add -b worktree/rulelib-p6 ./.claude/tmp/wt-rulelib-p6`，並 `ln -s` 專案根的 `Datas` 與 `.venv` 進 worktree（gitignore 不會帶入），用 `.venv/bin/python` 執行；合併前先 `rm` 兩個 symlink。既有 `wt-well-swing1` worktree 不要動。

## 算力紀律（用戶要求）
- 兩個 P 都是 numpy replay（4h / 1D，不用 1min），單格秒級；但 **P6 完成（含報告與合併裁決）前不得啟動 P7**。
- 任何時刻只跑一個背景 python；啟動前 `pgrep -fl "rl1_p"` 確認為空。背景執行用 `nohup … > reports/rl1_p{6,7}_run.log 2>&1 &` 並以 Monitor 監看（grep `Traceback|Error|tsv written` 與逐格輸出）。
- 不併行 P6 與 P7 的 null 抽樣；不開 Agent 並行跑格。

## P6 — regime × 橫斷面排名（文章規則）
問題：「上漲做多最強、下跌做空最弱」是否為 W1 之外的獨立來源，或只是 W1 多頭曝險換寫法？
- 市場 regime：R_t = sign(U9 等權 basket 的 r_L_reg)，L_reg ∈ {168h, 720h}。
- 橫斷面分數：每幣 r_L_cs，L_cs ∈ {168h, 336h, 720h}，跨幣排名。
- 臂（每 TF）：
  | 臂 | 定義 |
  |---|---|
  | A 文章規則 | R>0 做多 top-k、R<0 做空 bottom-k、其餘空手；k ∈ {2, 3} |
  | B 純橫斷面（市場中性對照） | 永遠 long top-k / short bottom-k，不看 R |
  | C regime-only（W1 對照） | R 的符號等權持有九幣 |
  | D 文章規則的中性腿 | A 減去 C 的 beta（A 的橫斷面殘差；用日損益對 C 迴歸取殘差） |
- TF：4h（決策每 24h，同 W1 時鐘）與 1D。每個 (L_reg, L_cs, k) 組合 × 臂 × TF，家族層 α 依實際臂數。
- 凍結預測（寫入 design.md 後不得改）：
  - P6-1 A 於 4h/1D 過 econ（Sharpe 0.8–1.5）但 corr(W1) ≥ 0.5、共現 ≥ 3× → 冗餘。
  - P6-2 B 市場中性 corr(W1) < 0.3 但 maker Sharpe < 0.5 或 p ≥ α（cross_asset 結案：橫斷面真但薄、成本殺）。
  - P6-3 C ≈ W1（corr ≥ 0.8）。
  - P6-4 D 殘差 Sharpe ≤ null p95；若 D 過 indep gate 且鄰格同過 → 這才是可立案的東西。
  - P6-5 立案 0；文章四條規則全部落入 W1 載體或已關閉的軸。
- STOP：報告 + 裁決合併後才進 P7。

## P7 — 成交量調變趨勢臂（關閉指標軸最後一塊）
問題：Volume 作為另一個觀測，能否讓趨勢載體變成獨立來源或提升 Sharpe？
- 臂（每 TF 約 10 臂，TF ∈ {4h, 1D}，約 30 cells 含鄰參數）：
  | 臂 | 定義 |
  |---|---|
  | obv_slope(n) | sign(OBV_t − OBV_{t−n})，n 對應 168h |
  | mfi_50(14) / mfi_50→168h | sign(MFI − 50)，固定與縮放 |
  | cmf(20) / cmf→168h | sign(Chaikin Money Flow) |
  | vwap_dist(n) | sign(C − rolling VWAP_n)，n 對應 168h |
  | vw_mom(168h) | sign(Σ v_i·r_i / Σ v_i) 成交量加權動量 |
  | tsmom_volgate | TSMOM 168h 只在 volume z(240 bar) > 0 時持倉；對照 z < 0 |
  | tsmom_volsize | TSMOM 168h 倉位 × clip(volume z, 0.25, 1.5)（vol-sizing 的成交量版） |
- 凍結預測：
  - P7-1 所有成交量核的 L* 落高原時過 econ，但 corr(W1) ≥ 0.5 或共現 ≥ 3× → 全冗餘（成交量只是價格核的重加權）。
  - P7-2 tsmom_volgate 降曝險不升 Sharpe（Δ ≤ null p95）；z<0 對照不比 z>0 差 → 成交量對趨勢載體無條件性。
  - P7-3 tsmom_volsize 對 W1v2 的 σ*/σ 零增量（|Δ| ≤ 0.1）。
  - P7-4 立案 0；指標軸（核 × 方向 × 遲滯 × 成交量）於 4h–1D 完整收口，寫成 L-RL1-04。
- STOP：報告 + 裁決合併。

## 完成後
- 兩個 P 都結案後，在 `closure.md` 加「P 系列總結」：196 + P6 + P7 cells、立案數、四條 lesson；`baseline.md` 飽和軸新增「價格內規則層（指標 × 機制）× 4h–1D」。
- 更新 memory：`project_rulelib_htf1.md` 追加 P6/P7 一段、MEMORY.md 索引行改寫；記錄用戶 09-17 裁決。
- 回報格式：先結論，再預測對照表，再對 W1 的含意；問題留在最後。
