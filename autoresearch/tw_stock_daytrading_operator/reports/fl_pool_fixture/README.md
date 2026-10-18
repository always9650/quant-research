## E6 v3 前向池：口徑裁決與成對 fixture（HH-1240，來自 ForwardLedger HH-1238 / PR #101）

產生：`tools/fl_pool_fixture.py`（`PYTHONPATH=.:../ForwardLedger/src`，FL 在 PR #101 head `a3d1ea8`）。
輸入 pin：`tw_strong_move_intraday.pkl` `8b869377…`（＝gap_v3）、`tw_min_close_panel.pkl` `a0f70b2e…`（frozen）、
`tw_xsec_exec.pkl` `9b6f5b19…`；腳本在 base `9657fdf` 上執行、隨本 PR 提交。數字全在 `diag.json`。
**不含任何報酬讀數**——只有池成員。

### 裁決

1. **口徑＝`HYGIENE_FIXES`**（HH-947 之後的預設：成交額＝`tw_daily` 日量 × `px_last`、下限＝`px_last(t-1)`）。
   `LEGACY_POOL` 的輸入（`tw_daily` close 軌的成交額、當日 `raw_close` 下限）前向重建不了，也不是平台預設。
   兩池日 Jaccard 中位 0.970（p5 0.908）；name-day：兩者皆有 1,093,665、只在修正池 29,549（2.6%）、只在舊池 2,219（0.2%）。
   **後果**：前向的母體與凍結讀數（gap_v3 +27.84，`LEGACY_POOL`）差約 3% name-day；前向讀數要標明「修正池」。
   `frozen_pool.csv` 不再當池的對照基準，改用本目錄的 fixture。
2. **成對 fixture**（本目錄）：`tw_daily` 網格 2026-07-24 → 2026-09-03 共 30 日、43 檔（分層：在池／兩池不同／只因下午缺值被排除／不在池），
   決策日 2026-08-21 → 09-03 共 10 日、期望 214 name-day。
   - `minute_daily_agg.csv`：`POOL_SQL` 欄位（`symbol, d, v_day, px_last, cv30, v30, cvpc, vpc, pmid`；無 `last_time`，`am_pool_members` 不讀它）；代號為裸碼
   - `tw_daily_volume.csv`：`tw_daily.bars.volume`（股）
   - `fac.csv`：還原係數（研究端 `attach_adjust_factor` 的同一欄）
   - `expected_pool.csv`：`am_pool(p, ex, fixes=HYGIENE_FIXES) & am_move(ex) > −9.5%`
   - 用法：`v_day` 換成 `tw_daily_volume.csv` 的 `volume` 後餵 `am_pool_members(minute, fac, day)`，10 個決策日逐日相等（214 / 214）；
     照 PR #101 原樣（`tw_min` 的 `v_day`）只剩 1 / 214
3. **單位不同**：`tw_daily` 的 `volume` 是**股**、`tw_min` 的 `sum(volume)` 是**張**。逐 (d, sym) 比值中位 1002、
   Q1 1000、p95 1118、p99 1481（`tw_daily` 含盤後定價／鉅額等 1 分 K 以外的成交），所以 ×1000 也不等價。
   **裁決：`volume > 0` 與成交額一律用 `tw_daily.bars.volume`**（與研究端 `p.volume` 同一欄），`px_last` 仍取 `tw_min`。
   隨機 24 日、全部 1,189 檔重放：原樣 149 vs 研究 14,510 name-day（池幾乎是空的）；改用日量後 14,512 vs 14,510（多的 2 筆見 5）
4. **下午的量是研究端原樣，前向照搬**：只因 `vwpc(t)`／`pmid_a(t)` 缺值被排除的 name-day 314 筆，佔池 0.028%（250 日有）。
   另外成交額與 `volume > 0` 也用了 **t 日全日量**，所以池要等 `tw_daily` 的 t 日列進來才定案——不只是 13:25 的 1 分 K。
   前向不得宣稱池在 09:30 已知；建議 `daily_snapshots` 每日記「09:30 可決定的條件都過、只因下午缺值被排除」的名字數
   （它們可能集中在 top-k 的鎖死名，研究端沒量過）。
   **交易日網格改用 `tw_daily` 的日子**：2019-01..2026-09 有 6 個只有 1 分 K 的日子
   （2019-09-09、2020-09-27、2021-04-06、2021-10-31、2024-12-01、2026-02-08）。改用日量後，網格若取 `tw_min`，
   這些日子的日量是 NaN，`rolling(20).median()` 會讓之後 20 個交易日的池全空。決策日沒有 `tw_daily` 列 → 應 `PoolIncomplete`，不是空池
5. **另一個 bug（PR #101）**：`am_pool_members` 的各面板由 `pivot_table` 建（`dropna=True` 會丟掉全 NaN 的欄），
   欄位不一致時 `hygiene & vw30.notna()` 對齊出 float NaN 欄，`to_numpy(dtype=bool)` 把 NaN 當 True。
   實例：`2248` 在 2019-06-27、2021-10-15（`tw_daily` 沒有列、1 分 K 稀疏），當天沒有任何 bar 卻進池。
   修法：各面板 reindex 到同一組 index／columns，選取前 `ok.fillna(False).astype(bool)`
