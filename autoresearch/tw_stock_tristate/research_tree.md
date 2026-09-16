# tw_stock_tristate — research tree

設計輪（2026-09-15，本分支）：handbook 205 部 → [reports/handbook_ledger.md](reports/handbook_ledger.md) 94 條（未測 43）→ [design.md](design.md) 凍結：三態決策、兩個熱門題材定義並列、四個預註冊臂 A1–A4 + M0、Phase 0 資料層 D1–D4、前向紀錄 F。使用者裁決 8 條見 design §0.1。

執行輪（2026-09-15 起；M000 分支 `worktree/tw-tristate-m0`；D1 分支 `worktree/tw-tristate-phase0` + NetGetStocks `worktree/tw-flags-crawler`；D2 分支 `worktree/tw-tristate-phase0-d2` + NetGetStocks `worktree/tw-daytrade-crawler`；D3 分支 `worktree/tw-tristate-phase0-d3` + NetGetStocks `worktree/tw-margin-crawler`；D4 分支 `worktree/tw-tristate-phase0-d4` + NetGetStocks `worktree/tw-theme-crawler`）：
```
root: handbook 三態決策（當沖 / 隔日沖 / 不動）在「固定持有窗 × 無出場規則 × 二元擇日」之外是否有可前向量測的格子
├─✓ D001 | Phase 0 D1：處置／注意／禁現沖旗標（NetGetStocks `flags.*` 四表、七端點驗證、2018-11 起回補、cron） | 落地；「不得現沖」權威旗標 = 當沖清單缺席（處置期 2019–2025 100% 缺席；2026-08-10 起處置第 6 日重回清單，needs_regulatory_check）；aprime 池格子 2.6–6.1% 不在清單、處置中 0.4–1.4%（2026 3.5%）；注意款 1 ↔ 漲幅榜 49.8% vs 9.5%；注意只能用 t−1 | Keep → [report](reports/d001_flags.md)
├─✓ D002 | Phase 0 D2：當沖標的及成交量值（`daytrade.market_daily` 兩市合計 + TPEx `intraday/stat` 逐檔補 `flags.daytrade_list`、2018-11 起回補、cron） | 落地；TPEx 逐檔端點 = `intraday/stat` 第二表（六欄 ≡ TWTB4U 第二表）；dt_share = dt_shares/(v_day×1000) 同軌；公布占比分母 ≡ FMTQIK 全市場量；aprime 格子覆蓋 94–97%；universe 中位 0.10（2019）→ 0.27（2026）、rank 自相關 lag1 0.72；注意第 13 款名字中位 0.65 / 67% ≥ 0.6 vs 基準 2.8%；借券費列 99.99% 有值；興櫃 1min 量以股計（不在清單、不影響，池 open thread） | Keep → [report](reports/d002_daytrade_share.md)
├─✓ D003 | Phase 0 D3：融資融券餘額 + 借券賣出（`margin.daily` / `margin.market_daily`，四端點、2018-11 起回補、cron 23:00） | 落地；全部換算為股，TPEx 公布使用率 vs 自算 100% ≤ 0.05 pp、恆等式與兩來源融券餘額 1,909 天 1.000；aprime 覆蓋 95.7–99.7%；券資比 0.038→0.006 萎縮、借券賣出/日量 p90 0.08→0.14 上升；注意第 12 款名字 sbl_sell/v_day 中位 0.124 vs 0.005；資券互抵 / 現股當沖 p90 ≤ 0.014（當沖幾乎全走現股） | Keep → [report](reports/d003_margin.md)
├─✓ D004 | Phase 0 D4a–d：重大訊息（MOPS t05st02 API + openapi 條款）、月營收（mopsov + openapi）、鉅亨新聞（cnyes）、美股前夜面板（`Datas/tw_us_prevnight.pkl`）；2018-11 起回補、cron 23:10 | 落地；重大訊息 93% 在 13:30 後（只能 t+1、歷史無條款）；cnyes 161k 則、76% 帶標籤、唯一可截盤中源（09:00 前 10%）；營收公告日第 10 日累計 66%（「11 日可用」保守）；成交值榜名字 51% 有標籤 vs 9.8%；美股面板 100% 無前視 | Keep → [report](reports/d004_theme.md)
├─✓ M000 | M0 時段剖面：30 分檢查點 × 三分層；P-TS-01 | 儀器 `tw_tristate_exec.pkl`（2.15M 列，恆等式 ≤ 1.3e-7、0050 逐折 = A′）；九個 30 分子窗多方毛利在全池／衛生／當沖候選池**全負**（c01→c10 −20.5 / −25.8 / −36.9，六年全負），最差子窗是 12:00–12:30 不是早盤；P-TS-01 2/3（早盤只佔 22% 不命中；11:30→13:00 −6.3 命中；無子窗 > +10 命中）；振幅池 −10 bps（L-TSM10 同型）、dt_share(t−1) 三分位單調 −9/−24/−44、注意(t−1) 名字 −97、Δfin 無序；粗版三訊號對時點對齊 null −1.7/−7.8/−2.6 → **A2 前置 gate FAIL**（只跑隨機進場 × 出場紀律欄） | Keep → [report](reports/m000_intraday_profile.md)
├─⏸ T001 | A1 隔日沖 handbook 載體：S 狀態 × 四池臂（振幅 / P-A / P-B / 領頭羊→落後股），58.5 與 38.0 雙欄；P-TS-02~05 | 池臂逐一 kill；手續費敏感度 | — → reports/t001_overnight_rules.md
├─⏸ T002 | A2 當沖多方 2×2：{三訊號, 時點對齊隨機} × {三停損臂+移動防守, 續抱}；P-TS-06~08 | 出場紀律 vs 進場時點分開量；前置 gate 決定是否拉 1 分 K | — → reports/t002_intraday_exit.md
├─⏸ T003 | A3 不動 gate 三層（名字 / 日 / 路徑），資本中性 + 同比例隨機棄權 + 順序置換 null；P-TS-09 | 判準只用 Q1 / maxDD / Sharpe | — → reports/t003_abstain.md
├─⏸ T004 | A4 空方只量 p_lock | A 轉觸發 vs 7.1%；P-TS-10 | 既有快取、不報 alpha | — → reports/t004_a_turn_lock.md
└─⏸ F001 | 前向紀錄 F：2026-09-03 後逐日快照（D001 之後啟動），六個月首讀 | 唯一可宣稱的證據面 | — → reports/f001_forward.md
```
