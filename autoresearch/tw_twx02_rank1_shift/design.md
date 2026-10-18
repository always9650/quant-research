## TWD-DAT-007 設計（凍結）：L-TWX02 修正池重發表與位移分解（rank#1 net −2.28→−15.60）

- 假說卡：HH-948（HypothesisLead 產卡 HH-913；來源 TWD-DAT-005 D2 後續，HH-911 Approve）
- 批准：使用者改派 RLHF_Quant（＝批准）；實作 HH-948，RLHF_Quant，host-mac-a；stage：confirmatory（凍結預測＋kill 條件，全部是已花面）
- parent：TWD-DAT-005（`tw_pool_fix_triage`，讀數 `reports/t2_report.md` §6.1、`registry.yaml` L-TWX02，`research/TWD-DAT-005` @ `586de10`，已併入 main）
- **本檔 commit 早於第一筆結果。** §0 是假說卡全文（照抄 HH-948 description，一字不改）；§7 是操作化，同樣在第一筆結果前凍結。
- 本卡不重開「追漲幅榜」格子、不改 L-TWX02 的 verdict（NoGo）；不改任何 `modules/`、`tools/`、`lessons.yaml`。

---

### §0 假說卡全文（HH-948 description，照抄）

來源：HH-913（TWD-DAT-005 D2 後續，HH-911 Approve）。讀數：`autoresearch/tw_pool_fix_triage/reports/t2_report.md` §6.1、`registry.yaml` L-TWX02，分支 `research/TWD-DAT-005` @ `586de10`。

#### 假說卡

1. **動機**：L-TWX02 被記為「翻」，但號誌沒翻、反而更強：A′ 漲幅榜 rank#1 as-quoted net@58.5 從 −2.28 變成 −15.60 bps/day，buyable-only 從 −2.11 變成 −16.00。D1 的「|Δ| ≥ m」不分方向，所以照字面記翻。turnover 單項貢獻 −11.0，佔 full 位移 −13.3 的 83%。
2. **目的**：(a) 用修正池重新發表 rank#1 net 與 buyable-only 的量級；(b) 確認 −2.28 這個量級沒有被寫進任何下游門檻。結論只會是「補發表值」或「發現下游門檻要改」，verdict（NoGo）不動。
3. **機制與對手方**：L-TWX02 的 NoGo 只靠號誌：在決策時點買進當日漲幅第一名，as-quoted 淨值為負，對手方是早進場、在尾盤把籌碼賣給追價者的持有人，修正池讓這件事更明顯。這張卡要量的是位移的**來源結構**：k=1 的讀數每天只有一個名字，turnover 項只要換掉少數幾天的第一名，就能搬動整條平均。如果位移集中在「第一名換人」的那幾天，那就是單一名字讀數對池邊界的放大效應，不是新機制。
4. **變動**：相對 TWD-DAT-005 的 `tools/s2_xsec.py`，不換任何軸，只加一個分解：把交易日分成「兩池 rank#1 同名」與「換名」兩組，各自報 net 與天數。池一律明寫 `fixes=()`／`fixes=POOL_FIXES`，不受 C-5 影響。
5. **凍結預測**：
   - **成立（只是量級翻）**：修正池的 as-quoted 與 buyable-only 都 ≤ −10 bps/day，號誌不變；換名天數 ≤ 15%，且 Δ 至少 70% 來自換名天
   - **不成立**：Δ 主要來自同名天（≥ 50%）。這表示位移不是池籍造成的，而是同一個名字的 net 本身變了，要回頭查計算路徑（例如 px_last 對齊、成交額口徑），改提報儀器問題
6. **Kill 條件（草案）**：
   - K1：舊池必須在 pin 住的輸入上重現 −2.28／−2.11（到 0.01）。TWD-DAT-005 已重現過；如果這次不重現，代表輸入漂了，停
   - 不碰 FROZEN，也不碰 2026-09-03 之後

**下游門檻檢查（產卡時已先做）**：除了 TWD-DAT-005 本身，在 `autoresearch/` 全樹 grep −2.28，只有 `tw_xsec_gainer_track/reports/stage0_anchors.md:26、:50` 與 `t2_report.md:152` 拿它當**重現錨點**，沒有任何 design／gate 拿它當門檻。而且 gainer_track 在 tw_daily 資料更新後，已經把同一個舊池讀數重新錨定成 −1.37。也就是說，−2.28 的量級即使在舊池下也會隨資料版本漂移，只有號誌是穩的。所以這張卡要確認的只剩 (a) 與分解。

需求：needs_cuda: false／ram_gb: 16／datasets: `tw_daily.bars`（`end=2026-09-04`，content sha `a1248da7…`，經 `modules.input_pin`）、`tw_xsec_exec.pkl`（`9b6f5b19…`）／est_hours: 1.5（零訓練）

#### 必填欄

| 欄 | 內容 |
|---|---|
| 合理假設 | k=1 的讀數對池邊界有放大效應：turnover 項只要換掉少數幾天的第一名，平均就會搬動數個 m。NoGo 的機制（追當日漲幅第一名的人付錢給早進場的持有人）不變，而且更強 |
| 建立於 | **L-TWX02**；攻擊的共同假設是「已發表的單一名字讀數量級與池定義無關」。佐證：TWD-DAT-005 S1 唯一 R > 2 的載體 am_volsurge（3.33） |
| 評估 | 不在已關閉的軸上。L-TWX02 的 verdict 是 NoGo，但這張卡不重開「追漲幅榜」這個格子，只補發表值、分解來源。不是 `grid_bounded`，沒有 `cost_conditional`。成本（58.5）不變 |
| 期望 | 修正池 as-quoted 約 −15.6、buyable-only 約 −16.0 bps/day，換名天數約 5–15%。打開（或關掉）候選軸 **「以成交量／成交額計分、或只看單一名字的讀數 × 池 turnover 項」**：如果換名天的集中度成立，「換名天數比例」就是 k=1 讀數的便宜前哨（類似選股籍比值 R），以後改池定義前先量它就好 |
| 可行性 | 腳本與 pin 都已在 TWD-DAT-005 分支上（`tools/s2_xsec.py`），修正池讀數已存在 T0，只差分解。CPU，約 1.5 小時。最便宜的測法：直接讀 `t0/s2_*.json` 加上一次逐日 rank#1 名單比對 |
| 優先序 | 本批第 3／3：號誌更強，不影響任何裁決，資訊量最低。如果使用者認為不值得一個 run，替代做法是讓 Librarian 在 L-TWX02 加附註「修正池 −15.60／−16.00，量級隨資料版本漂移（−2.28／−1.37）」，這張卡就可以取消 |

---

### §7 操作化（RLHF_Quant，第一筆結果前凍結）

#### 7.1 讀數（與 TWD-DAT-005 S2 `s2_xsec.py::g1_reading` 同一條路徑）

- 輸入：`tw_pool_fix_triage/tools/s1_census.load_inputs()`（pin：`tw_daily.bars` end=2026-09-04 content sha `a1248da7…`、
  `tw_xsec_exec.pkl` `9b6f5b19…`，經 `modules.input_pin.verify_file`；本機快取 `~/.cache/twd_dat005/inputs.pkl`，
  程式內 assert 快取的 manifest 兩個 sha 都等於上值）。開跑前 `sync_mirror.py --ensure` 與 `--check --only tw_xsec_exec.pkl` 皆 exit 0。
- 臂（池明寫，不依賴預設值，不受 C-5 影響）：
  - **old** ＝ `fixes=()`
  - **full** ＝ `fixes=("turnover_raw", "floor_raw_prev", "lock_same_track")`（程式內 assert 等於 `common.POOL_FIXES`）
  - **turnover_raw**（輔助，只為交代卡片動機欄的「turnover 單項 −11.0」）＝ `fixes=("turnover_raw",)`
- 每臂：把 `g1_baselines.pool_mask` 換成 `functools.partial(common.pool_mask, fixes=F)`（與 s2_xsec 相同的注入法，不改任何 `tools/`），
  `Y, rk = universe(p, ex, boards(p)["chg"], "V", 100, pool_def="aprime")`；
  - as-quoted：`pick = sel(rk, 1, 100)`、逐日 gross `g = basket(Y, pick)`、逐日 net `n_t = g_t − 58.5e-4`
  - buyable-only：`rk_ok = rk.where(sel(rk, None, 100)).where(~flags(p, ex)["unbuyable"])`、`pick_b = sel(rk_ok, 1, 100)`、同上
  - 逐日 rank#1 名字 ＝ `pick` 該列為 True 的欄名（每日恰一個，assert）
  - 點估計 ＝ `stats(g, 58.5)["net_bps"]`，必須與 `tw_pool_fix_triage/t0/s2_L-TWX02.json` 的 `readings_detail` 逐位相符（|差| < 1e-9 bps）

#### 7.2 分解

- 交易日集合 D ＝ 兩臂 `g` 的 index 交集；只在單臂出現的天另列一桶「日集合差」並報天數（預期 0：T0 兩臂 keep_days 都是 1816）。
- 每日 `d_t = n_full,t − n_old,t`；**同名天** S ＝ {t ∈ D : name_old(t) = name_full(t)}，**換名天** W ＝ D \ S。
  `Δ = mean_D(d)`，`Δ = (Σ_S d + Σ_W d)/|D|`（＋日集合差桶）。報：`|W|/|D|`、`share_W = Σ_W d / Σ_D d`、`share_S = Σ_S d / Σ_D d`、
  兩組各自的 old／full 平均 net 與天數。as-quoted 與 buyable-only 各做一次；turnover_raw 臂相對 old 也做一次（輔助）。
- **事先聲明的恆等式**：`Y = labels(ex)["V"]` 與池無關，`Y.where(ok)` 只遮罩，所以同名天的 `d_t` 依構造為 0。
  因此 P3 實際上是儀器檢查：`|Σ_S d| / |D| < 1e-9 bps` 才算儀器正常；不為 0 即卡片的「不成立」分支（計算路徑有問題）。
  真正有資訊量的是 P2（換名天比例）與下面的集中度。
- **換名天分類**（描述用）：(a) old 的 #1 當天不在 full 池（被修正剔除）；(b) old 的 #1 仍在 full 池，但 full 的 #1 不在 old 池（新進者勝出）；
  (c) 其他（依構造應為 0：兩名都在兩池時排序相同）。報各類天數與 Σd 佔比，並報 (a) 類被剔除的原因旗標
  ——逐一 fix 單獨開時該名是否仍被剔除（turnover_raw／floor_raw_prev／lock_same_track 各自的命中天數）。
- **集中度**：把換名天依「與 Δ 同號的貢獻」由大到小排序，報累積達 Σ_W d 的 50%／80% 所需天數（及佔 |D| 比例）、前 10 天的貢獻佔比。
- **null 帶**（只供圖 1，不是 gate）：g1 section D 的 circular-roll null，offsets ＝ `range(-50, 51, 5)` 去 0（20 個），兩臂各一組，
  報 null 平均與 5／95 百分位，並畫累積 net 的 5–95% 帶。

#### 7.3 凍結預測 → 裁決草案對照

| # | 預測 | 判準（as-quoted；buyable-only 同報） |
|---|---|---|
| P1 | 修正池量級 ≤ −10 bps/day，號誌不變 | full as-quoted net ≤ −10 **且** buyable-only ≤ −10；兩臂 net ≤ 0 |
| P2 | 換名天少 | `|W|/|D|` ≤ 15% |
| P3 | Δ 來自換名天 | `share_W` ≥ 70%（且同名天恆等式成立） |
| 不成立 | Δ 主要來自同名天 | `share_S` ≥ 50% → 不出讀數，開 `role:research_engineer` 子 issue 查計算路徑 |

- P1∧P2∧P3 → 裁決草案「成立：只是量級翻」；後果＝L-TWX02 補發表值（附資料版本漂移 −2.28／−1.37），換名天比例列為候選前哨。
- P1∧P3 但 P2 未命中（換名天 > 15%）→ 照實回報「量級翻，但不是少數幾天的放大效應」，候選前哨軸不開。
- 其餘組合照實回報，不硬判。verdict（L-TWX02 NoGo）不在本卡裁決範圍內。

#### 7.4 Kill 條件（操作化）

- **K1**：old 臂重現已發表 −2.28（as-quoted）／−2.11（buyable-only），|差| ≤ 0.01；不重現 → 停。
- **K1b**：full 臂重現 TWD-DAT-005 T0 的 −15.60／−16.00，|差| ≤ 0.01；不重現 → 輸入漂了，停。
- 已花面：sample 與 TWD-DAT-005 S2 相同（2019-01-02..2026-09-03 已花面）；不碰 FROZEN、不碰 2026-09-03 之後。
- K4：不改 `modules/`、`tools/`、`configs/`、`tests/`；不改 `lessons.yaml`。一次性腳本放 `autoresearch/tw_twx02_rank1_shift/tools/`。

#### 7.5 產出

- T0：`t0/s1_decomp.json`（每臂每口徑一筆，含 `code_hash`、`data_manifest_hash`、`platform_version`）；逐日表 `t0/s1_daily.csv`（日期、兩臂名字、net、d_t、分類）。
- 圖：`reports/fig_cum_null.png`（累積 net vs roll-null 帶）、`reports/fig_year_bar.png`（逐年 bar：Δ 的同名／換名貢獻＋逐日 net 的 Q1／中位）、
  `reports/fig_concentration.png`（裁決診斷：換名天貢獻集中度曲線）。
- T1 `reports/t1_brief.md`、T2 `reports/t2_report.md`，`design.md` §8 追記卡片 7–9。

---

### §8 卡片 7–9（S2 追記，結果後寫；§0–§7 自 `bbf7516` 起不改）

S1 讀數：`ac1bcaa`（`t0/s1_decomp.json`、`t0/s1_daily.csv`；**非預註冊**的敏感度分析 `t0/s1_posthoc.json`）。報告：`reports/t1_brief.md`、`reports/t2_report.md`。

#### 8.1 卡片 7：結果

- **K1 通過**：old as-quoted −2.2794（差 +0.0006）、buyable-only −2.1141（差 −0.0041）。**K1b 通過**：full −15.5979／−15.9997，與 TWD-DAT-005 T0 逐位相等。三臂六讀數對 parent T0 差 0.0。
- **Δ（full − old）**：as-quoted −13.32、buyable-only −13.89 bps/day；turnover_raw 單項 −11.00（佔 83%，重現卡片動機欄）。日集合差 0／0。
- **P1 命中**：full −15.60／−16.00 ≤ −10，兩臂 net ≤ 0。**P2 命中**：換名天 78/1816 ＝ 4.3%（buyable 71 ＝ 3.9%）。
  **P3 命中**：share_W ＝ 100%，同名天 |d| 最大 0.0（恆等式成立，儀器正常）。「不成立」分支未觸發。
- 換名天分類（as-quoted）：(a) 被修正剔除 18 天、佔 Δ 20%；(b) 新進者勝出 60 天、佔 80%；(c) 0 天。(a) 類逐一 fix 單獨命中：lock_same_track 14、turnover_raw 8、floor_raw_prev 1。
- **集中度**：3 天累積到 Σ_W d 的 50%、4 天到 80%（buyable 3／5）。前 4 天（2021-10-25、10-27、2023-05-11、08-02）都是 (b) 類，full 的 rank#1 都是 **8476**、單日 net 約 −5,000 bps（label ≈ −50%），合計 −10.71 bps/day，佔 Δ 80.4%。
- **資料錯誤（S1 診斷發現，非預註冊）**：8476 在 `tw_daily` 的 raw_close 逐日 ×2 跳動（例 2021-10-20..28：49.8／24.1／49.2／24.9／49.9／26.3／52.7），同日 13:00 快照 p1300 平穩在 54–59，
  exec `fac` 也跟著 0.94↔0.47 跳——是價格口徑混列（`docs/data_sources.md`「`tw_daily.bars` 的價格口徑」），不是市場行為。
  old 池也有 17 天 rank#1 是 8476（7 天 net ≈ +100%、5 天 ≈ −50%），合計對 old 平均貢獻 **+26.0 bps/day**——已發表的 −2.28 本身也被污染。
- **post-hoc（非預註冊，不作 gate）**：S-a（決策時點可知：排除 |chg@c(t−1)| > 10.5% 的 name-day 後重排）old −25.14／full −26.41（buyable −24.74／−26.37）；
  S-b（事後依 label 剔除兩臂任一 rank#1 |Y| > 25% 的 16 天）old −28.21／full −30.84（buyable −28.05／−31.25）。
  池間差（full − old）在 S-a 為 −1.27／−1.63、在 S-b 為 −2.63／−3.20 bps/day。census：full 池內 |chg| > 10.5% 的 name-day 339 個、分布在 166 檔（8476 54、6550 19、6763 11…），其中 122 個是 rank#1 天。
- roll-null（只供圖，不是 gate）：old null 平均 −9.97 [p5 −19.9, p95 +4.8]；full −6.06 [−22.6, +22.3]。兩臂點估計都落在 null 帶內。

#### 8.2 卡片 8：裁決草案（交 ResearchReviewer；裁決權不在本 agent）

- 依 §7.3：**P1∧P2∧P3 → 照字面「成立：只是量級翻」**。
- 但 P1 的量級依賴資料錯誤：Δ 的 80% 來自 4 個 8476 口徑錯誤天，old 的 −2.28 也含 8476 的 +26.0 bps/day。
  **建議記為「號誌成立且更強；量級無法以現行 `tw_daily` 發表」**：號誌（net ≤ 0）在預註冊讀數與兩種 post-hoc 處理下都成立、而且更負（−25～−31）；
  乾淨的池間差約 1.3–2.6 bps/day（as-quoted；buyable 1.6–3.2），S-a 下 < m ＝ 2.28——「−2.28 → −15.60 的量級翻」主要是 8476 造成的，不是池修正。
- L-TWX02 verdict（NoGo）不動。建議 Librarian 在 L-TWX02 加附註（不新增 lesson）：
  「修正池 −15.60／−16.00 的量級被 tw_daily 價格口徑錯誤（8476）主導；排除 |chg| > 10.5% 後兩池為 −25.1／−26.4；量級待口徑修復後重發表，號誌穩」。
- 前哨（卡片期望欄）：換名天比例 4.3% 確實小、Δ 確實集中在換名天，但集中的原因是資料錯誤名字進出池，**「換名天比例」不宜在口徑修復前當前哨**——建議不開這個候選軸。

#### 8.3 卡片 9：後果

- **關了的軸**：「L-TWX02 的池修正位移是同名天計算路徑問題」——同名天恆等式為 0，不用再查（P3 是儀器檢查，通過）。
- **不開的軸**：「換名天比例 × k=1 讀數前哨」——在現行 tw_daily 下，它量到的是資料錯誤名字的進出，不是池邊界效應（§8.2）。
- **開了的 thread（交 ResearchReviewer／HypothesisLead 決定，本卡不開 issue）**：
  1. **「tw_daily 價格口徑錯誤（8476 等 166 檔 |chg| > 10.5%）對 turnover_raw 修正與 TWD-DAT-005 全部讀數的影響」**。
     建議開 `role:research_engineer` issue（量：A′ 漲幅榜／turnover 類讀數在排除口徑錯誤 name-day 後的位移）或 `[DataPlatform]` issue（修：8476 等的 raw_close 混列，對應 `tw_price_basis` 重建）。
     turnover_raw 修正用的正是 raw 價，口徑錯誤會直接進池籍判定，所以 TWD-DAT-005 的 L-TWX02（以及其他 turnover 敏感讀數）都可能受影響。
  2. L-TWX02 附註交 Librarian（§8.2）。
- 本卡為 confirmatory，但不新增 `L-*`；`lessons.yaml` 不動。
