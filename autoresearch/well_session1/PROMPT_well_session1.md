延續 RLHF_Quant autoresearch 研究（branch: autoresearch；上一輪 well_clock1 / well_gen12 結案，時鐘軸與免費價格外模態域皆收口）。回答與文件用繁體中文，git message 用英文。

先讀：`autoresearch/_common.md` §★ 與 §0；`baseline.md` ⚠️ 與 §C 的 L-WC1-01 / L-S5-01~03 / L-S6B-01 / L-S6C-01~04 / L-MO19 / L-WG12-01；`btcusdt_1min_l2_exec/closure.md`（R-L201）；`btcusdt_1min_mcts_oracle/PROMPT_stage6b.md` §1–§4 與 `reports/stage6b_g0g1.md`、`s5_costmult_demo` closure；`well_clock1/closure.md` P1/P3；`well_gen12/reports/wg12_p0_audit.md`（C5 bookDepth 可得性）；memory `feedback_icmi_balanced_method` / `feedback_frozen_test_discipline`。

## 本輪定位（用戶裁決 2026-09-08）

時鐘軸在 **方向層** 已收口（L-WC1-01）。本輪不重開方向宣稱，改測三件**目前只有論證、沒有量測**的事，外加一件退化但用戶要求補齊的記錄件。全部零 RL、零訓練、零 frozen 讀取（dev ≤ 2024-12-10）。

用 `/worktree` 開 campaign，目錄 `autoresearch/well_session1/`、工具 `tools/well_gen/ws1_*.py`（import `wf1_run` / `wg7_common` / `wc1_common`）。執行前檢查無其他 `tools/well_gen` 或 `main.py` 程序在跑。

### 上一輪對話已確立、本輪視為既有事實（不需重新推導）

1. **W1 結構**（`tools/well_gen/wf1_run.py:43` `build_segments_full`）：4h bar、U9、`L168,L720,H = 42,180,6`，`reb = arange(L720, n-H, H)` → **換倉週期 H=6 根 4h bar 恰等於 24h**，故**每個 symbol 的所有 W1 決策點固定落在同一 UTC 小時**，日內相位只有 6 種（0/4/8/12/16/20 UTC）且與 symbol 共線 → 「W1 按時段切」結構退化，這是 A 被降為記錄件的原因。wc1 P3 的「T0 六個日內相位極差 0.315」即此六相位的散佈，當時只當 null 帶用、未列表。
2. **Stage 6b 臂結構** = `src × exit × (Δ,W) × κ` 四軸正交。`src ∈ {donch, zz, engulf, demo}` 是觸發源；`exit ∈ {he, mfe}` 是**由 S5 演進的出場族**：he 為 `e=s+W` 時間出場、mfe 為窗 `(s,s+W]` 內極值首現格出場（`future_exit=true` 紅線）。`demo` 是純 S5 血統貪婪段，不含任何規則訊號。
3. **demo 的 `n` 與規則臂的 `n` 語義相反**（本輪已從 `stage6b_label_stats.tsv` pooled valid 算出，κ=0.30）：
   - 全部 36 個 demo cell 的 `bad①成本` **恆為 0.0%**（S5 構造保證 gross ≥ B）→ demo 的 n 是**段的貪婪度旋鈕**，good% 隨 n **上升**（he d1W60：60.0 → 65.6 → 74.2%）。
   - 規則臂的 n 是**真的成本篩子**，good% 隨 n **下降**、bad①上升（donch he d1W60：15.2→13.4→9.3%；bad① 75.1→80.3→88.1%）。zz / engulf 同號。
   - exit 族分岔：demo **he** 唯一失敗模式 = MAE>κR，n↑ → κR 帶變寬 → bad② 40.0→25.8% → good% 拉升；demo **mfe** 失敗模式兩個互相抵消（bad③短段 2.8→1.6% 改善、bad②MAE 6.0→8.3% 惡化）→ good% 卡在 90–91% **持平**。
   - 規則源 mfe good% 一致高於 he 約 +8~9pp（donch 16.7→25.2 / zz 18.1→26.6 / engulf 18.1→27.6，pooled 全 n）＝「窗內有極值」比「窗末在賺」容易，但屬 future_exit 紙上讀數。
4. **密度洞**：L-S5-03 兩個實測點 = **~510 段/fold 觸零帶**、**2,796 破產帶**；6b 密度 gate `K-6b-D = [30,1200]`。demo he d1W60 的 n 由 2→5，密度僅 1,674 → 1,381（**−17%**）；(Δ,W) 由 d1W60 換 d15W300 則 1,674 → 345（一步跨過頭）。**510–1,200 帶兩個旋鈕都沒有落點** → S5 G3 三臂與 6b G3 四臂 0/300 的結構原因是「參數格點在密度軸有洞」，此為論證、未量測。
5. **執行面離線可得性**（推翻上一輪「B 必須 live」的說法）：`wg12_p0_audit.md` 已驗證 Binance Vision `futures/um/daily/bookDepth` **U9 九幣全可得**（2023-01-01 → 2024-12-11、每幣 ~4,210 日檔、missing_days 2–4、每 4h bar 中位 480 個 ~30s 快照，欄位為 ±1%/±5% 累積名目，**無 top-of-book**）；L2 exec 已用 spot aggTrades 離線得 definite-fill 進場 60s med 0.945 / 兩腿 0.88–1.00。**只能 live 的僅二階兩項**：佇列位置（需 bookTicker，L-MO19 不免費）與逆選擇（反事實）。
6. **DST 天然實驗**：crypto 有兩個時鐘——TradFi 開盤隨日光節約漂移（NYSE 09:30 ET = 13:30 UTC 夏 / 14:30 UTC 冬；歐美切換日期不同步、每年約 3 週錯位），而 funding 結算 00/08/16 與 UTC 日界**釘死不動**。效應跟著 DST 平移 → TradFi 溢出；釘在固定 UTC → 交易所機制；兩者皆不成立 → 噪音。凡本輪時段讀數，**必須同時以 UTC 與 `America/New_York` 兩種 index 各報一次**。
7. 外部文獻定位（供對照，不作證據）：Shen/Urquhart/Wang (Financial Review 2022) 的 BTC intraday momentum 以 **UTC 日界**切首/末半小時、以成交量事後正當化，且作者自陳效應由 **liquidity provision** 驅動而非 late-informed trading → 與「時段＝成本/容量座標而非 alpha 座標」一致。

## Phase 與 STOP（依用戶指定順序 B′ → D → C → A）

**P0 審計**：bookDepth 下載與 4h/1h/1-min 對齊、DST 轉換日清單與兩種 index 的對照表、S5/6b 標籤重算器可複現性（抽查 ≥800 筆與既有 `stage6b_label_stats.tsv` 逐 bit 對帳）、W1 六相位的 symbol 歸屬表、1-min grid 缺口統計。→ report → **STOP**

**P1 = B′（時段執行成本，主軸、唯一結構不退化者）**：以 bookDepth 的 ±1%/±5% 累積名目建 24 個小時 bucket × U9 × {UTC, NY-local}；輸出每 bucket 的簿深中位與離散、以及 spread 代理（需明述 bookDepth 無 top-of-book 的限制與所用代理定義）。再乘 W1 六個決策相位與 wc1 的翻倉子集，換算「換倉落在薄時段」的 bps 成本差。null = circular-shift（日內相位 jitter 必含，L-WC1-01 方法學 (iii)）。→ report → **STOP**

**P2 = D（密度洞 n-sweep）**：demo he d1W60 的 `n` 外推 {8, 12, 16, 20}（κ 沿 {0.30,0.40,0.50}），純標籤重算、不碰訓練。主讀數 = 密度/fold 是否落入 510–1,200 帶、good% 與三個 bad 分項的走向。若能落入該帶，加做 d15W300 反向（n < 2）對稱檢查。→ report → **STOP**

**P3 = C（極值時鐘 = 6b mfe 軸補時段維度）**：BTC 1-min dev 上，每個 24h 窗的 MFE / MAE **極值出現時刻**的 UTC 小時分佈（兩種 index），以及極值幅度是否可由「該窗起點所處時段」事前預測（HGB 讀出、`feedback_icmi_balanced_method` 雙報 mi_nat + mi_bal 各配自身 null，短視界配 ic_act）。必配 circular-shift null 與植入式可學性控制。→ report → **STOP**

**P4 = A（W1 六相位，記錄件）**：把 wc1 P3 的 T0 六相位攤開列表（每相位 Sharpe / net / 段數 / 曝險），並以**重建 `reb` offset 0–5** 的六個平行宇宙（同資料、同規則、只改換倉相位）把時段與 symbol 解耦。報告須明寫退化限制（6 格、與 symbol 共線、每段持有 24h 涵蓋全部時段故損益不可歸因至單一時段），**定性為記錄件、不立案、不進 live 配方**。→ report → **STOP**

**P5 裁決表**：四 Phase 匯總 → 是否有任何一項升格為 live 執行工程配方 / 是否需開新井 / 是否關閉時段軸。

## 預登記預測（凍結，report 須附對照表）

- **P-WS1-1**：P1 熱門（13:00–17:00 UTC 夏令對應 NY 09:30–13:00）與最薄時段（02:00–06:00 UTC）的簿深比 ≥ 2×，但換算到 W1 換倉的 bps 成本差 **< 1 bps**（因 wc1 已測得純執行延遲斜率僅 −0.006 bps/h，且 W1 為 maker、可等 60–300 s）。
- **P-WS1-2**：P1 的時段結構在 UTC index 下比 NY-local index **更清晰**（因 U9 為 crypto-native、funding/UTC 日界釘死），DST 平移檢定不顯著。
- **P-WS1-3**：P2 的 n≈8–10 會把 demo he d1W60 密度帶到 ~1,000（落入 510–1,200 帶），good% 續升至 ~85%，bad② 續降 → **密度洞是格點洞而非結構洞**。
- **P-WS1-4**：P3 的極值出現時刻分佈會顯著偏向熱門時段（超 circular-shift null），但極值**幅度**的事前可預測性 ≤ null → 與 L-S6B-01「進場可定位但好壞不可分」同構。
- **P-WS1-5**：P4 六相位極差會複現 wc1 的 ~0.315 量級且不超過相位 jitter null → A 收口。

## 紀律

單變因；code flag-gated 預設關；commit 分 code / spec / report；每 Phase 寫 `reports/ws1_*.md`、更新 `research_tree.md` 與 `ws1_results.tsv`（schema 依 `_common.md` §0.2）；任何時段宣稱必附 UTC + NY-local 雙報與 circular-shift（含相位 jitter）null；6b/S5 標籤重算須與既有 TSV 對帳通過才可採信；結案寫 `closure.md`（<3KB）+ `baseline.md` 新增 L-WS1-01 一行 + MEMORY 索引一行；worktree 合併需用戶裁決。
