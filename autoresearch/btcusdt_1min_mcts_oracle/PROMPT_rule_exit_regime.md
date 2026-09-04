# 規則出場 replay sweep（A）＋ regime gate × TSMOM（B）＋ 補遺 S1/S2 —— 純離線執行輪 spec

**日期**：2026-09-03 ｜ **用戶裁決**：2026-09-03 問答輪（延續 Stage 6c 系列收口）｜
**零訓練、frozen test（ts ≥ 2022-01-01）不讀、mfe/_mfx 永不入執行路徑**｜
**本 spec 於執行前 commit；判準與預測寫定後不回改；儀器修正另立 commit 並在報告標示。**

動機（問答輪描述統計，scratchpad `pnl_vs_runlen.py`，事後量不可交易）：census 通道族
ρ(len, net) +0.55~+0.77、K 線族 −0.31~−0.39、mfe 口徑 +0.48~+0.54（構造性）→ 指向規則出場
參數方向。本輪只做 replay sweep 與 regime 條件化讀數，不創造新進場規則、不投 RL。

---

## §0 A0 讀碼紀錄（執行前逐行讀 `tools/mcts_oracle/s6_ta_scanner.py` 等；spec 凍結事實）

### §0.1 K 線族 base 臂（`pos_from_events(evd, exit_bars=20)`，15min TF）

- 狀態機：事件 d≠0 → 若 d≠p 記 entry 並**翻倉**（entries 只記方向改變）；**同向事件刷新 entry 時間戳**
  （不記新 entry）；無事件且 `k − entry ≥ exit_bars` → 平倉。exit_bars=20 TF bars × 15min = **W_exit=300**
  1min bars。
- 提前出場（run < 300）機制 = **反向事件翻倉**（無其他機制）。F3 train 實證（`s6_ta_targets_F3_train.parquet`）：

| 臂 | runs | len<300 | =300 | >300 | <300 者以翻倉結束 |
|---|---|---|---|---|---|
| hammer | 1434 | 6.2% | 70.9% | 22.9% | 98.9% |
| engulf | 1883 | 9.7% | 65.3% | 25.1% | 97.3% |
| invham | 1179 | 7.4% | 73.4% | 19.3% | 97.7% |

  → 「短單贏」的短單＝翻倉單（下一事件的進場）；>300 者＝同向事件刷新時限。W_exit sweep 只改變
  timeout 段（65–73%）與刷新後的延長長度，不改變翻倉。
- _mfx 變體：進場同 base，出場 = 窗內 mfe 平坦區（future-defined），窗 W_exit=20 TF bars（kline）
  或 N TF bars（donch）；**不入 sweep**。

### §0.2 donch（`scan_donch(H, L, C, N)`）

- 進場：`C[k] > hh[k]`（shift(1).rolling(N).max of H）→ 多；`C[k] < ll[k]` → 空；進場分支優先於出場分支，
  反向突破＝直接翻倉。
- 出場：`p==1 and C[k] < ll2[k]`（`shift(1).rolling(N//2).min` of L）→ 0；空側對稱 `hh2`。即**對向 N/2
  半通道**。參數化：半通道視窗 M = N//2 為硬編碼；本輪把 M 提為參數 M ∈ {N/4, N/2, N, 2N}。
- **A0 推論（執行前）**：M ≥ N 時出場通道等於/寬於進場對向通道，而進場分支先判 → 出場分支永不觸發
  → M=N 與 M=2N **退化為純翻倉（always-in after first entry）且兩者相同**。此為讀碼推論，執行時以
  target 相等 assert 驗證並如實報告。
- F3 train：donch_N20 runs 3177，flip 起訖 29.0%；N55 runs 1256，flip 21.7%。

### §0.3 zz（`scan_zz(C, atr, kz)`）

- always-in：自 pivot 起算 running extremum（hi/lo）回撤 ≥ kz×Wilder-ATR(20) → 確認反轉 → 翻倉。
  **無平倉分支**；kz 同時定義進場與出場（不可分離）。F3 train flip 起訖 100%。
- 因此「zz kz ∈ {2,3,4,6}」是**進場＋出場聯合 sweep**（用戶格點；如實標示）。另加**純出場 overlay**
  以守「進場規則不動」：進場/翻倉維持 kz=3，加一條 `kz_exit` 回撤平倉（自 run 起算 running extremum
  回撤 ≥ kz_exit×ATR → 0；平倉後至下一次 kz=3 反轉確認才再進場）；kz_exit ∈ {1, 1.5, 2}
  （kz_exit ≥ 3 與 base 同，不列）。

### §0.4 sr（`scan_sr(..., exit_bars=20)`）

- 訊號：bounce（觸帶收回 fade）/ breakout（前收參考水平穿帶順向）；sig≠p 翻倉、同向刷新時限；
  無訊號且 `k − entry ≥ exit_bars` → 0。exit_bars=20 TF bars（1h 臂=1200min、4h 臂=4800min）。
- F3 train：sr_breakout_1h flip 起訖 96.5%、sr_bounce_4h 98.9%（median 480 = 2 根 4h bar）→ timeout
  幾乎不 binding；exit_bars sweep 預期影響極小（A0 推論）。

### §0.5 replay 口徑（`s6_g01_replay.py` → `dh_constrained_dp.replay_1x`）

- 宇宙：`load_universe_ts(fold, SIGNALS_DIR, split)`（D60 train+valid parquet 聯集、`best_target_flat ≥ 0`、
  分鐘縫界 r=0）；train = ts < valid_start、valid = [valid_start, valid_end_excl)；F1–F4 valid =
  2020H1 / 2020H2 / 2021H1 / 2021H2（`wf_folds.json`），全部 < 2022-01-01。
- 會計：1× 曝險、單利、`step = t·r − |Δt|·c`、段末平倉 leg；taker c=0.0007/leg（14bp RT）、
  maker c=0.00035/leg（7bp RT）；bps = net×1e4。**pooled valid = 四折 valid net0 之和**（沿 G0' 定義）。
- targets 物化：TF bar k 收盤於 1min index c_k 確認 → `target[c_k+1 : c_{k+1}+1] = pos_tf[k]`
  （次 1min bar 收盤成交）。OHLC 由 raw npy 以 ts inner-join 對齊。

### §0.6 儀器自檢（必做）

各臂以 **base 參數**重算 targets，須與 `Datas/s6_ta_targets_{fold}_{split}.parquet` 該欄**逐 bar 相等**
（8 base 臂 × 8 fold/split），且 base 的 net0@taker 與 `stage6_g0g1.tsv` 對應列相等（±0.1 bps）。
不相等 → 停、修儀器（另立 commit）、報告記錄。

---

## §S1 補遺 1：盈虧 × 持單長度 按 regime 分層

- 工具：`tools/mcts_oracle/pnl_runlen_regime.py`（自 scratchpad `pnl_vs_runlen.py` 搬入＋regime）。
- 母體：census 8 個 base 臂（可執行口徑：net = v·(S[e]−S[s]) − 14bp、len = e − s）＋ mfe 三主臂
  `{donch,zz,engulf}_mfe_n3_c40` d1W60（future-defined，認識論對照：全觸發，net = max v·D − 14bp、
  len = 極值首現格）。
- 窗：F3 train / F3 valid（延續問答輪）＋ census 臂加報 pooled valid F1–F4。
- **regime 定義（backward-only，S1 與 B 共用）**：15min TF Wilder ATR(20) / Close 之 rolling
  percentile rank，視窗 **90 天（8640 根 15min bar）**、min_periods 480；三分位 low (<1/3) / mid /
  high (≥2/3)。進場點 regime = 執行 bar s 的**前一根已完成 15min bar**（`cidx ≤ s−1` 之最後一根）
  的讀數；warmup 不足者標 `na` 另列。
- 讀數：per (臂 × 窗 × regime) 之 n、勝率、median/mean net(bp)、Spearman ρ(len, net)、最長 1/4
  分位（以該臂該窗全體四分位切）之佔比與其勝率/median net。
- 輸出：`reports/pnl_runlen_regime.tsv` / `.md`。無 kill；描述統計。

## §A 規則出場參數 replay sweep

- 工具：`tools/mcts_oracle/rule_exit_sweep.py`（複用 `s6_ta_scanner` 的 `tf_resample / wilder_atr /
  kline_event_dirs / pos_from_events / scan_sr / scan_donch / scan_zz / expand_to_1min`；donch 的 M 與 zz
  的 kz_exit 以本地函式擴充，base 參數下與原函式逐 bar 相等）。
- **格點（凍結）**，進場規則不動：

| 家族（臂） | 出場參數 | 格點 | base |
|---|---|---|---|
| donch N20 / N55 @15min | 對向半通道視窗 M | {N//4, N//2, N, 2N} = N20 {5,10,20,40}；N55 {13,27,55,110} | N//2 |
| zz @15min（聯合） | kz | {2, 3, 4, 6} | 3 |
| zz @15min（純出場 overlay） | kz_exit（進場 kz=3） | {1, 1.5, 2} | 無（=base） |
| kline hammer/engulf/invham @15min | W_exit（1min） | {60,120,300,600} = exit_bars {4,8,20,40} | 300 |
| sr_breakout @1h / sr_bounce @4h | exit_bars | {10, 20, 40, 80}（0.5×/1×/2×/4×） | 20 |

  共 8 base 臂、格點列 8+3+4+12+8 = 35（含 8 個 base 對照列）。
- 會計：§0.5；**雙報 taker 14bp（主）與 maker 7bp（補遺 2，報告層敏感度）**。
- 讀數：per (config × fold × split × cost)：net0_bps、gross_bps、total_legs、n_runs、win_rate（run 淨
  損益 >0 比例，taker 口徑）、median run len（1min）。彙總：pooled valid（4 折和）、pos_folds、
  F3 train 對照。
- **判準（凍結，無 kill）**：報告層讀數。任一格點 pooled valid net@taker > 0 **且** 4/4 folds valid
  net@taker > 0 → 呈報用戶（不加冕、不投 RL）。maker 口徑同表另報，僅敏感度。
- _mfx 臂不進 sweep；報告以 `stage6_g0g1.tsv` 既有列作對照（標 future-defined）。
- 輸出：`reports/rule_exit_sweep.tsv` / `.md`。

## §B regime gate × crypto_universal TSMOM 4H（dev 窗，零訓練）

- 工具：`tools/universal_probe/regime_tsmom_gate.py`。
- 載體逐字沿 `final_oos.py::build`：4H、`sig = sign(C_t − C_{t−42})`（L=168h）、rebalance 每 6 bars
  （24h）、vol-sizing overlay `size = clip(σ*_s/σ_t, 0.25, 1.5)`（σ = 4H log-return EWMA span 180，
  σ*_s = **本輪 dev 窗**中位）、等權 universe9、成本 maker 2bps / taker 7bps per-side × |Δpos|。
  資料 = `Datas/universal/{SYM}_4hour.npy`（`resample_ohlcv.py` 既有產物）。
- **窗（紅線 2）**：**只用 ts < 2022-01-01**。註：crypto_universal 自身 dev 為 < 2024-12-11，本輪依用戶
  紅線字義取更嚴的 < 2022-01-01；2022-01-01～2024-12-10 段本輪不讀（既非本輪 dev 亦非 OOS，留待用戶
  裁決是否納入）。OOS（2024-12-11 起）已一次性消費，**不重讀**。
- regime（各標的自算、backward-only，於 rebalance bar 讀取並持有至下次 rebalance）：
  (i) **vol 三分位**：4H Wilder ATR(20)/Close 之 rolling percentile，視窗 90 天（540 根 4H bar）、
  min_periods 120（與 S1 同定義、同時長）；(ii) **trend 象限**（`regime_features.py` MA 象限）：
  sign(C − SMA_42) × VolHigh（vol_pct ≥ 2/3）→ 4 象限。
- 讀數：per (regime × fold)：pooled net（bar 內只平均當時處於該 regime 的標的）@maker/@taker、
  Sharpe@maker（√2190 年化）、breakeven bps、n_bars；**條件化 premium = Sharpe(regime 子集) −
  Sharpe(全樣本，同 fold)**。
- **null = shuffled-regime**：對每標的之 regime 標籤序列做 **block shuffle**（block = 30 天 = 180 根
  4H bar，整塊置換）、**99 draws**（seed 固定），每 draw 重算各 regime 的 premium → 取 p95。
- fold 結構：沿 `tsmom_scan.fold_signs`（pooled index 4 等長時段）。
- **判準（凍結）**：存在某 regime 使 premium > shuffled null p95 於 **≥3/4 folds** → 呈報；否則 regime
  gate 軸對此載體關閉。附：vol regime 由 obs 可測性以 HGB 探針（4H 特徵：ATR/Close、|r_1|、
  |r_6|、r_42 z-score，持出 fold）之 3-way AUC 記錄，僅為 P-B-1 前半之佐證，不進判準。
- 輸出：`autoresearch/crypto_universal/reports/regime_tsmom_gate.tsv` / `.md`（載體所在子專案）。

## §S2 補遺 2：maker 口徑
併入 §A 雙報（同一 TSV `cost` 欄）；報告層敏感度，不進主判準。

---

## §P 預測預登記（執行前寫死，不得回改）

- **P-A-1**：出場參數方向兌現（通道族 M 越大／kz 越大越不負；K 線族 W_exit 越短越不負），但 pooled
  valid net@taker 8/8 base 臂全格點仍 ≤ 0（既有錨：F3 train donch N55 −29,725.4 vs N20 −92,495.9 bps）。
- **P-A-2**：maker 口徑僅 hammer 類（gross 正）可能翻正個別 fold；無任何格點 4/4 folds 正。
- **P-S1-1**：長尾贏家佔比隨 vol regime 變化（high-vol 長尾 net 更大但勝率更低）；ρ 符號跨 regime 不變
  （通道族正、K 線族負、mfe 正）。
- **P-B-1**：vol regime 由 obs 可測（HGB 3-way AUC 明顯 >0.5；6c vol-clock 先例）；TSMOM 條件化
  premium 若正，量級落 shuffled null p95 內，≥3/4 folds 不成立。

## §R 紅線（任一違反即停）
1. 零訓練（HGB 探針僅 B 的 regime 可測性檢查）。2. ts ≥ 2022-01-01 硬性 clamp；OOS 不重讀。
3. mfe/_mfx 不入執行路徑、不作可執行宣稱。4. 判準寫定不回改；儀器修正另立 commit 並標示。
5. 程式碼於 worktree `worktree/rule-exit-regime`；commit 分層 spec / code / report；單進程。
6. 報告三種陳述分開標示：spec 凍結的／執行中發現的／執行者推論。

## §O 產出
`reports/pnl_runlen_regime.{tsv,md}`、`reports/rule_exit_sweep.{tsv,md}`、
`crypto_universal/reports/regime_tsmom_gate.{tsv,md}`；baseline.md 新 lesson 一行索引；research_tree.md
節點；記憶檔更新。明確不做：engulf 語境殘留、slide_window 120、mfe 好段教材、BC/RL 重開。
全部完成後停下呈報，不自行擴臂。

---

## §C 用戶裁決（2026-09-04）與 addendum（本節於執行前 commit）

### §C.1 出場參數軸收口（裁決：收口）
census 規則家族（8 base 臂）的可執行出場參數軸列為已窮盡：35 格點 × F1–F4 taker 35/35 負、4/4 折正 0/70；
改善全為交易數下降；「短單贏」為翻倉單不可經出場參數變現；先驗 L-XO01 / L-S6C-04 同向。未掃殘項（K 線
MAE 停損、跨 TF 出場、進出場聯合改寫）不再開 sweep，理由：上限＝_mfx 未來出場教材值而該資訊觀測不可得。
Lesson 維持 L-RX01 一行；不新增。

### §C.2 B addendum — 窗擴至 crypto_universal 自身 dev（< 2024-12-11）複測 BullHigh
- **動機**：本輪 B（<2022）BullHigh premium 四折同號正（+0.66/+1.40/+1.21/+1.74）但僅 F2/F3 超 null；
  前兩折 universe 3–6 檔、null p95 1.7–2.2；樣本為牛市偏態、Bear 象限深負 → 需一個含熊市年（2022）
  與完整 universe9 的非 OOS 窗複測。
- **窗**：ts < **2024-12-11**（`final_oos.py::OOS_START`，crypto_universal 自身 dev）；OOS（2024-12-11 起）
  **仍不讀**。BTC 1min frozen（≥2022）紅線不適用於此 4H universe9 載體之 dev 段——此為用戶 2026-09-04
  明確裁決。
- **方法不變**：載體、regime 定義、block-shuffle null（99 draws、seed 同）、fold=4 等長時段、判準
  「某 regime premium > null p95 於 ≥3/4 折」逐字沿 §B。σ* 依窗重算（載體定義使然）。
- **儀器**：`regime_tsmom_gate.py` 加 `--dev-end` 與 `--tag` 參數（flag-gated，預設 2022-01-01 行為不變）；
  輸出 `regime_tsmom_gate_dev2024*.tsv` 另檔，不覆寫 §B 產物。
- **誠實註記**：該段仍為載體規則的 in-sample（G1 以全歷史選出 L≥168h）；讀數屬 dev 級證據非 OOS；
  即便 BullHigh 成立，須再與 buy-and-hold 對照方能與 beta 分離（本 addendum 不做，留報告層建議）。
- **預測預登記（執行前寫死）**：
  - **P-B2-1**：BullHigh premium 在 4 折中 ≥3 折為正，但超 shuffled null p95 者 <3/4 → 判準仍不成立，
    B 軸終局關閉。
  - **P-B2-2**：Bear 兩象限 premium 於含 2022 熊市之折仍為負；vol 三分位符號仍逐折翻轉。
  - **P-B2-3**：全樣本 Sharpe@maker 較 <2022 窗下降（含 2022 熊市與 2023–24 震盪）。
