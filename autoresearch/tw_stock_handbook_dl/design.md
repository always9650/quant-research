# tw_stock_handbook_dl — design（台股 handbook 條件 × 深度學習：隔夜腿先、當沖腿後；2026-09-18 立案）

> 分支 `worktree/tw-handbook-dl-design`（base = `tw-daily`）。離線研究 + GPU 序列模型（RTX 4060 Ti 16 GB）；無 RL。
> 繼承 [tw_stock_tristate](../tw_stock_tristate/closure.md)（L-TRI01~09）與 [tw_stock_microstructure](../tw_stock_microstructure/design.md)（L-MIC01~03；§0「帶著走的結論」直接引用不重算）的儀器、資料層與 Lesson；上游 [tw_stock_xsec_daily](../tw_stock_xsec_daily/closure.md)（L-TWX01~09）、[tw_stock_strong_move](../tw_stock_strong_move/closure.md)（L-TSM01~16）、[tw_stock_board_pool](../tw_stock_board_pool/closure.md)（L-BP01~06）、[tw_stock_daytrading_operator](../tw_stock_daytrading_operator/closure.md)（L-OP01~07）。
> **不重開** tristate A1–A4 的規則臂；**允許**以學習模型重新使用 handbook 條件（條件 = 特徵與狀態定義，不是硬過濾）。
> 角色：第一角色 = 資料科學／DL 科學家（發現），第二角色 = 策略開發者（變現與 live-forward 可行性）；審計員紀律（null、預註冊、四層文件）保留為**方法**，不再是**目標**。
> **§3–§6 已於 2026-09-18 凍結**（§9 使用者版欄未填，P1 首個讀數前仍可補、之後不得填）；跑出數字後不得改動定義與判準，只可補記 §13。

## 0. 定位與紀律

| 項 | 約束 | 來源 |
|---|---|---|
| 定位 | 學一個**校準過的條件模型**，只在 `P(net > +c \| state)` 夠高時動、其餘記 0；主產物 = 每個 (label × 模型 × 表徵層) 變體在**同一格子、同一折、同一衡量標準**下的統一面板（§2.3）；變體相對優劣在歷史面直接讀，**絕對收益只在 forward 面確認**（§8） | 裁決 1 |
| 順序 | **先隔夜腿**（τ=13:00，買 `vwap_c10` → 賣隔日 `vwap_c01`，58.5 ｜ 38.0），**後當沖腿**（τ=09:30 / 10:00，賣 13:00–13:25 VWAP，43.5） | 裁決 2 |
| DL 入場 | B 層（5 分 bin 路徑序列編碼器）**必須贏 A 層**（handbook 狀態特徵 × LightGBM）；口徑 = 統一面板的 rank-IC / IR 與動作子集 net@主成本檔，四折中位皆高且 Q1 不低；贏隨機不算 | 裁決 3 |
| 測試面 | DEV 2019-01-29..2024-12-31 與 2025-01-02..2026-08-06 於前四個 TW campaign 皆已被讀過；本 campaign **不以「已花」為框架**（裁決 1），但讀數寫法仍為「valid / pseudo-test 面板」，「有收益」三字只准出現在 §8 forward 判準達標之後 | 裁決 1、L-TWX09 |
| 主讀數面 | **各折 TEST 面**（TRAIN 訓練、inner-val 只做 early-stop／校準／θ 反推）；inner-val 另列副欄；W4 錨的儀器對帳在 inner-val 做（同 W4 面） | 裁決 4 |
| 主成本檔 | 隔夜腿 **38.0**（≤ 2.8 折、HB-07-05），58.5 / 47.1 並列報；三分類 label 的 c = 38.0；當沖腿 43.5（32.1 / 23.0 並列） | 裁決 6 |
| 價軌 | 前收與漲跌停一律 `Datas/tw_min_close_panel.pkl`（L-OP07）；同軌相除（L-TSM12）；`tw_daily.bars` 只當成交額衛生與 0050 基準 | tristate §0 |
| 時間窗 | `tw_min.klines.ts` 為台北 wall clock 貼 UTC 標籤，一律 `ts::time`；禁 bar 序號、禁時區轉換；分鐘級量只在 volume>0 bar 上定義（2025 前無成交分鐘未回補） | tristate §0 |
| 法規數字 | 影片來源費率／規章 `needs_regulatory_check`，不進任何判準；最低手續費依券商，報兩線 | operator §0 |
| 工具 | `tools/tw_handbook_dl/`（`tools/` gitignored → `git add -f`）；報告表格用 `tools.tw_tristate.common.md`，不裝 tabulate；**不修改** tristate / microstructure 任何檔，跨 campaign 只讀（可 import） | 硬性紀律 |
| 文件治理 | 四層分離（[handbook_dl_results.tsv](handbook_dl_results.tsv) / [research_tree.md](research_tree.md) / reports / closure）；`decision` 單詞；每 Phase 一個 `/worktree`，完成 STOP 問合併 | `_common.md` §0、CLAUDE.md |

### 0.1 使用者裁決表

| # | 日期 | 裁決 |
|---|---|---|
| 1 | 2026-09-18 | 證據結構不以「歷史面已花」為框架；每個變體必出 §2.3 完整統一面板、一變體一列；絕對收益的確認面 = forward |
| 2 | 2026-09-18 | 先隔夜腿（τ=13:00，c10 → 隔日 c01，58.5 ｜ 38.0），後當沖腿（τ=09:30 / 10:00 → 13:00–13:25，43.5） |
| 3 | 2026-09-18 | DL 入場條件 = B 層必須贏 A 層（rank-IC / IR 與動作子集 net@主成本檔，四折中位皆高且 Q1 不低）；贏隨機不算 |
| 4 | 2026-09-18 | 統一面板主讀數面 = 各折 **TEST 面**；inner-val 副欄；W4 對帳在 inner-val |
| 5 | 2026-09-18 | A 層 = handbook τ 特徵 **＋ W2 t−1 鏡像家族**（amp30 / dt_share / vol20 / fin_util / rs / ret20 / ret60 / has_fut …）；W4 錨臂維持 W2-only 28 特徵 × q=2% |
| 6 | 2026-09-18 | 隔夜腿三分類 label c = **38.0**（同時定義階 2／3 的「主成本檔」= 38.0）；58.5 為非預註冊消融、仍並列報 |

### 0.2 Claude 實作假設（2026-09-18 提出、使用者未反對即採用；寫進凍結段）

label 不含滑價（滑價進 label 為 P3 變體）；名字層 hold-out = 固定 20% 名字、四折同組、從訓練整個移除；5 分 bin 快取建全 1,189 檔全期；資本中性會計 K_max = 10（隔夜）／5（當沖）；θ 由 inner-val 日均動作數反推；GBDT 亦 3 seeds；pseudo-test 以全 DEV 重訓；階 1 = 本模態的 P-METHO-01；A 層多任務 = 三個 LightGBM；σ label = |R|。細節見 §3–§6。

## 1. 問題重述與新格子

信念（使用者）：K 線走勢 + handbook 類規則存在「有條件才動」的當沖／隔日沖獲利方式，不是每天、每次都準。可量化翻譯：

```
格子：(日 t, 名字 s, 決策時點 τ)
狀態 x(t,s,τ) = [09:01→τ 的 5 分 bin 路徑序列]                     # B 層
              ⊕ [handbook 狀態特徵 @τ（每條標 HB-ID）+ W2 t−1 家族]   # A 層
              ⊕ [同日池內 rank-pct + 族群 + 池日均值]                  # C 層
動作 a ∈ { 隔日沖多（τ=13:00；買 vwap_c10 → 賣 vwap_c01(t+1)），
           當沖多（τ=09:30 買 vwap_c03 / τ=10:00 買 vwap_c04 → 賣 vwap_c10），
           不動（記 0、留在分母）}
模型輸出：μ̂ = E[net | x]、σ̂ = E[|R| | x]、p̂ = P(net > +c | x)（isotonic 校準，inner-val）
決策：p̂ ≥ θ_f（θ 由目標交易頻率在 inner-val 反推，不掃）；多任務變體另加 μ̂/σ̂ > 0
```

與既有格子的差異（不重跑其結論）：

| 既有格子 | 已知結論 | 本 campaign 的差異 |
|---|---|---|
| tristate A1（零參數狀態 S 當隔夜載體） | S 不含選擇資訊（L-TRI02） | handbook 條目改為**連續值特徵**進學習模型，不當硬過濾 |
| W4 隔夜腿（W2 28 特徵 × q=2% 尾部 × k=10） | 可學（4.2×）、net@58.5 +6.3 / @38.0 +26.9，但買最高波動、帶滑價全負 = L-TWX01 第三次重現（L-MIC03） | (1) label 改為**淨值條件期望／三分類 ±c**（直接修 L-TSM02「尾部標籤買最高波動」）；(2) 加分鐘路徑（B 層）；(3) **校準 + 棄權**取代固定 k；(4) 每變體帶完整對照面板 |
| W4 日內腿（同上、c03 → c10） | net@43.5 −91.5 比隨機更差；多方日內腿四軸關閉 | 當沖腿放**後**，且只在隔夜腿管線驗證後沿用；先驗仍為負（P-HD-04） |
| tristate A3（不動 gate 三層） | 日層反向、路徑層無自相關、名字層 = 池條件（L-TRI06/07） | 「不動」不再是規則層，而是校準模型的 θ；null 沿 L-TRI04/06（配對曝險與頻率） |
| 北極星「校準 + 棄權」井（R-CT01） | BTC 線唯一 mean 雙正部署冠軍，容量有限 | 移植到台股橫斷面 + 路徑編碼；新增 B 層與 C 層兩個表徵格子 |

## 2. 資料、分割、統一衡量標準

### 2.1 資料層

| 資料 | 狀態 | 用途 |
|---|---|---|
| `tw_min.klines` 1 分 K（1,189 檔、2018-12 起、`ts::time`） | 有 | 建 5 分 bin |
| **全池 5 分 bin 快取（P0-b 新建）**：全 1,189 檔 × 全期（2019-01-02..2026-08-06），每日 09:01–13:25 共 53 bin（`(09:00,09:05], …, (13:20,13:25]`）× {o,h,l,c,v,amt,vwap,n} + **13:00 單根 bar** 另存（c10 = `13:00 ≤ t ≤ 13:25` 含 13:00 bar，恆等式對帳需要）+ 前收（1min 軌）；只用 volume>0 bar 聚合，空 bin 價格前值填、v=0、旗標 `empty=1`；float32、分年 pkl ≈ 3.7 GB | **待建** | B 層序列、A 層 5 分特徵 |
| `tw_tristate_exec.pkl`（30 分檢查點 + svwap1300 / p1300 / hi1300 / lo1300 / hi1130 / lo1130 / v5_* / lo_1245 / hi_1245 / hi / lo / v_day / amt_day / fac）、`tw_tristate_pools.pkl`（hygiene / amp / hsA / hsB / locked_* / LU / LD / gain0930 / gain1300 / dt_share_t1 …）、`tw_min_close_panel.pkl` | 有 | 進出價（c01 / c02 / c03 / c04 / c10 VWAP）、池、鎖死、前收 |
| NetGetStocks `flags.* / daytrade.* / margin.* / theme.*`（2018-11 起、cron 22:40–23:10） | 有 | A 層 t−1 特徵（一律 t−1，L-BP02）、D1 池合法性 |
| `tw_industry.pkl`、`tw_us_prevnight.pkl` | 有 | C 層族群、美股前夜 |
| W2 `autoresearch/feature_diag/tw_stock/{ic_map,strong_test}.tsv` | 有 | A 層 W2 家族清單、W4 錨特徵集 |
| Study B +51 檔（`Datas/tw_xsec_backfill_symbols_batch1.json`，29 檔帶 `O` 後綴須去除） | **已驗證**（2026-09-18）：51/51 在 `tw_tristate_exec.pkl` 與 `tw_tristate_pools.pkl`；DEV 期間 42 檔有衛生池日（平均在池率 0.346） | 名字層 holdout |
| forward：券商 API 即時 K、盤前 `TWTBAU1` 當沖清單、`BFIF8U` | **待建**（NetGetStocks 端，P5 另立） | §8 |

### 2.2 分割（同一分割套用於所有變體）

| 面 | 範圍 | 角色 |
|---|---|---|
| DEV | 2019-01-29..2024-12-31（`tools/tw_xsec/folds.py`，`folds(n_dev, purge=41)`：TRAIN 711 / PURGE 41 / TEST 175 × 4；inner-train 495 / PURGE 41 / inner-val 175） | **主讀數面 = 四個 TEST 面**（裁決 4）；模型選擇、early-stop、isotonic 校準、θ 反推**只在 inner-val**；inner-val 讀數另列副欄 |
| 名字層 hold-out | 固定 20% 名字（`sha1(symbol)` mod 5 == 0，seed 固定；四折同一組），**從每折 TRAIN／inner-train 整個移除**；TEST 面主面板算在全池（seen ∪ unseen），§2.3「穩定」列另報 unseen − seen 差 | 橫斷面模型防記名字 |
| pseudo-test | 2025-01-02..2026-08-06；全 DEV 重訓（inner split 只做 ES／校準／θ）後**每變體讀一次**；只報「與 TEST 面方向一致／不一致」，不選任何東西 | 一致性 |
| Study B +51 檔 | 名字層 holdout（日期與 DEV 重疊）；報「未見名字的退化幅度」 | 一致性 |
| forward | 2026-09 起，§8 預寫判準 | **唯一絕對收益面** |

### 2.3 統一衡量標準（每個變體必出同一張面板；相同格子、相同折、相同成本梯；缺任一欄不得進 TSV）

| 類 | 指標 | 定義（凍結） |
|---|---|---|
| 統計 | `rank_ic` / `ir` | 逐日橫斷面 Spearman(分數, net@主成本檔) over 池（≥ 30 檔）；IC = 日均、IR = IC / std；四折中位與 Q1（第 2 低） |
| | `mi_lb` | 分數 rank-pct × label（迴歸：net rank-pct 20 bins；三分類：3 類；尾部：2 類）直方圖 MI，減 label-roll null（20 offsets）均值 = 下界；同時報 null p95 |
| | `auc` / `prec@10` | 只對尾部型 label 有意義（W4 同定義）；其他 label 填 `-` |
| 校準 | `ece`、reliability 曲線、p̂ 分箱實現勝率 | p̂ = P(net > +c) 經 inner-val isotonic 後在 TEST 面 10 等分箱；曲線存 report |
| 經濟 | 動作子集 **per-trade net**（bps）@ 成本梯（隔夜 58.5 / 47.1 / **38.0**；當沖 **43.5** / 32.1 / 23.0） | 動作子集 = `p̂ ≥ θ` 且每日 ≤ K_max（超過取 p̂ 前 K_max）；per-trade = 動作格 net 均值（對 W4 錨可比） |
| | 帶滑價線 | net − 0.5·(rs_進場窗 + rs_出場窗)（W4 同式；rs = exec cache 視窗 rs） |
| | 帶最低手續費線 | 每邊手續費 = max(名目 × 0.1425% × 折數, 20 元)，名目 = 進場價 × 1,000 股（**單位 1 張**假設，P3 補 size 敏感度）；38.0 檔對應 2.8 折 → 名目 < 約 5 萬時 20 元地板生效 |
| | **資本中性**日報酬 | `r_t = Σ_動作 net_i / K_max`，K_max = 10（隔夜）／5（當沖），不動記 0；`cn_ann`（×252）、`cn_sharpe`、`cn_maxdd`（算術累計）、`pct_days_pos`、逐年符號 |
| | `f_daily` | 日均動作數（θ 反推目標 = K_max，實現值另報） |
| 對照 | `randk_p95` | 同池同日隨機 K_max 檔 per-trade net，200 draws → 四折 p50 / p95 |
| | `randabst_p95` | **同 f 隨機棄權**：每日以與變體**相同動作數**隨機抽格（配對頻率 + 配對曝險，L-TRI04），200 draws → p95（per-trade 與資本中性兩版） |
| | `roll_p95` | 分數在折內日軸循環滾動 20 offsets → per-trade net p95 |
| | `junk_p95` | 同維度均勻隨機特徵 20 draws（B 層變體 = 路徑序列以同日內名字置換）→ rank-IC 與 net p95 |
| | `shuffle_ic` | 訓練 label 同日內置換 → 洩漏 tripwire（IC 應 ≈ 0） |
| | `poscontrol` | 兩個 X 欄合成 label → 管線 sanity（IC ≥ 0.3） |
| | `fixed_epoch` | GBDT 固定 200 樹／序列模型固定 10 epoch（無 ES）→ 定價 ES 選擇偏差 |
| | `a_layer_net` / `a_layer_ic` | **A 層 GBDT 同 label 同折**（B 層變體必填；A 層變體 = 自身） |
| | `w4_anchor_net` | W4 配方（W2-only 28 特徵 × q=2% × k=10）**在本 campaign 池與 TEST 面重跑**（每格都配）；儀器對帳另在 inner-val + W4 池重現 +6.3 / +26.9 / −91.5 |
| | `etf0050_24h` | 0050 24h 未遮罩（同日集合；L-TWX08） |
| 穩定 | `folds_sign`（四折 net@主檔符號）、`pseudo_sign`（pseudo-test 方向一致）、`studyb_delta`、`name_holdout_delta`（unseen − seen per-trade net） | |
| 診斷 | `vol20_rank` / `amp30_rank`（動作子集的池內 rank 中位；監看「買最高波動」）、`hold_min`（持有分鐘）、`lu_entry_pct`（進場印在漲停比例，應為 0 因已剔除）、`seed_spread`（3 seeds 的 net min–max） | |

TSV 一變體一列（[handbook_dl_results.tsv](handbook_dl_results.tsv)，固定欄 `sharpe/sortino/cagr/max_dd/win_rate/total_trades` 填資本中性版：Sharpe、Sortino、cn_ann、cn_maxdd、動作格勝率、動作格數）；完整表與曲線在 `reports/hd_NNN.md`。

## 3. 表徵三層（凍結）

### 3.1 A 層：handbook 狀態特徵 + W2 t−1 家族（可解釋；GBDT 基線；每條標來源 ID 與 τ）

只用 `≤ τ` 的 bin 與 t−1 盤後資料；`features_a.py` 每欄輸出 `(name, source_id, tau)`。

| 特徵族 | 特徵（τ 時刻可算） | 來源 |
|---|---|---|
| 均價線關係 | `(c_τ − svwap_τ)/svwap_τ`、連續在線上 bin 數、當日穿越次數、最近一次由下向上穿越距今 bin 數 | HB-07-10 / HB-08-10 |
| 關鍵兩條線 | 對「至今最大量 bin」高／低的相對位置、是否已突破且該 bin 後量 > 該 bin 量 | HB-08-09 / HB-07-23 |
| 量價三階段 | 階段旗標（上漲量增 → 回檔量縮不破 → 創高量增）、創今高次數、創高 bin 量比 | HB-08-07 / HB-07-09 / HB-07-22 |
| 關鍵價位 | 對昨高／昨低／開盤／早盤（09:01–09:30）高低／整數關卡的距離（tick 數） | HB-07-23 |
| 走勢四類 | range/ATR20、方向性效率 `|c_τ − o|/Σ|Δc|`、喇叭／區間旗標 | HB-08-23 / HB-06-01 / HB-06-03 |
| 振幅門檻 | 至 τ 實現振幅／前收、對 amp30 比 | HB-07-11 / HB-07-07 |
| 資金與熱度 | 累積量／值對 20 日同時段中位、族群成交額占比 z、P-A / P-B 旗標（pools.pkl `hsA` / `hsB`） | HB-07-21 / HB-10-01 / HB-07-12 / HB-08-06 |
| 尾盤狀態（隔夜腿） | S 五條的連續值版（`p1300/svwap1300`、`p1300/hi1300`、`v5_1300` 比、13:00 漲跌幅、`lo_1245` 距離） | HB-02-01 / HB-08-16 / HB-08-18（tristate design §4.2 S 定義） |
| 盤後 t−1 | `dt_share_t1`、注意款 t−1、`fin_util_t1`、`dfin5_t1`、`sbl_ratio_t1`、`short_ratio_t1`、`rev_yoy`（次月 11 日可用）、cnyes ≤ 09:00／≤ 13:00 標籤數 | D1–D4；HB-01-03 / HB-03-03 / HB-10-03 |
| **W2 t−1 鏡像家族**（裁決 5） | `amp30`、`vol20_t1`、`rs_t1`、`ret1/5/20/60_t1`、`over_t1`、`intra_t1`、`has_fut`、`liq20_rank`、`hi20_prox_t1`、`locked_up_t1`、`gap_0915`、`gain0930`（τ ≥ 09:30）、`gain1300`（τ = 13:00） | W2 `strong_test.tsv`（剔 overlap 與 `locked_*` 不可成交旗標） |

HB-ID 依 [tristate handbook_ledger](../tw_stock_tristate/reports/handbook_ledger.md)；P0-b 實作時逐條核對條目文字與 ID，對不上者在 report 標 `hb_id_unverified`。

### 3.2 B 層：路徑序列編碼器（DL 的位置）

- 輸入：09:01→τ 的 5 分 bin 序列（τ=13:00 → 48 bin；09:30 → 6；10:00 → 12），每 bin 特徵 = `{o,h,l,c,vwap}/前收 − 1`、`log((v+1)/(med20_同時段+1))`、`rs_bin = (h−l)/vwap`、`n / med20_同時段`、`empty` 旗標；**正規化（z-score）只在 inner-train fit**。
- 架構候選（小模型）：**TCN**（4 blocks × 64 ch、kernel 3、dilation 1/2/4/8）、**Transformer encoder**（2 層、d=64、4 heads、learned positional）、**GRU**（1 層、hidden 64）；readout = 序列 embedding ⊕ 標準化後的 A（+C）特徵 → MLP 128 → 三頭（§4）。
- 訓練：AdamW lr 1e-3、batch 1024、≤ 30 epoch、inner-val loss patience 5；**seed × 3**；每折 GPU 估 ≤ 5 分鐘（≈ 30 萬格 × 48 步）。
- 對照：`fixed_epoch`（10 epoch 無 ES）、junk（序列以同日內名字置換）。

### 3.3 C 層：橫斷面上下文

- A 層與 t−1 特徵的**同日池內 rank-pct**（W2 鏡像家族 IC 0.13 的載體）；交易所產業別（GBDT one-hot、序列模型 embedding dim 8）；當日池均值（`gain_τ`、實現振幅、累積量比三個）。
- C 層用全池算（特徵不是 label，不受名字 hold-out 影響）。

### 3.4 變體矩陣（統一面板比較的對象）

```
表徵 ∈ {A, A+C, A+B, A+B+C}  ×  模型 ∈ {LightGBM(A / A+C), TCN / Transformer / GRU(含 B)}
label ∈ {尾部 q=2%（W4 錨）, 三分類 ±38.0, 迴歸 net, 多任務 μ/σ/p}
腿   ∈ {隔夜（先）, 當沖（後；τ ∈ {09:30, 10:00}）}
```
單變因：每個 trial 相對前一個 Keep 只動一格；矩陣外的變體標「非預註冊」。

## 4. 標籤與損失（把成本放進目標；凍結）

| 頭 | 標籤 | 損失 | 用途 |
|---|---|---|---|
| μ | `net = R_leg − cost_main`（bps；**不含滑價**，滑價進 label 為 P3 變體 HD011） | Huber（δ = 100 bps） | 排序與期望淨值 |
| p | 三分類 `{net > +c, |net| ≤ c, net < −c}`，c = 38.0（隔夜）／43.5（當沖）；消融 c = 58.5（非預註冊） | CE（class weight = 逆先驗） | 棄權：`P(net > +c)` isotonic（inner-val）後對 θ |
| σ | `|R_leg|`（bps） | Huber | sizing 分母、多任務變體的第二條件 `μ̂/σ̂ > 0` |
| 尾部（錨） | `y = 1` iff 池相對報酬 ≥ 當日池 98 百分位（W4 同定義） | logloss | W4 錨與 HD001 |

- `R_leg`：隔夜 = `vwap_c01(t+1)/vwap_c10(t) − 1`；當沖 τ=09:30 = `vwap_c10/vwap_c03 − 1`、τ=10:00 = `vwap_c10/vwap_c04 − 1`；皆 1min 軌同軌。
- **θ 由目標交易頻率反推**：inner-val 上使日均動作數 = K_max（隔夜 10、當沖 5）；TEST 面以該 θ 套用、超過 K_max 取 p̂ 前 K_max；不掃 θ。迴歸 label 變體的 p̂ 以 `μ̂` 的 inner-val 分位數對應（同頻率）。
- A 層多任務 = 三個獨立 LightGBM（μ / p / σ）；序列模型為共享 encoder 三頭（loss 等權）。
- 出場**固定**：隔夜 `vwap_c01(t+1)`（09:01–09:15）主、`vwap_c02(t+1)`（09:15–09:30）為 P3 變體；當沖 `vwap_c10`。只學進場與棄權（L-TRI04：出場紀律 = 縮短曝險）。
- **可買性**：進場窗 VWAP ≥ LU − tol（tol = 0.5 tick）的格子在 label 與評估**同時**剔除；池 = `hygiene ∧ ¬locked_1300_up ∧ buyable`（隔夜）／`hygiene ∧ ¬locked_am_up ∧ buyable`（當沖）；`hygiene` 已含 D1 三條件（tristate §9 D001）。
- 跨日 label 的除權息機械跳空未剔除（`fac` 不含除息，microstructure §9 W003 補記）；report 標註。

## 5. 訓練協定與對照臂（凍結）

- 折內：inner-train → inner-val（ES、isotonic、θ）→ TRAIN 全體重訓（同 epoch 數／樹數）→ TEST 面讀數；四折各一次；名字層 hold-out 依 §2.2。
- **對照臂每折必跑**（§2.3「對照」列全部）：junk、label shuffle、positive control、fixed-epoch、A 層 GBDT（B 變體）、W4 錨、隨機 K_max、同 f 隨機棄權、滾動分數、0050 24h。缺任一臂不得進 TSV。
- seed × 3（GBDT 換 `bagging_seed` / `feature_fraction_seed`；序列模型換初始化與 shuffle）；報中位與 min–max（`seed_spread`）。
- 資源：LightGBM 分鐘級；序列模型每折 GPU ≤ 5 分鐘、每變體（4 折 × 3 seeds + fixed-epoch + junk 20）≤ 2 小時；GPU 訓練前先報估時，長工作 nohup + Monitor。
- 儀器對帳（P0-b 完成條件）：`panel.py` 以 W4 配方在 W4 池 + inner-val 重現 net@58.5 中位 +6.3 / @38.0 +26.9（隔夜）與 net@43.5 −91.5（日內），容差 ±1.0 bps；5 分 bin 快取的 `vwap_c01` / `vwap_c03` 恆等式對 `tw_tristate_exec.pkl` rel diff ≤ 1e-6（c10 加回 13:00 bar 後同）。

## 6. 評估階梯（go 條件；失敗 = 回 §3 換一格並記研究樹，不是結案；凍結）

| 階 | 問題 | 通過條件（TEST 面四折） |
|---|---|---|
| 1 | 表徵有資訊？（= 本模態 P-METHO-01） | `mi_lb` 中位 > label-roll null p95 **且** > 0.002；positive control IC ≥ 0.3；shuffle IC ∈ [−0.01, +0.01]；junk p95 < 主臂 rank-IC |
| 2 | **DL 入場**：B 層贏 A 層？ | (A+B[+C]) 對 (A[+C]) GBDT **同 label 同折**：`rank_ic`、`ir`、動作子集 net@主檔三項四折中位皆高，且 net Q1 不低於 A 層 Q1；否則寫「handbook 條件有效但不需要 DL」，後續以 A 層 GBDT 為主 |
| 3 | 棄權後子集可變現？ | net@主檔 per-trade 中位 > 0；資本中性 `cn_sharpe` > 同 f 隨機棄權 p95；per-trade > 隨機 K_max p95 與滾動 p95；帶滑價線與帶最低手續費線仍 > 0（中位）；診斷 `vol20_rank` 中位 ≤ 0.8（P-HD-06） |
| 4 | 一致性 | pseudo-test net@主檔同號；Study B 退化 ≤ 主檔 net 的 50%；name_holdout_delta ≥ −50% |
| 5 | forward 六個月 | §8 判準 |

階 3 的 randabst null 同時配對頻率與曝險（每日同動作數、同持有窗，L-TRI04）；階 3 不用「中位不降」字樣（L-TSM07）。

## 7. Phase 順序與 trial 對照（裁決 2）

| Phase | worktree | 內容 | trial | 產出 |
|---|---|---|---|---|
| P0-a | `tw-handbook-dl-design` | 本檔、研究樹、TSV 骨架 | — | 設計凍結 |
| P0-b | `tw-handbook-dl-p0` | `build_bins.py`（先 sanity 一個月恆等式再 nohup 全期）、`features_a.py`、`panel.py`（含全部對照臂；W4 對帳） | HD000（儀器對帳，decision = Keep/GateFail） | `Datas/tw_5min_bins_{year}.pkl`、`tools/tw_handbook_dl/` |
| P1 | `tw-handbook-dl-p1` | **隔夜腿 A 層** LightGBM：HD001 尾部 q=2%（相對 W4 錨只動特徵集）→ HD002 三分類 ±38.0 → HD003 迴歸 net → HD004 多任務（各相對 HD001 只動 label）→ HD005 A+C × P1 最佳 label（只動表徵） | HD001–HD005 | 每 trial 一份 report + 面板列 |
| P2 | `tw-handbook-dl-p2` | **隔夜腿 B 層**：TCN / Transformer / GRU × P1 最佳 label × 最佳 A[+C]；階 2 判 DL 入場 | HD006–HD008 | 同上 |
| P3 | `tw-handbook-dl-p3` | 隔夜腿變現：HD009 目標頻率 f ∈ {5, 20}/日（相對 K_max=10）、HD010 出場窗 c02、HD011 滑價進 label；最低手續費線 size 敏感度、可買性審計 | HD009–HD011 | 同上 |
| P4 | `tw-handbook-dl-p4` | **當沖腿**沿用 P1–P3 最佳管線：τ=09:30 與 10:00 各一 A 層、各一 B 層、變現一輪 | HD012–HD017 | 同上 |
| P5 | `tw-handbook-dl-p5` | forward 儀器：每日快照 + 模型輸出 + 實際可成交價；判準預寫（§8）；NetGetStocks 端 TWTBAU1 / BFIF8U 爬蟲另立 | F001 | `forward_snapshot.py` |

每 Phase 完成 STOP 回報、AskUserQuestion 問合併；每 Phase 結束更新 research_tree 一行、TSV 一列、report 一份；closure 只在 campaign 終態寫。

## 8. Forward（live-forward 可行性；裁決 1 的絕對收益確認面）

- 啟動前置：券商 API 即時 K（或每日 22:10 後補算 T+0 快照，先做 paper）、盤前 `TWTBAU1` 當沖清單、D1 旗標、`BFIF8U`。
- 每日記：候選池、模型 p̂ / μ̂ / σ̂、動作、進出場實際可成交價（VWAP 與若下單的委託價）、滑價、成本檔（依實際折數與最低費）、0050 24h、隨機 K_max、同 f 隨機棄權、五檔快照（未來 HB-08-15 / HB-08-27 類規則的資料）。
- **預寫判準（開始記錄前凍結，P5 寫入 §13 後不得改）**：六個月、≥ N 筆（隔夜 ≥ 300、當沖 ≥ 150）、動作子集 per-trade net@實際成本 中位 > 0、資本中性 Sharpe > 同 f 隨機棄權 p95、Sharpe > 0050 24h；**達標 → 才寫「有收益」**。
- 非自願隔夜倉（當沖沖不掉）只記錄不進判準。

## 9. 預註冊先驗（使用者與 Claude 各寫一版，事後逐條對照；讀數面 = TEST 面四折中位；使用者版 2026-09-18 未填，P1 首個讀數前可補）

| # | 預測 | Claude 先驗（2026-09-18） | 使用者版 |
|---|---|---|---|
| P-HD-01 | 隔夜腿 A 層 GBDT 迴歸 net label（HD003）動作子集 per-trade net | net@38.0 ∈ [+15, +40]、net@58.5 ∈ [−10, +15] | （待填） |
| P-HD-02 | 隔夜腿 B 層贏 A 層（階 2） | 機率 ~0.3；若贏，net@38.0 增量 ≤ +10 bps | （待填） |
| P-HD-03 | 三分類 ±38.0（HD002）校準與棄權 | ECE < 0.05；per-trade net 隨目標頻率 f 由 5 → 20/日單調下降 | （待填） |
| P-HD-04 | 當沖腿 A 層動作子集 | 勝率 ∈ [50%, 58%]、不到 64%；net@43.5 ∈ [−20, +5] | （待填） |
| P-HD-05 | 當沖腿 B 層贏 A 層 | 機率 ~0.2 | （待填） |
| P-HD-06 | 動作子集 `vol20_rank` | 尾部 label（HD001）> 0.8；迴歸／三分類 label ∈ [0.55, 0.75]（label 換掉即修掉「買最高波動」的一半以上） | （待填） |
| P-HD-07 | 出場窗 c01 → c02（HD010） | 毛利 −4 ~ −6、滑價 −8 ~ −12 → 帶滑價淨值改善 +2 ~ +6 | （待填） |
| P-HD-08 | HD001（A 層含 handbook + W2）對 W4 錨（W2-only）同 label 同面 | net@38.0 增量 ∈ [−5, +10]；handbook τ 特徵 gain 合計 < 30% | （待填） |
| P-HD-09 | 階 1 `mi_lb` | A 層 ∈ [0.005, 0.03]、A+B 與 A 層差 < 0.005 | （待填） |
| P-HD-10 | pseudo-test 一致性（階 4） | 隔夜腿最佳變體 net@38.0 同號但幅度縮 30–60%（W2 spent 面鏡像家族 IC 幅度縮 40%） | （待填） |

## 10. 紅線（沿用 tristate §7，違反即報告作廢）

1. 訊號嚴格早於進場窗；B 層序列只含 `≤ τ` 的 bin；A 層只用 `≤ τ` 欄位與 t−1 盤後資料；C 層 rank 用同 τ。
2. 價格分母 1min 軌前收；同軌相除；`tw_daily.bars` 只當成交額衛生與 0050。
3. `ts::time`；禁 bar 序號、禁時區轉換；只用 volume>0 bar 聚合 5 分 bin（空 bin 前值填、量 0、旗標）。
4. 漲跌停池層雙邊剔除 + 進場印在漲停剔除（label 與評估同時）。
5. 0050 未遮罩；新工具先 sanity 0050 逐折 = A′；`panel.py` 先重現 W4 錨。
6. 模型選擇、ES、校準、θ 只在 inner-val；TEST 面只讀；pseudo-test 每變體讀一次；forward 判準預寫。
7. 每個變體必出 §2.3 完整面板；缺任一對照臂不得進 TSV。
8. 單變因；變體矩陣外的探索標「非預註冊」；不事後加 label、不事後改 θ 反推規則。
9. 法規／費率 `needs_regulatory_check`；最低手續費依券商，報兩線。
10. 讀數寫法：歷史面寫「valid / pseudo-test 面板」；「有收益」只在 §8 達標後。
11. 不修改 tristate / microstructure 任何檔；跨 campaign 引用只讀。

## 11. 已知邊界與 open questions

- 2019–2024 偏多頭；倖存者偏誤（約 7 檔下市、4 檔無 券商 API 合約）；2025 前無成交分鐘未回補（空 bin 旗標）。
- 分鐘網格 `open` 缺欄的技術債（tristate intraday cache）在本輪 5 分 bin 建置時一併解決（存 o）；tristate 快取本身不動。
- 概念股映射有前視 → 族群仍用交易所產業別 + 相關性分群。
- 序列模型裸 IC 會因隱性正則化虛漲（L-KEMB-03）→ 階 1 一律 MI 下界；階 2 同時看 IC 與 net。
- TEST 面於前四個 campaign 已被 selector 類研究讀過（tw_xsec A′、W4 特徵清單在整個 DEV 選出）→ 本 campaign 的 A 層 W2 家族帶 in-sample 成分；forward 是唯一乾淨面。
- 滑價是模型不是量測；最低手續費線假設 1 張。
- 跨 campaign 帶著走的結構性數字（鏡像 ρ −0.73、勝率 41.7%、成本牆 102 等）見 [microstructure design §0](../tw_stock_microstructure/design.md)。
- 未決（第二階段）：B 層 cross-attention 到同族群名字序列（關係型井）；出場進模型；size 進模型。

## 12. 工具鏈規格（P0-b 建；全部放 `tools/tw_handbook_dl/`）

| 檔 | 用途 | 規格 |
|---|---|---|
| `build_bins.py` | 全池 5 分 bin 快取 | SQL 聚合 `tw_min.klines`（`ts::time`、volume>0、`(lo, hi]` 53 bin + 13:00 bar）；輸出 `Datas/tw_5min_bins_{YYYY}.pkl`（MultiIndex (date, symbol) × 53 × {o,h,l,c,v,amt,vwap,n,empty}，float32）+ `tw_5min_bins_meta.json`；`--sanity-month YYYY-MM` 先對 exec cache 恆等式，過了才 `--full` nohup |
| `features_a.py` | A 層 + C 層特徵 | 讀 bins + exec/pools + DB 四組資料層；輸出 `Datas/tw_hd_features_{leg}_{tau}.pkl` 與欄位表 `(name, source_id, tau, family)`；`--leg overnight --tau 1300` |
| `panel.py` | 統一面板 + 全部對照臂 | 輸入 = 分數面板（cell × fold × face）+ label 種類；輸出 §2.3 全欄位 markdown + TSV 一列；`--reconcile-w4` 重現 W4 錨 |
| `folds_hd.py` | 折 + 名字 hold-out | 包 `tw_xsec.folds(purge=41)`；名字 hash 固定 |
| `train_gbdt.py` / `train_seq.py` | A 層 / B 層訓練 | 依 §3–§5；輸出分數面板給 `panel.py` |
| `forward_snapshot.py`（P5） | 每日快照 | §8 |

## 13. 執行後補記（不得改 §3–§6；執行輪填）

- （P0-a 2026-09-18）設計由 `Doc/tw_handbook_dl_design_draft.md` 整理；裁決 4–6 與 §0.2 假設寫入。**§3–§6 凍結**；§9 使用者版欄未填（使用者未於本輪提供），P1 首個讀數前仍可補入、之後不得填。
- （P0-a 2026-09-18 先決條件檢查）Study B +51 檔 51/51 在 exec / pools（去 `O` 後綴），42 檔有 DEV 衛生池日；`tw_min.klines` 連線正常、全池 5 日 5 分 bin 聚合 3.8 s（全期估 ≈ 25 分鐘）；DEV 2019-01-02..2024-12-31 = 1,452 日、`folds(1452, purge=41)` TEST 面 f1 2022-02-18..2022-10-31 … f4 2024-04-18..2024-12-31（inner-val 與 W4 同幾何）；W2 `strong_test.tsv` 與 `tools.tw_microstructure.w4_supervised_bound` 可讀；GPU RTX 4060 Ti 16 GB、torch 2.6 cu124、lightgbm 4.7、磁碟餘 109 GB。P0-b 無阻擋項。
- **2026-09-18 HD000（P0-b 儀器輪）**：`tools/tw_handbook_dl/{build_bins,folds_hd,legs,panel,train_gbdt,features_a,anchor_w4}.py` 落地。(1) 5 分 bin 全池快取 `Datas/tw_5min_bins_{2019..2026}.pkl`（3.68 GB）恆等式對 `tw_tristate_exec.pkl` **PASS**（vwap rel ≤ 2.1e-7 = float32 捨入、v/n/hi/lo 完全相等；c09 = bins 42..47 − 13:00 bar、c10 = 13:00 bar + bins 48..52）。(2) W4 錨對帳 **PASS**：W4 配方在 W4 池 + inner-val 完整重跑 = W004 報告（+6.3 / +26.8 / −91.5），面板會計與 W4 econ 逐折相同到 0.01 bps。(3) A 層 τ=13:00 79 欄（bins 33 + pools 2 + W2 44）、09:30 66 欄、10:00 68 欄，每欄標 HB-ID 與 τ（[hd_000_feature_spec.md](reports/hd_000_feature_spec.md)）。(4) W4 配方在本 campaign 池（＋可買性）、名字 hold-out、TEST 面上的錨值：隔夜 net@38.0 中位 **+30.2**（Q1 +30.0；帶滑價 −30.0；vol20 rank 0.85；階 1 過、階 3 敗於滑價線），日內 net@43.5 中位 **−90.3**、rank-IC **−0.15**（反向排序，L-MIC03 重現）→ HD001+ 的 `w4_anchor` 欄。**實作補記（不改 §3–§6 定義）**：(a) per-trade 會計 = W4 慣例（日均值再對有動作日平均），資本中性另報；(b) roll null offset ≥ 25 日（第一版 5 日起時 roll p95 貼近主臂，慢變數名字排序天生存活）；(c) shuffle tripwire：置換 label 的模型仍是強 IC 特徵的函數，|IC| 地板 ~0.03 隨機符號，階 1 實作為 `|shuffle IC| ≤ max(0.01, 0.3×|主臂 IC|)`，原始值進 TSV；(d) inner-val 面 ECE 恆為 0（同面擬合），TSV 取 TEST 面；(e) 訓練列保留 ≥ 50% 特徵非 NaN 的格（W4 為 dropna）；(f) fixed_epoch / junk 在 TEST 面讀、shuffle / poscontrol 只在 inner-val 讀 IC；(g) `ind_amt_share_z` clip ±10。先決條件全過，P1 可開。詳見 [reports/hd_000.md](reports/hd_000.md)。
- **2026-09-18/19 P1（HD001–HD005，隔夜腿 A 層 LightGBM）**：`tools/tw_handbook_dl/run_p1.py`。讀數（TEST 面四折中位，全部 valid 面板）：HD001 A 79 欄 × 尾部 net@38.0 **+26.1**（Q1 +25.1、IC +0.126）vs W4 錨 +30.2 → Refine；HD002 三分類 ±38 **+28.5**（Q1 +24.8、IC +0.127、Sharpe 3.44、f 6.7/日、ECE 0.020）→ **Keep = P1 參照**；HD003 迴歸 +28.5（Q1 +27.6、IC +0.130）但 f 4.1/日、Sharpe 2.48、seeds 離散 4.6 → Noise；HD004 多任務 +27.6 = HD002（μ/σ 閘門冗餘）→ Noise；HD005 A+C +40.0 但 IC 與 top-10 淨值 = HD002、fold 1 f 0.75、Sharpe 3.08 → Noise。五個變體 pseudo-test 全同號（+35 ~ +52）、帶滑價線全負（−15 ~ −35）、**vol20 rank 全在 0.847–0.864**（P-HD-06 未命中：買最高波動來自特徵集的鏡像排序，換 label 修不掉）；handbook bin 特徵 gain 38%（P-HD-08 gain 未命中、增量 −4.1 命中）但沒換成淨值；P-HD-01 命中、P-HD-03 ECE 命中。**階 2 的 A 層對照 = HD002；P2 以 A+B 為主（A+C 不優於 A）。方法補記（不改 §3–§6）**：(a) **MI-vs-label-roll 門檻在本面板為噪音級**（HD002 過 0.0002、HD004 差 0.0001）——分數與 label 都含名字持久成分，滾動 label 仍對得上名字，null 保留大部分 MI；迴歸 label 以 20 bins 算 MI 其 null95 又比三分類／尾部高一倍以上，label 種類間不可比；階 1 判讀以 rank-IC vs junk p95 為主、MI 欄照報；(b) positive control 自 HD002 起以同日 rank-pct 混合兩欄（HD001 raw 尺度 IC 0.39–0.48，仍 ≥ 0.3）；(c) θ 由 inner-val 反推、TEST 面 f 隨 regime 漂（0.75–9.9/日），per-trade 中位在 f 極小的折不可讀，棄權變體的比較口徑 = 資本中性 Sharpe / maxDD（L-TSM07）+ top-10 無棄權淨值；(d) junk null 的 TEST 面以 inner-train 模型評分（不重訓）；(e) 三 seeds 報中位 seed 的面板、`seed_spread` 為 min–max。§9 使用者版先驗：P1 首個讀數已出，**欄位關閉**（未填）。詳見 reports/hd_001–005.md。
- **2026-09-19 P2（HD006–HD008 + 拆解臂 HD007b，隔夜腿 B 層序列模型）**：`tools/tw_handbook_dl/{train_seq,run_p2}.py`；序列快取 `Datas/tw_hd_seq_1300.npz`（hygiene 420,543 格 × 48 bin × 9 通道 float32 0.73 GB；bin 47 收盤對 exec `p1300` rel ≤ 6e-8；med20 同時段以 panel rolling shift(1) 算）。三個編碼器相對 HD002 只加 B 層（TEST 面四折中位）：HD006 TCN net@38 **+28.1**（Q1 +24.7）/ IC +0.136；HD007 Transformer **+30.2**（Q1 +29.8）/ IC +0.136 / Sharpe 3.67——**階 2 四項算術判準全過**；HD008 GRU **+28.0**（Q1 +23.4）/ IC +0.130、階 1 不過（junk p95 IC > 主臂）。**但**三者的 junk null（A 層照舊、序列在同日內名字置換 20 draws、同架構）p95 IC 0.133–0.134 / net +28.4～+30.8 與主臂同量級，去 B embedding 只掉 0.002–0.004 IC、逐通道歸零 ±0.003。使用者裁決先跑**非預註冊拆解臂 HD007b**（A 層 → 同一 MLP head、不餵序列）：**+30.7 / IC 0.135 / Sharpe 3.78 與 HD007 等價** → HD007 的增量全屬「NN readout on A」、路徑 = 0；HD007 由 Refine 改判 Noise。**階 2 結論（裁決 3）：handbook 條件有效但不需要 DL——09:01→13:00 的 5 分 bin 路徑在 cls38 隔夜 label 上邊際貢獻 ≤ 0.005 IC、≤ 0 bps，三個編碼器一致；P3 參照 = HD002（A 層 LightGBM）。**「NN readout on A」的定位：四個 NN 變體 IC 一致 0.130–0.136 > LightGBM 0.127、資本中性 Sharpe 3.6–3.8 > 3.44（θ 在 TEST 面留下較多動作），但 top-10 無棄權淨值 +28.0～+30.5 ≈ HD002 +28.7、pseudo-test +26.9～+30.4 **低於** HD002 +44.4（HD006 例外 +46.0）、seeds 與 HD002 重疊 → 排序品質相同、差在棄權曲線形狀，不是新井、不另立參照。P-HD-02 命中（B 未贏）、P-HD-09 命中（MI 差 < 0.001）、P-HD-06 第 6–9 次未命中（vol20 rank 0.834–0.842）；帶滑價線四個變體全負（−16.8～−24.2）。**方法補記（不改 §3–§6）**：(a) B 層變體的 junk（A + 置換序列）語意 = 「同 readout、無路徑資訊」的 null，其 p95 ≈ NN-on-A 的讀數，與 A 層變體的 junk（0.006）不可比；階 1「junk p95 < 主臂 IC」在 B 變體上檢的是**路徑增量**，是本輪最有鑑別力的一條臂；(b) 序列模型 ES 依凍結協定（inner-val 加權 CE、patience 5）幾乎都停在 epoch 1–5：val loss 自第 2 epoch 起單調上升、但同面 rank-IC 在 epoch 2 達峰後只在 ±0.01 內漂（fold 1 TCN 診斷 ep1 0.165 / ep2 0.175 / ep12 0.155），fixed-epoch（10 epoch）臂淨值 +21.6～+28.3 為不 ES 的代價；(c) NN 的 p̂ 曲線與 LightGBM 形狀不同，θ 反推在 fold 1（2020-21 inner-val）對所有 NN 變體都偏嚴（TEST f 0.98–3.3/日），per-trade 中位在該折不可讀（L-TSM07），以資本中性 Sharpe 與 top-10 對照；(d) 同時動「readout 家族」與「輸入 + 路徑」的變體，單靠對 A-GBDT 的算術判準無法歸因，需要 junk 臂或 A-only 同架構臂；(e) 序列 z-score 於 inner-train fit、TRAIN refit 沿用同一組；價格通道未剔除除權息機械跳空（min −0.556），z 後 clip ±10。估時：TCN 25 min、Transformer 44 min、GRU 12 min、MLP 6 min（含 junk 20 × 4 折、3 seeds、pseudo）。詳見 reports/hd_006–008.md、hd_007b.md。
- **2026-09-19 P3（HD009–HD011，隔夜腿變現 + 審計）**：`tools/tw_handbook_dl/run_p3.py`、`legs.py`/`panel.py` 新增腿 `overnight_c02`。讀數（TEST 面四折中位，全部 valid 面板；參照 HD002 net@38 +28.5 / 帶滑價 −24.6 / Sharpe 3.44 / f 6.7）：**HD009** θ 目標頻率 f 5 → per-trade +35.4 但實現 f 2.83、%日>0 0.39、Sharpe 3.06、vol20 rank 0.871（θ 越嚴越買高波動）、帶滑價 −19.2；f 20 → K_max 上限綁死（= top-10 無棄權）+28.5、maxDD −8.0%、帶滑價 −25.8 → 無 f 同時贏 HD002、**f 軸關閉**（P-HD-03 弱命中：35.4 → 28.5 → 28.5）。**HD010** 出場窗 c01 → c02：rank-IC **0.064**（HD002 模型直接評在 c02 腿也 0.062、W4 錨 0.123 → 0.062 → 資訊不在、非模型問題）、net +15.6、**帶滑價 −26.3 更差**（P-HD-07 方向錯：動作子集毛利 −12.9 是池層面 −5.4 的 2.4 倍）、Sharpe 0.84、階 1 不過 → GateFail、**出場窗軸關閉（固定 c01）**；結構訊息：**隔夜腿的排序 edge 集中在開盤後 15 分鐘（09:01–09:15）的成交**。**HD011** 滑價進 label：**帶滑價線 −18.2（+6.4，三 seeds 全優、pseudo −13.2 vs −14.3）= P3 唯一撼動滑價牆的軸，但未過零**；原軸 net +33.2 是棄權效果（f 4.39、Sharpe 2.74、top-10 +24.1）；vol20 rank 0.837；gain 移向 us_prevnight / gap_0915 → Noise，forward 並列快照候選。**P3 審計**（HD002 動作子集）：最低手續費線 1 張 −1.7 bps（30% 動作觸 20 元地板）、≥ 3 張消失；可買性非瓶頸（池剔 0.26%、動作子集距漲停中位 36–51 tick、≤ 1% 者 1%）。**P3 結論：隔夜腿在歷史面沒有帶滑價線 > 0 的動作子集（錨 −30.0 → HD002 −24.6 → HD011 −18.2），可買性與最低手續費都不是牆，牆是滑價模型（rs 視窗 range 之半，55–60 bps ≈ 毛利）；P3 後參照維持 HD002，P5 forward 以實際成交價量測滑價是唯一能推翻這面牆的面。** 方法補記（不改 §3–§6）：(a) HD009 的模型側對照臂繼承 HD002（模型逐 bit 相同，只重跑 pseudo 模型一次）；(b) 出場窗變體的 a_layer 欄 = 參照模型直接評在新腿，可分辨「資訊不在」與「需重訓」；(c) 滑價進 label 的變體只換 label、面板仍以 R − c 計，帶滑價線另列，不事後加「滑價後 Sharpe」欄；(d) MI 階 1 門檻在 HD011 fold 1 刀口（mi_lb ≈ 0）使旗標為 0，判讀以 rank-IC vs junk 為主（同 P1 補記）；(e) LightGBM 變體含 junk 20 × 4 折約 3 小時/trial（6 核），HD009 重評 13 分鐘。估時累計 P3 ≈ 6.5 小時。詳見 reports/hd_009–011.md、hd_p3_audit_tables.md。

- **2026-09-19/21 P4（HD012–HD015，當沖腿；HD016/017 未跑）**：`tools/tw_handbook_dl/run_p4.py`（train / seq / reeval / audit / gate 模式）、`train_seq.Rows(cache_tau="13:00")` 截 13:00 序列快取至 τ 已知的 6 / 12 bin、`anchor_w4 --legs intra1000`（W4 配方在 `intraday_1000` 腿重跑 = HD013 錨，TSV 列 `HD000-intra1000`：net@43.5 −89.8 / IC −0.151；scores pkl 改為合併寫入）、`legs`/`panel` 加 `intraday_*_c09` 腿（未用）。讀數（TEST 面四折中位，全部 valid 面板）：**HD012** τ=09:30 A 66 欄 × cls43.5 → rank-IC **−0.121**（IR −0.65；seeds −0.122/−0.121/−0.121）< junk p95 +0.006、net@43.5 **−64.6**（Q1 −73.1）輸隨機 K p95 −53.7 / 同 f 棄權 p95 −48.6 / roll −48.6、帶滑價 −107.7、vol20 rank 0.817、pseudo 同號 −76.5 → GateFail；**HD013** τ=10:00 A 68 欄 → IC **−0.109**、net **−71.8**（Q1 −76.1）、帶滑價 −112.1、pseudo −43.2 → GateFail；**P4 gate FAIL**（兩 τ 皆反向、`run_p4 --gate` rc=1，鏈於 HD014 前 STOP）。使用者裁決：仍跑 B 層 HD014/HD015 只判路徑增量、跳過 HD016/017。**HD014** τ=09:30 Transformer 6 bin ⊕ A → IC −0.140 / net −78.8 / top-5 −82.0（vs A −0.121 / −64.6 / −72.5）；**HD015** τ=10:00 12 bin → IC −0.131 / net −69.5（seeds 離散 15.9）/ top-5 −86.2（vs −0.109 / −71.8 / −71.7）；兩者 junk（A + 同日置換序列）p95 IC −0.133 / −0.120 ≈ 主臂、去 B embedding 只動 +0.006 / +0.010、去 A 後 IC 不變（−0.093 / −0.115）→ 路徑增量 ≤ 0.01 IC 且往更負，**B 與 A 在日內腿為同一訊號的兩種表徵** → 兩者 Noise。**P4 結論（當沖腿）：W4 日內腿的反向排序（L-MIC03）在 HD002 配方（A 層 × 三分類 × θ 校準棄權）與 B 層序列編碼器上全部重現——分數對 P(net > +43.5) 是校準的（ECE 0.013、p̂ 0.45 箱實現 0.47–0.49）且 MI 過 null，但 p̂ 最高處 E[net] 最負（動作子集 gross = 池均值、勝率 0.33–0.37）：三分類「大贏」class 在當沖腿是離散度偵測器；同一組鏡像特徵（amp30 / us_prevnight / amp_tau）隔夜 +28.5、日內 −65～−79；τ 09:30 → 10:00 只讓反向縮 0.012、淨值不變；handbook 條件族 gain < 6%（6–12 bin 內多數狀態特徵未定義）。審計：最低手續費線（1/3/10 張）與可買性（池剔 0.5–0.8%、動作子集距漲停中位 29–38 tick）皆非牆；進場窗 rs 池層面 c03 27.1 / c04 22.5 bps（比隔夜 c01 低），動作子集 1.7–1.9 倍。當沖多方腿在本 campaign 的所有表徵層與 label 下無可做多的動作子集；隔夜腿參照仍為 HD002。** 預註冊對照：P-HD-04 兩項未命中且方向更差（勝率 0.33–0.36、net −65～−72）；P-HD-05 命中（B 未贏，且路徑增量 ≈ 0）；P-HD-06 第 10–13 次未命中（0.81–0.86）；P-HD-09 命中（MI 0.006–0.008）。**方法補記（不改 §3–§6）**：(a) 日內 cls43.5 的 LightGBM ES 幾乎不觸發（best_iter 599 / 358 / 334 / 470 與 600 / 591 / 591 / 594）：`class_weight="balanced"` 多分類在雜訊特徵上 val multi_logloss 仍單調下降（截距校正；以合成隨機特徵驗證 600 棵仍未停），主臂與 20 個 junk fit 都跑滿 600 棵 → 10.4 / 11.3 h/trial（隔夜 3.5 h）；使用者 2026-09-19 裁決照凍結協定不縮 junk；不影響 junk p95 的意義（+0.006 / +0.008，與 P1 同量級）；(b) 反向 A 層上階 2 的算術判準（B 贏 A = IC 更高）語意反轉，B 變體改讀「路徑增量的絕對值與方向」，junk（置換序列）臂與 drop_B / drop_A 拆解仍可歸因；(c) MI 階 1 旗標為「過」而 IC 反向：MI 不帶方向，階 1 以「junk p95 < 主臂 rank-IC」擋下（P1 補記 (a) 的補充）；(d) 名字層讀數（unseen−seen、Study B Δ）在四個當沖 trial 符號不一（−23.7～+37.8），動作子集 150–226 筆，不作結論；(e) 反向 IC ≈ +0.12 的「−分數」排序是新格子（當沖放空腿：借券、跌停不可賣、成本未建模），非預註冊、本 campaign 不跑，記 open thread（L-MIC03 同型）。估時累計 P4 ≈ 23.5 h（HD012 10.4、anchor 0.5、HD013 11.3、HD014 0.3、HD015 0.4）。詳見 reports/hd_012–015.md、hd_p4_audit_intraday_{0930,1000}_tables.md、hd_000_anchor_intra1000_tables.md。
- （2026-09-21）P4 合併後（`tw-daily` 54fdfc6）使用者裁決：**P5 live-forward 標記待執行、暫不執行**；campaign 歷史面到此為止（隔夜參照 HD002、forward 並列候選 HD011、當沖腿無候選），closure 待 forward 決定後才寫。

## 前向凍結裁決紀錄（HH-774，append-only）

> 只追加、不改寫。每筆寫明日期與 issue；本節 commit 早於第一筆重訓／復現讀數。

### F1 — E3a HD002／E3b HD011（LightGBM，cls38，A 層 79 欄）凍結設定（2026-10-13，HH-784）

**研究讀數（對帳目標）**：TEST 面四折 net@38（bps／筆，θ 棄權，`panel.evaluate`），取各 trial 的**回報 seed**（三 seeds 中位）：

| model | 出處 | 回報 seed | 逐折 net@38 | 中位／Q1 | 四折 best_iter（回報 seed） |
|---|---|---|---|---|---|
| `e3a_hd002` | `reports/hd_002.md` §1，`run_p1.py --trial HD002` | 2 | +24.8 / +41.7 / +22.7 / +32.3 | +28.5 / +24.8 | 94 / 43 / 89 / 76 |
| `e3b_hd011` | `reports/hd_011.md` §1，`run_p3.py --trial HD011` | 1 | +38.5 / +40.2 / +22.8 / +28.0 | +33.2 / +28.0 | 79 / 42 / 167 / 182 |

best_iter 取自分享上的 `tw_hd_HD002_scores.pkl`（`e92ceca5…`）／`tw_hd_HD011_scores.pkl`（`1d3182a9…`）的 `FoldScores.n_epoch`（研究當年的產物，不是重訓讀數）。
兩者只差 label：HD011 的三分類門檻套在 `R − slip − 38`（slip = W4 模型 0.5·(rs_c10 + rs_c01(t+1))），評估面板仍是 `R − 38`。

| 項 | 凍結值 | 理由 |
|---|---|---|
| 模型 | `LGBMClassifier(objective="multiclass", num_class=3, class_weight="balanced", **LGB_BASE)`，`n_estimators = n_trees` | `train_gbdt.py` 的 `LGB_BASE` 逐字（lr 0.05、num_leaves 31、max_depth 5、min_child_samples 200、subsample 0.8／freq 1、colsample 0.8、λ 1.0） |
| 樹數規則 | `n_trees` = 回報 seed 四折 best_iter 的中位，四捨五入（.5 進位）→ **HD002 83（82.5）、HD011 123** | 研究的 TEST 讀數＝inner-val early-stop 停點 → TRAIN 以同樹數重擬；前向沒有 inner-val 可停，取四折停點的中位（與 E1 F1 同規則） |
| seed | 回報 seed（HD002 2、HD011 1） | 對帳目標就是這個 seed 的讀數 |
| determinism | `deterministic=True`、`force_row_wise=True`、`n_jobs=4`，環境 `OMP_NUM_THREADS=4` | 研究為 `n_jobs=-1`（host-cuda 6 核）；凍結版必須逐位元可重現（S1 已測 `model.txt` 位元組可重現） |
| 函式庫 | lightgbm 4.7.0（`uv.lock` e95e6b5 起，研究 09-18／09-19 時即此版） | S1 pin |
| 前向訓練窗 | DEV 最後 **711** 天（＝研究 TRAIN 面長度），**剔除 DEV 最後一天 2024-12-31**（隔夜腿 label 用 t+1 的 vwap_c01＝2025-01-02，屬 DEV 之外）：`G.dev[-712:-1]` | 研究 TEST 讀數的模型就是在 711 天 TRAIN 上擬合的；不碰 DEV 之後的面 |
| 名字 hold-out | 照研究：sha1(sym) mod 5 == 0 的 20% 名字不進訓練 | 配方的一部分；改了就不是研究那個模型 |
| 重訓頻率 | none（單次凍結；前向期間模型固定，重訓另開 issue） | 研究沒有重訓協定 |
| 特徵碼 pin | `tw_hd_features_1300.pkl` `7beb57cf…` 的 `A` 鍵 79 欄（欄序照快取），由 `features_a.py`（`tools/tw_handbook_dl/`）產；不重算 | 研究讀的就是這份快取；重算會帶入 DB 現況 |
| 輸入 | `tw_hd_features_1300.pkl` `7beb57cf…`、`tw_tristate_pools.pkl` `0a32d57b…`、`tw_tristate_panels.pkl` `fd2315a9…`（cp 面板，119 鍵、`CP_KEYS` 全在 → 不需 `tw_tristate_exec.pkl`）、`tw_min_close_panel.pkl` `a0f70b2e…`（可買性的前收） | 草稿 §11.3 sha；`load_all` 另讀的 `tw_strong_move_panels.pkl` 只供 `adj`（HD 路徑不用），不進快照 |

**對帳協定**：與研究 TEST 讀數同 fold、同成本檔（`leg.net(38)`）、同 θ 規則（inner-val isotonic → `theta_for_frequency(k_max)`）。
前向模型的訓練窗涵蓋四折 TEST 面（樣本內），所以對帳驗的是**配方**：每折以凍結配方在 inner-train 擬合 → inner-val 打分（定 θ）、在 TRAIN 擬合 → TEST 打分，
跑 `panel.evaluate`；讀回的前向模型只驗參數與樹數（同 E1）。Study B 名單（`tw_xsec_backfill_symbols_batch1.json`）不進快照，只影響 `studyb_delta` 欄，對 net@38 無影響。

**對帳容差（net@38，bps／筆）**：逐折 |差| ≤ **15**、|中位差| ≤ **6**、|Q1 差| ≤ **6**；三項全過＝可用。
依據：研究三 seeds 中位的離散 0.9（HD002）／3.2（HD011）；研究 fixed-epoch 200 棵（不 ES）臂 +29.1（HD002，差 +0.6）／+23.9（HD011，差 −9.3）——
樹數本身就能移動 ~9 bps，6 bps 約為研究中位的 20%（與 E1 的 10／49.6 同比例），且 HD002 中位若掉 6 仍高於 roll null p95（+19.6）。

**儀器復現（先於對帳，判準一併凍結）**：
1. 研究分數重評：分享上的 scores pkl（回報 seed）餵進現行 `panel.evaluate` → 逐折 net@38 與報告 |差| ≤ 0.05（報告取一位小數）。驗腿、池、成本與評估碼。
2. 當年配方逐字重訓：`train_gbdt.fit`（early-stop 50、`n_jobs` 固定 6 模擬 host-cuda）、回報 seed → 四折 best_iter 與 pkl 相同、逐折 net@38 |差| ≤ 1.0。跨機器（x86 → arm64）浮點可能有差；不過就如實記錄，**不影響 F1 已定的 n_trees**（規則取研究當年的停點）。

### F2 — E3a／E3b 儀器復現結果與代入值（2026-10-13，HH-784；凍結重訓前）

`forward_freeze_e3.py reproduce`（host-mac-a arm64，快照 `data/forward_freeze/e3{a_hd002,b_hd011}`，`data_manifest_hash 1d6d0c59…`）：

| model | 折 | 報告 | pkl 重評 | 當年配方逐字重訓 | best_iter pkl／重訓 | TEST 分數 max\|Δ\| |
|---|---|---:|---:|---:|---|---:|
| e3a_hd002 | 1 / 2 / 3 / 4 | +24.8 / +41.7 / +22.7 / +32.3 | +24.777 / +41.695 / +22.673 / +32.298 | 同左（逐位元） | 94/94、43/43、89/89、76/76 | 1.1e-16 |
| e3b_hd011 | 1 / 2 / 3 / 4 | +38.5 / +40.2 / +22.8 / +28.0 | +38.469 / +40.154 / +22.837 / +28.000 | 同左（逐位元） | 79/79、42/42、167/167、182/182 | 1.1e-16 |

- 復現 1、2 **皆 PASS**：快照輸入＋現行碼＋lightgbm 4.7.0 在 arm64、6 執行緒下逐位元重現 host-cuda 當年的 TEST 分數；跨機器沒有浮點差。
- 代入值與 F1 一致，不改：**HD002 `n_trees` 83、seed 2；HD011 `n_trees` 123、seed 1**；前向訓練窗 `2022-01-24 → 2024-12-30`（711 天）。
- 對帳表的「研究讀數」欄用報告一位小數值（F1 表），pkl 重評值供參。
