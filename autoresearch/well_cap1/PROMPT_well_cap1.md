延續 RLHF_Quant autoresearch 研究（branch: autoresearch；上一輪 well_session1 結案，時段軸三尺度全關 L-WS1-01）。回答與文件用繁體中文，git message 用英文。

先讀：`autoresearch/_common.md` §★ 與 §0；`baseline.md` ⚠️ 與 §C 的 **L-WS1-01 / L-S5-01~03 / L-S6B-01~02 / L-S2-04~05 / L-S4-04 / L-AS01 / L-UG01 / L-WG6-01 / L-WG7-01 / L-WG12-01 / L-MG01 / L-TM01**；`well_session1/closure.md` 與 `reports/ws1_p{1,2,5}_*.md`；`btcusdt_1min_mcts_oracle/PROMPT_stage6_ta_demo.md` **§4 G3 節**（判準凍結原文）與 `PROMPT_stage6b.md` **§9 全節**；`reports/stage6b_g3.md`、`reports/stage5_g3.md`；`btcusdt_1min_l2_exec/closure.md`（R-L201 maker fill）；memory `feedback_no_parallel_training` / `feedback_training_monitor_cadence` / `feedback_frozen_test_discipline` / `feedback_leverage_off_limits` / `feedback_icmi_balanced_method` / `feedback_short_training_pitfall`。

## 本輪定位（用戶裁決 2026-09-09，三項）

well_session1 P5 留下三個待裁決項，用戶全數裁決如下，本輪一次執行：

1. **R-WS1-01 標記為 live 監測類別記錄件，但不進入 live 監測**（純文件動作，見 Track R）。
2. **同意注入軸重開**——補 well_session1 P2 量到的唯一密度洞格點（Track I）。
3. **同意開 sizing 井**——但問的是**容量/成本座標**，不是已封死的 alpha sizing（Track S）。

用 `/worktree` 開 campaign。新井目錄 `autoresearch/well_cap1/`、工具 `tools/well_gen/wz1_*.py`（import `ws1_common` / `wf1_run` / `wg7_common`）；Track I 的產出寫回 `autoresearch/btcusdt_1min_mcts_oracle/`（沿該 campaign 既有結構）。執行前檢查無其他 `tools/well_gen` 或 `main.py` 程序在跑。

---

## 上一輪已確立、本輪視為既有事實（不需重新推導）

1. **密度洞是格點洞不是結構洞**（ws1 P2，標籤重算對 `stage6b_label_stats.tsv` **1152/1152 逐 bit** PASS）：demo `he` d1W60 的 n 由 {2,3,5} 外推至 {8,12,16,20} 後，**n=8 的 4-fold 平均 valid 密度 = 867.8 / 940.0 / 980.2 段/fold（κ=30/40/50）**，是整個 (n, Δ, W) 網格中**唯一**落入 [510, 1200] 帶者；n=12 掉到 457–505、n=5 是 1381–1622。good% 隨 n 單調升（n=8：81.2 / 87.9 / 91.7 %），bad① 恆 0（S5 構造保證 gross ≥ B），bad② MAE>κR 是唯一失敗模式且單調降（18.8 → 8.3 %），bad③ he 段長恆 = W 不 bind。
2. **6b G3 已跑過的 demo 錨臂就是同一 cell 的 n=3**：`s6b_demo_he_d1W60_n3_c40`，密度 **1897.5**（與 ws1 P2 重算一致），F3 s42 3M：best valid net −406.0 / train −32.7 / final −586.6、**EARLY_STOP 72/75 破產迴路**、gate 0/75。→ 本輪的 Track I 相對它是**單變因 n: 3 → 8**。
3. **密度單調律的實測點**（L-S5-03 + 6b G3）：510 段 → −29（觸零）／1058 → −58／**1898 → −406（破產）**／2796 → −210（全破產）。n=8 的 868–980 段落在 510 與 1058 之間。
4. **容量座標的陡峭度**（ws1 P1，Vision bookDepth 小時化 U9 × 2023-01-01→2024-12-11、151,302 列，存於 `Datas/external/ws1/c5_bookdepth_1h.parquet`）：$1M clip 的簿深隱含衝擊成本逐幣中位 = BTC 0.47 / ETH 1.03 / SOL 8.70 / BNB 10.26 / XRP 10.62 / DOGE 13.00 / ADA 23.06 / AVAX 31.82 / TRX 34.20 bps ＝ **73×**；同一幣跨 24 小時只差 0.07–2.18 bps。**容量瓶頸在標的，不在小時。**
5. **W1 逐幣 Sharpe（ws1 P4，全 dev、overlay+agree、不含 meta-keep）**：AVAX 1.70 / SOL 1.50 / DOGE 1.37 / ETH 1.26 / ADA 1.12 / BTC 1.09 / BNB 0.94 / TRX 0.54 / XRP 0.47。
   **本輪規劃時已實算（供 Track S 預測用，非新讀數）**：4h dollar volume 中位（2023-01→2024-12，USD M）BTC 242.3 / ETH 113.8 / SOL 47.2 / XRP 25.8 / BNB 20.9 / DOGE 12.7 / AVAX 6.9 / ADA 5.8 / TRX 4.5；
   **Spearman(DV, W1 Sharpe) = +0.05 ≈ 0**（流動性與 Sharpe **無關**，不是「反向」）；
   流動性加權權重：α=1 → BTC 50.5 % / ETH 23.7 %（top-2 **74.2 %**）、α=0.5 → BTC 29.1 % / ETH 19.9 %（top-2 **49.1 %**），對照 EW top-2 = 22.2 %。
   → LW 的 alpha 面損益**不是來自排序錯配（ρ≈0），而是來自集中度**：把 9 幣壓成 2 幣會經由相關性通道掉 Sharpe。這是 Track S 全部預測的來源。
6. **儀器界限（ws1 P1 已寫死，本輪沿用不重推）**：bookDepth 是 ±1/2/3/4/5 % 的**累積名目**、**無 top-of-book** → 報價半價差不可觀測；可觀測的只有「給定 clip 的簿深隱含衝擊」（`ws1_common.slip_bps`，分段線性書、密度均勻假設 ⇒ **上界**）與「近盤口集中度 N1/N5」。W1 是 maker 配方（2 bps/leg），簿深讀數界定的是 **taker 退路成本與排隊競爭指標**。
7. **兩個時鐘分屬不同機制**（ws1 P1 R5 + P3 supp）：簿深 profile 跟著**美國本地時鐘**（DST 檢定 UTC lag −1 / NY lag 0、季節匹配 placebo 全 0）＝造市商作息；24 h 窗極值時鐘**釘死 UTC**。時段軸本身已收口，本輪**不得**再開時段宣稱。
8. **已封死、不得重開的 sizing 軸**：以 vol / 報酬預測調整曝險以求 alpha——OQ-34 降曝險三軸（根因 A，DA=0.50）、L-AS01（TW 執行域 cost/gain 5–32×）、L-WG7-01（vs5 vol 狀態於 W1 sizing ≤ null）、`trade.leverage` 用戶鎖定不可調。**Track S 不碰這些**：它問的是「在真實衝擊下 W1 的容量曲線」，零 alpha 宣稱。

---

## Track R（項目 1）— R-WS1-01 標記，不進入 live　✅ **已於 2026-09-09 完成（commit cc61fac）**

純文件動作，**不寫任何程式、不改任何配方**。**已完成，P0 只需確認三處文字一致、不要重做**：

- `autoresearch/baseline.md` §C 的 **L-WS1-01** 行內，把 R-WS1-01 的描述改為：
  「升格記錄件 **R-WS1-01**（live 監測類別：per-symbol taker 退路成本 @ 目標 clip）——**用戶 2026-09-09 裁決：標記但不進入 live 監測**（不新增監測欄、不改配方、不改倉位）；用途 = 未來容量規劃時的既有量測入口，資料在 `well_session1/reports/ws1_p1_per_symbol.tsv`」。
- `autoresearch/well_session1/closure.md` 的 P5 裁決段同步一句。
- MEMORY `project_well_session1_exec_density.md` 對應句同步（一句話，不擴寫）。

---

## Track I（項目 2）— 注入軸重開：密度洞補格

**這是 `PROMPT_stage6b.md` §9.5「後續放寬條件增臂」條款的行使**，該條款要求「須新 addendum 預註冊排序鍵後執行」。因此：

**I0-a 預註冊 addendum（任何訓練前 commit）**：寫 `autoresearch/btcusdt_1min_mcts_oracle/PROMPT_stage6b_g3b_density.md`（§10），內容 = 下面的臂集/判準/預測，並逐字引用（不複製）S6 spec §4 G3 與 6b §9.2 的凍結判準。kill 判準一經寫定不得因讀數回改。

**I0-b 標籤物化 + 對帳**：
- `s5_costmult_labels.py` 與 `s6b_labels.py` 加 **CLI `--n-list`**（預設值不動、既有 cache 不覆蓋）；輸出寫到**新檔名** `Datas/s5_labels_ext_{fold}_{split}_d1.parquet` / `Datas/s6b_labels_ext_{fold}_{split}_d1.parquet`。
- **硬性對帳 gate**：新檔中 n ∈ {2,3,5} 的重疊欄位必須與既有 `Datas/s5_labels_*` / `Datas/s6b_labels_*` **逐 bit 相同**，且 n∈{2,3,5}×κ{30,40,50} 的統計列與 `reports/stage6b_label_stats.tsv` 逐 bit 相同（ws1 P2 已證此數學路徑成立，本輪只驗新 CLI 路徑）。**不過 → 停工修復，不得訓練。**
- `s6b_make_demo.py` 加 `--labels-path` override；物化 `Datas/s6b_demo_F3_demo_he_n8_c40_d1.parquet`（映射沿 §9.3 逐字：3→0 collapse、bc_weight 公式、cover>0.99、類分佈 assert）。
- **構造 assert**（§2 凍結）：每 ±1 段重驗 R ≥ B−1e-9、MAE ≤ κR+1e-12、len ≥ L_min=9。

**I1 訓練（單臂、單變因）**：
- 臂 = **`demo_he_n8_c40`**（密度 940.0）。相對 6b G3 已跑的 `demo_he_n3_c40`（密度 1897.5）**唯一改動 = n: 3 → 8**。
- F3、seed 42、3M steps、配方凍結 `configs/btcusdt_1min_s5.yaml`（λ_BC 1.0→0.1@1.5M 恆值），沿 `s6b_run_g3.sh`；**複製為 `s6b_run_g3b.sh`** 只改預設臂與輸出 TSV（`stage6b_g3b_results.tsv` / `stage6b_g3b_agreement.tsv`），不改訓練參數。
- **禁止並行訓練**（同時只跑一個 `main.py`）；背景執行、**每 30 分鐘自行監控不請示**。單臂沿 S5/6b 前例需數小時至一日。
- **訓練期間可並行跑 Track S 的零訓練分析**（S 軌不啟動任何 `main.py`），以縮短總時程。

**I2 判準（凍結，沿 6b §9.2「絕對量重述」紀律）**：
- demo 錨臂無規則 base 分母 → **經濟裁決一律絕對量**：pooled valid `net > 0` 且超 circular-shift null p95 且 **train 段重放為正**（L-S2-04 (c)）。
- 配套：ckpt 帶（18 顆/3M）argmax 掃描與鄰點穩定（L-S2-04 (b)）、集中度 <50%、demo 一致率三點（mid 0.82M / tail 1.47M / final）、**EARLY_STOP 計數**（破產迴路指標，本輪主要可證偽點）、§9.4 退火段 vs 弱錨段相位讀數。
- **過 gate → 立即 STOP 回報**（不自行擴臂）：這會使「S5/6b 全部 NoGo」需要重新定性，擴臂（n=12、κ=50、F4、seed 複製）須用戶裁決。

**Track I 預登記預測（凍結）**：
- **P-I-1**：克隆率 ≥ 90 %（S4/S5/6b 四度前例）——「教得會」不是問題。
- **P-I-2（主要可證偽點）**：**破產迴路消失**，EARLY_STOP ≤ 5/75（對照 n=3 的 72/75）——密度單調律預測 868–980 段不進破產帶。
- **P-I-3**：pooled valid best net 落在 **−25 ～ −100 /day**（L-S5-03 密度線性內插 (510,−29)–(1058,−58) 給 −45 ～ −52，外加 ±2× 帶寬）；**顯著優於 n=3 的 −406**。
- **P-I-4**：econ gate 仍**不過**（net ≤ 0）——「填洞可避開破產迴路、不可翻正」。
- **P-I-5**：弱錨段（ck>1.5M）不優於退火段（ck≤1.474M），沿 P-6bG3-4。
- **若 P-I-4 被推翻**（net>0 且過三件套）→ 密度洞假說成立，S5/6b 注入軸 NoGo 需重定性；STOP 回報。

**Track I 紅線**：`test_start_date = 2022-01-01` 凍結不讀（F3 valid 止於 2021-07-01，全程在凍結窗前）；教材紅線（`future_gate=true` 不入執行路徑、B 非可執行報酬宣稱）；demo 臂 future-defined 進場 → 通道 B 命題不適用。

---

## Track S（項目 3）— 容量/流動性 sizing 井（`well_cap1`）

**立項論證（P-RL-10 / P-METHO-01）**：本井**不是**重開已封死的 alpha sizing（事實 8）。它問一個從未量測過的工程問題——

> 在真實衝擊下，W1 的**容量曲線**長什麼樣？把資金按「流動性」而非「等權」分配，是否把容量前緣往外推？

零 alpha 宣稱、零訓練起步；只有過 gate 才談 RL（S3）。

**S0 審計**：
- (a) **全 dev 流動性代理**：4h dollar volume `DV = Volume × Close`（`Datas/universal/{SYM}_4hour.npy` 第 5 欄，`Volume` 為幣本位；U9 起點 BTC/ETH 2017-08 → AVAX 2020-09，vol_nan=0），只用 backward rolling（PIT，禁用未來 DV）。
  **⚠ 陷阱**：這批 4h npy 延伸到 **2026-06-11**，跨過 frozen 邊界 → 載入後**第一件事**就是切到 `SEG_DEV_END = 2024-12-11`，並在報告寫明已切（frozen 紀律）。
- (b) **代理驗證**（bookDepth 重疊窗 2023-01-01 → 2024-12-11）：per (sym, 4h bar) 的 `log DV` vs `log N1`（±1 % 累積名目）Spearman ρ，pooled 與 within-symbol 雙口徑；再算「以 DV 排的標的順序」vs「以 N1 排的順序」Kendall τ。
  **預註冊 gate**：`within-symbol ρ ≥ 0.5` **且** `cross-symbol rank τ ≥ 0.7` → 代理可用於全 dev 外推；否則 **S1/S2 只在 2023-01+ 做**，並在報告頭明寫樣本限制（≈1.9 個 W1 fold，wc1 FOLD_CUTS = 2021-01-01 / 2022-04-26 / 2023-08-19、SEG_DEV_END 2024-12-11）。
- (c) W1 段表 turnover 與 `ws1_common.slip_bps` 的接線 assert；1-min / 4h / 小時三個 grid 的對齊統計。

**S1 容量曲線（零訓練，主軸）**：
- AUM ∈ {0.1, 0.3, 1, 3, 10, 30, 100} M USD。W1（overlay+agree、maker 2 bps/leg）每段 turnover × 該幣權重 × AUM = 名目 clip → 以簿深（重疊窗）或代理映射（全 dev）計 impact bps → **net-of-impact 年化與 Sharpe vs AUM 曲線**。
- 三種配置：**EW**（等權，現行 W1）／**LW**（w_i ∝ DV_i^α，α ∈ {0.5, 1}，PIT trailing 中位）／**CAP**（每幣 clip 上限 = 該幣 N1 的 q %，q ∈ {1, 5, 20}，超出部分不交易、剩餘資金留現金）。
- **主讀數 = 容量前緣** `AUM*` ：使 net Sharpe 掉到「同配置在 AUM→0 極限」之 50 % 的 AUM。**gate：`AUM*(LW 或 CAP) / AUM*(EW) ≥ 1.5`**。
- **⚠ 硬性要求（本井最容易自欺之處）**：任何 ΔSharpe 必須拆成
  `ΔSharpe = Δ(alpha mix) + Δ(cost)`——用**零成本世界**重跑同一組權重得 `Δ(alpha mix)`，差額才是成本增益。只報總量者退回。
- **null**：(i) **size-matched random weights**（保持權重集合的分佈、隨機指派到標的，沿 L-UG01「L1 比較必配 size-matched random」）；(ii) **shuffled-DV**（DV 面板在標的維度置換）。各 200 次，報 p50/p95。

**S2 簿深條件化 universe（零訓練）**：
- 每個決策時刻，若該幣 trailing 流動性分位 < θ（θ ∈ {0.1, 0.2, 0.33}，**PIT trailing-90d 校準**，沿 L-WC1-01 (ii)「固定 θ 跨 regime 失效 1.5–3.5×」）→ 該段權重 0，資金按剩餘幣重分配。
- **null**：size-matched random exclusion（每期隨機剔除同樣數量的幣）200 次；PIT 池紀律沿 L-WG6-01。
- **gate**：net Sharpe Δ ≥ **+0.10** 且 ≥ null p95 且 ≥ **2/3 folds 同號**；同樣須拆 alpha mix / cost。

**S3（只在 S1 或 S2 過 gate 才開，否則井收口）**：把已校準的「每幣成本曲線 + W1 訊號」餵給 RL，RL 只做 sizing / 資金配置（北極星「RL 要給有解的問題」）。**未過 gate 不開**，並於 closure 明寫「容量座標於 W1 × U9 收口」。

**Track S 預登記預測（凍結）**：
- **P-C-1**：代理驗證雙 gate 皆過（DV 與簿深同源）→ 全 dev 外推成立。**揭露**：cross-symbol Kendall τ(DV, N1) 已於本輪規劃時抽查 = **0.889**（≥ 0.7），故 P-C-1 的 cross-symbol 半邊**不算預測**；真正未知的是 **within-symbol ρ**（時間維度上 DV 是否追得動簿深），S0 只在那一半上有可證偽性。
- **P-C-2**：AUM ≤ 1 M 時三種配置無差異（impact ≪ maker 2 bps/leg）；差異只在 ≥ 10 M 浮現。
- **P-C-3（來自事實 5，主要可證偽點）**：**LW 的 `Δ(alpha mix) < 0`，且機制是集中度而非排序錯配**——Spearman(DV, Sharpe) = +0.05 ≈ 0，所以損失不來自「把錢挪給爛幣」，而來自 top-2 權重由 22.2 % 衝到 49.1 %（α=0.5）／74.2 %（α=1），經相關性通道掉 Sharpe；`Δ(cost) > 0`。淨效果在低 AUM 為負、高 AUM 轉正，交叉點 **AUM ≈ 10 M**；且 **α=0.5 全面優於 α=1**（同樣拿到成本增益、少付集中度代價）。
- **P-C-4**：**CAP 優於 LW**（只在 binding 時才動權重、不無謂犧牲 alpha mix）→ CAP 是三者中 `AUM*` 最遠者。
- **P-C-5**：S2 動態剔除 **≤ null**（L-UG01「池篩選＝非槓桿」在 crypto 的複現）。
- **P-C-6**：全井不出水（S3 不開）。

**Track S 紅線**：dev only（W1 段 ts + 24 h ≤ 2024-12-11、**frozen 窗不新讀**）；`trade.leverage` 不動；不得把任何流動性特徵當**方向**訊號（L-WG12-01 已測 C5 簿深兩特徵於 W1 段級方向 ≤ null——重測即違紀）；任何配置宣稱必附 size-matched random null 與 alpha/cost 拆解。

---

## Phase 與 STOP（執行順序）

| Phase | 內容 | STOP |
|---|---|---|
| **P0** | 確認 Track R 三處文字（已完成，不重做）＋ 兩軌共同審計（I0-b 標籤對帳、S0 代理驗證與接線 assert） | report → **STOP** |
| **P1** | Track I：I0-a addendum commit → I1 訓練啟動（背景、30 分監控） | 訓練啟動後**不 STOP**，直接進 P2（S 軌零訓練，不衝突） |
| **P2** | Track S：S1 容量曲線 | report → **STOP** |
| **P3** | Track S：S2 簿深條件化 universe | report → **STOP** |
| **P4** | Track I：I1 訓練完成 → I2 判準與歸因 | report → **STOP** |
| **P5** | 三軌裁決表：I 是否翻正 / S 是否過 gate 開 S3 / 是否關閉容量軸；R 標記確認 | report → **STOP** |

## 紀律

單變因；code flag-gated 預設關（新 CLI 不改既有預設、不覆蓋既有 cache）；commit 分 code / spec / report；每 Phase 寫 `autoresearch/well_cap1/reports/wc1x_*.md`（Track S）與 `btcusdt_1min_mcts_oracle/reports/stage6b_g3b_*.md`（Track I），更新 `well_cap1/research_tree.md` 與 `well_cap1/wc1x_results.tsv`（schema 依 `_common.md` §0.2）；**禁止並行訓練**；**短訓不可作 baseline**（3M 不壓縮）；frozen test 不新讀；標籤重算須對帳通過才可訓練；結案寫 `closure.md`（≤ 4 KB）＋ `baseline.md` 新增 **L-WC1X-01** 一行（Track S）與 Track I 的 §9.5 收口更新 ＋ MEMORY 索引一行；worktree 合併需用戶裁決。

> 命名注意：`wc1` 已被 `well_clock1` 佔用，本井工具/報告前綴一律用 **`wz1`**（工具 `tools/well_gen/wz1_*.py`）、TSV/報告用 **`wc1x`**，避免與 `well_clock1` 撞號（沿 `_common.md` 編號撞號陷阱紀律）。
