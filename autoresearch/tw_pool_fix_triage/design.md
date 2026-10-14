## TWD-DAT-005 設計（凍結）：31（+1）條台股 lesson 池修正（lock＋turnover）位移分流

- 假說卡：HH-834（HypothesisLead 產卡 HH-833，來源 HH-780 裁決 finding #1；TWD-DAT-002 closure §9 C-2）
- 批准：使用者 2026-10-14 02:12 UTC 改派 RLHF_Quant（＝批准），02:54 UTC 改 `todo`
- 實作：HH-834（母）＋ `--stage` 子 issue S1／S2／S3／S4（見 §7.1）；RLHF_Quant，host-mac-a；stage：exploratory（全部是已花面）
- parent：TWD-DAT-002（`tw_pool_exposure_calib`）、TWD-DAT-003（HH-790，`hh775_pool_fix_displacement`）、TWD-DAT-004（HH-830，`hh830_e1_seed_noise`）
- **本檔 commit 早於第一筆結果。** §0 是假說卡全文（照抄 HH-834 description，一字不改，含 §1–§6 與決策規則 D1–D3、K1–K5）；
  §7 是 RLHF_Quant 的操作化（把卡片字面轉成程式可判的式子），同樣在第一筆結果前凍結。
- 本卡**不宣稱任何 edge、沒有對手方**；不改任何 verdict、`lessons.yaml`、`hygiene_mask()`／`pool_mask` 預設（K4）。

---

### §0 假說卡全文（HH-834 description，照抄）

#### 假說卡

1. **動機**
   - H2（TWD-DAT-002）只量了 `≥5 元` 這一軸，位移 0.02 bps，已關。真正會咬人的兩項沒人量過它們合併起來的影響：
     - **lock**：`locked_at_1300` 的分母跨軌（tw_daily 還原價的 `raw_close(t−1)`），2019 年鎖漲停旗標有 95.1% 是假陽性（21,337 個旗標中有 20,284 個是假的，L-TWX10）。
     - **turnover**：`volume × raw_close` 走還原價軌，2019–22 年的池動了 3.1%～8.1%。Stage C4 已確認 raw 軌（`fixT`）才是對的方向。
   - HH-775／HH-790（TWD-DAT-003）只補了 E 組：
     - 零參數或沒有 refit 的讀數（E3／E5b）位移 ≤ 0.03 bps，池籍變動 < 0.6%。
     - E1 的 lock 單項是 −12.8，但單種子 refit 的雜訊下界有 ±16，兩者分不開。
     - inner-train 段沒有量。
   - 所以到現在仍然**不能宣稱「31 條 lesson 的池層曝險已清」**（TWD-DAT-002 closure §8）。
   - 這張卡攻擊的共同假設：「aprime／legacy 池是中性容器，修正池籍只會等比例稀釋讀數」。
     - 機制上不太可能成立。lock 修正放回池裡的，正是 13:00 時位在當日高點、漲幅在 +9.5% 附近的名字。
     - 動能、跳空這類 top-k 載體最想買的就是這批名字。
     - 所以修正很可能**集中在選股的尾端**，而不是均勻撒在池裡。
2. **目的**：影響三個決策。
   - (a) 31 條台股 lesson（L-TWX01–09、L-TSM01–16、L-BP01–06）加上後補的 L-TWX10，哪幾條可以寫「池修正已量、位移在裕度內」，哪幾條要附註，哪幾條要另開重測卡。
   - (b) C-5（把 `hygiene_mask()`／`pool_mask` 的預設改成修正池，屬 A 級 PR）值不值得做。只要有任何一條「翻」就值得；全部「穩」或「不可分離」就不急。
   - (c) 本卡**不改任何 verdict**。結果交 ResearchReviewer 裁決。
3. **機制與對手方**：無對手方，理由同 H2，這是地基問題。
   - 為什麼值得量：32 條 lesson 共用同一個池定義。被修正的兩項都在 2019–22 年最重（還原缺口 17% → 0%），而這段剛好是 DEV／inner-val 的主體。
   - 為什麼一直沒被量：H2 選錯了軸（L-DAT02），HH-775 只量了 E 組，ML 臂又卡在雜訊底（HH-830）。
4. **變動**：相對 parent（各 lesson 原 campaign 的已發表配方）只換**池**。
   - 舊池：`pool_mask(fixes=())`。
   - 修正池：`pool_mask(fixes=POOL_FIXES)`，也就是 `turnover_raw`＋`floor_raw_prev`＋`lock_same_track`。
   - 零參數讀數另外逐項各跑一次（三項）。
   - legacy 池沒有 lock 項（`lock_same_track` 只適用於 aprime），只換其餘兩項。
   - 不變：label、特徵、超參數、折定義、成本（@58.5／@38 依原 lesson）、輸入 pin（`tw_daily` 的 `end=2026-09-04`，exec 快取的 sha 與 HH-790 相同）。

#### 分流（三段，順序固定）

**S1 普查與登錄（零計算 Δ，先 commit）**
- 每條 lesson 登錄四件事：
  - 決定性讀數：claim 依賴的那個數字或比較。
  - 評估面：inner-train／inner-val／DEV／FROZEN 與年份。
  - 讀數性質：T0／T1／T2，見下表。
  - **裕度 m**：讀數到 claim 所依賴的門檻、比較對象或號誌的距離，用讀數自己的單位。
    - 例 1：L-TSM04 是 mom20 +15.3 對 LightGBM +12.5，所以 m = 2.8 pp/yr。
    - 例 2：L-TSM05 是「24/24 格」，m 用格數計；若 claim 依賴的是「多數格」，m = 24 − 12 = 12 格（示意，實際由 S1 登錄）。
    - claim 只有定性說法、沒有數字比較的，m 寫「號誌」：只看 Δ 會不會讓號誌翻面。
- 每個 T1／T2 讀數的評估面，量舊池與修正池的**池籍對稱差**（÷ 舊池 sym-days），並滿足以下要求：
  - 分 full 與三個單項，分年報。
  - **ML 臂的 inner-train 段一定要量**（HH-790 漏了這段）。
  - 方法比照 `hh775_pool_fix_displacement/tools/e1_aprime_displacement.py` 的 `pool_change`。
- k 小的載體另外量**選股籍變動**：(日, 入選名字) 對稱差 ÷ 舊入選數。
- 登錄表（含 m）**在計算任何修正池讀數之前 commit**，design.md 記下該 commit 的 hash。m 事後不准改。

**S2 零參數（T1）**：舊池逐位重現後，直接重算 full 與三個單項的 Δ。結果是決定性的，不需要種子。

**S3 ML refit（T2）**：沿用 HH-830 的雜訊底方法。
- 20 個種子（`random_state` 0–19），舊池和 full 兩臂，配對 Δ_s。
- 先跑決定性檢查：seed 0 與 seed 1 的 `predict_proba` 最大差。如果是 0，就照 T1 處理。
- 單項拆解只對「可分離」的 lesson 做。

#### 預分流表（HypothesisLead 依 claim 文字的先驗分類，S1 普查負責確認或改判）

| 性質 | lesson | 處置 |
|---|---|---|
| **T0 池無關** | L-TWX08（0050 基準腿依構造不遮罩）、L-TWX09（程序性）、L-TWX10（本身就是 lock bug 的撤回，同軌讀數在 TWD-LBL-005）、L-TSM07、L-TSM08、L-TSM16（方法）、L-TSM12（逐 symbol 軌比值）、L-BP04、L-BP05（`tw_daily.bars` 對交易所的資料事實） | 不重算。普查要確認讀數的程式路徑不經過 `pool_mask`／`hygiene_mask`；有經過就改判 T1 |
| **T1 零參數** | L-TWX01、L-TWX02、L-TWX03、L-TWX04、L-TSM04（mom20 腿）、L-TSM05、L-TSM06、L-TSM09、L-TSM10、L-TSM11、L-TSM13、L-TSM14、L-TSM15、L-BP01、L-BP02、L-BP03、L-BP06 | S2 |
| **T2 ML refit** | L-TWX05、L-TWX06、L-TWX07（HGB，`random_state=0`＋早停）；L-TSM01、L-TSM02、L-TSM03、L-TSM04（LightGBM 腿；`subsample=0.8`、`colsample_bytree=0.8`，帶種子雜訊） | S3。L-TWX06 的 lock 單項 HH-790 已量過一次（same 臂 1.16×，單種子），本卡補 full 與種子分布 |

#### 優先序（H2 卡 §5：k 小 > 分位數 > null 貼線；同一層內，評估面在 2019–22 的先跑）

1. **k 小**：L-TWX03（k=1）、L-TSM10、L-TSM11（跳空／動能 top-10，日內腿）、L-BP01、L-BP06（k=10）、L-TSM04、L-TSM05（mom20 top-k）、L-TSM01–03（precision@10）
2. **分位數**：L-TSM06（mom60×breadth Q1–Q5）、L-TWX01
3. **null 貼線**：L-TSM03（1/4 折過 roll null）、L-TSM14、L-TSM15（1/4 子窗）
4. **池平均或 FROZEN 面**（預期最穩，最後跑）：L-TSM09、L-TWX02、L-TWX04、L-BP02、L-BP03、L-TSM13（FROZEN 2025–26）

5. **凍結預測**

   | # | 量什麼 | 成立時讀數（預測） | 不成立時讀數 |
   |---|---|---|---|
   | P1 | 池籍對稱差（full，aprime 面） | 2019–22 各年 3%～10%；FROZEN（2025-01..2026-08）≤ 1% | 2019 < 2%：修法很可能沒接上，見 K3；FROZEN > 2%：還有未知的第三軌 |
   | P2 | k 小載體的選股籍變動 ÷ 同面池籍對稱差 | **≥ 2×**（修正集中在尾端，至少 L-TSM10 或 L-TSM11 其中一條成立） | ≤ 1×：修正均勻撒在池裡，「中性容器」假設在選股層成立 |
   | P3 | T1 的分級（判準見 D1） | **0 條「翻」**；「動搖」≤ 3 條，集中在 2019–22 的 k 小或分位數讀數；FROZEN 讀數（L-TSM13，以及 L-TSM14／15 的 FROZEN 腿）全部「穩」 | 有 ≥ 1 條「翻」：觸發 D2 |
   | P4 | T2 | 全部「不可分離」（與 E1 同型） | 任一條「可分離」且翻號誌：觸發 D2 |
   | P5 | 整體 | 可以把結論寫成「31（+1）條已分流：x 穩／y 動搖／0 翻／z 不可分離」 | — |

   **先驗：60/40 偏向 P3 成立。** 依據是 HH-790 沒有 refit 的讀數位移 ≤ 0.03 bps。但那批讀數是 liq_2e7＋top-10 權重的隔夜面，沒有經過 lock 項；本卡的 k 小日內載體正好暴露在 lock 項下，所以先驗比 H2 的 65/35 保守。

   **決策規則（跑之前凍結；由 HypothesisLead 訂，RLHF_Quant 照抄進 design.md，不得改。不沿用 H2 的 2／5 bps 絕對門檻）**
   - **D1 分級**：T1 直接看 Δ；T2 看種子中位 Δ。
     - 「穩」：|Δ| < 0.25·m，且號誌不翻。
     - 「動搖」：0.25·m ≤ |Δ| < m，號誌不翻。處置是建議 Librarian 在該 lesson 加附註「池修正位移 Δ、m」，verdict 不動。
     - 「翻」：|Δ| ≥ m，或 claim 依賴的號誌、比較、門檻翻面。處置是提報 ResearchReviewer 並另開重測卡（走通道 B），C-5 隨之變成必要。
     - 「不可分離」（只適用於 T2）：「同號種子 ≥ 15/20（雙尾 p≈0.04）**且** |Δ 中位| ≥ 0.25·m」不成立。不論 Δ 多大都記為不可分離，不進入「翻」。
     - 「原讀數單種子不可讀」（只適用於 T2）：舊池的 σ_seed ≥ m。這不是池的問題，是 lesson 本身的讀數問題，另外列出交 ResearchReviewer，本卡不處置。
     - 「無法重現」：見 K1。不給 Δ，列入未結清單。
   - **D2 後果**：
     - 0 條「翻」：建議 ResearchReviewer 准許寫「池層曝險已分流」，並列出動搖、不可分離、無法重現的清單；C-5 降為選做。
     - ≥ 1 條「翻」：「池層已清」維持不可宣稱，C-5 升為必要。重測卡由 HypothesisLead 依本卡讀數另外產出。
   - **D3 前向**：不受本卡影響。前向一律凍結當年的池（HH-709 裁決點②），登錄一律用修正池（HH-800）。

6. **Kill 條件（草案，由 RLHF_Quant 在 design.md 落實）**
   - **K1 儀器**：每條 T1／T2 讀數都要先用舊池逐位重現已發表值，誤差在原報告的列印精度內，否則該條記為「無法重現」，不給 Δ。T1 裡有 ≥ 1/3 無法重現 → 全卡停止，回報儀器問題。
   - **K2 基準腿**：0050 腿的逐折數字一有變動就停（L-TWX08）。
   - **K3 反向陷阱**：aprime 2019 年的鎖漲停旗標數，舊池與修正池必須明顯不同（預期約 21k 對 1k，L-TWX10）。差不到 2 倍就表示 lock 修正沒接上，停。
   - **K4 範圍**：
     - 不改 `hygiene_mask()`／`pool_mask` 的預設，不改任何 verdict 或 `lessons.yaml`。
     - 不調超參數、不加格；只重讀已花的面，不碰 2026-09-03 之後的乾淨面。
     - m 登錄 commit 之後不得改；種子上限 20，看完結果不准再加種子。
   - **K5 預算**：T2 單次 fit 超過 5 分鐘時，S3 只跑優先序最高的 3 條，其餘記為「未測」並列入未結清單。不准為了跑完而縮小資料或改配方。

#### 建立於
- **L-DAT02**：量了一項不等於清了整個池。本卡把 bug (a) 剩下的兩個出口（turnover 與跨軌 lock）補上；第三個出口 `raw_return` 是 C-3，不在本卡範圍。
- **L-TWX02**、**L-TWX10**（`invalidated_by: 2b3e341`）：lock 跨軌，2019 年 95.1% 假陽性。
- **L-DAT01**：價格門檻冗餘。用來解釋為什麼 `floor_raw_prev` 預期最小（HH-790：inner-val 21 格）。
- 證據來源：TWD-DAT-002 closure §4.2／§4.3／§9、TWD-DAT-003（HH-790）、HH-800 與 HH-780 的裁決、HH-830 的雜訊底方法。

#### 評估（為什麼不是已關閉的格子）
- 不開新的 universe／family／label 格，只量既有讀數的地基。
- H2 關的是「價格門檻軸」。本卡量的是 H2 closure 明列「開了、待 C-2」的 turnover 軸，加上 H2 design 列為逐字不動的 lock 軸。兩者都不是 `grid_bounded`。
- 跟 HH-775 不重疊：HH-775 只量 E 組（E1／E3／E5），本卡量的是 32 條 lesson 自己的評估面。E 組的結論直接引用，不重跑。

#### 期望
- **若 P1～P4 成立**：「池層已清」第一次可以用分流形式宣稱。預期約 9 條 T0、14 條以上「穩」、≤ 3 條「動搖」、7 條「不可分離」。C-5 降為選做，台股研究線的地基問題結案。
- **若 P2 成立但 P3 不成立**（尾端集中，而且有 k 小讀數翻面）：會打開新軸 **「池修正 × 選股尾端」**。L-TSM10／11 的日內跳空結論、L-BP01 的縮池 null 都可能要重寫，C-5 成為前置。
- **順手的新軸**：S1 的「選股籍變動 ÷ 池籍對稱差」比值，可以當成以後任何池定義變更的便宜前哨。比值 ≤ 1× 的載體以後可以免量。

#### 可行性
- 資料都已經有，不需要新資料，也不需要 CUDA。
- 零參數工具大多已存在（`tools/tw_strong_move/g0_tail.py`／`g1_rules.py`／`g2_5_market_gate.py`／`g3_intraday_census.py`／`g4_frozen.py`、`tools/tw_board_pool/g1_chips.py`、`tools/tw_xsec/g1_baselines.py`）。
- 做法是在 campaign 目錄裡寫 wrapper，把 `fixes` 當參數傳入，**不改共用碼的預設值**。
- **最便宜的第一個測法（S1，約半天）**：
  - 只算池籍與選股籍對稱差，加上 m 登錄，不重算任何讀數。
  - 光這一步就能決定 P1／P2，並把 T0 正式排除。
  - 如果 P2 的比值 ≤ 1× 而且池籍 < 1%，S2 可以只跑優先序第 1 層。
- **建議切成 `--stage` 三段**（run 預算考量）：S1 普查與登錄 → S2 零參數 → S3 ML。
  - S1 和 S2 不依賴 HH-830。
  - **S3 要等 HH-830 的雜訊底方法定下來**（HH-780 裁決：本卡排在 HH-830 之後）。

#### 需求
- needs_cuda: **false** → 指派 `RLHF_Quant`（host-mac-a）
- ram_gb: 16（LightGBM 全池面板）
- datasets：
  - `Datas/tw_xsec_exec.pkl`（`9b6f5b19…`；`px_last` 照 HH-790 的做法由 exec frame 經 `attach_px_last` 取得，避開 `tw_min_close_panel.pkl` 的 share 權限問題 B-1）
  - `tw_daily.bars`（`end=2026-09-04`，經 `modules.input_pin`）
  - `Datas/us_daily.pkl`（pre-HH-670，`ebadd242…`，L-TWX06 用）
  - tw_board_pool 的籌碼快取（L-BP01／02／06）
- est_hours：
  - S1 約 4 小時
  - S2 約 6 小時（17 條，工具已存在，主要時間花在逐位重現）
  - S3 約 6 小時（7 條 × 20 種子 × 2 池；受 K5 上限保護）
  - T1 簡報約 2 小時
- stage: exploratory（全部是已花面）。結果交 ResearchReviewer，對照上面的凍結預測與 D1–D3 裁決。
- 排程：使用者批准後即可開 S1 與 S2；S3 宣告 `blocked_on: HH-830`。

#### 優先序
- 本批只有這一張。
- 它不擋前向登錄（HH-709 ②），排在 HH-830 之後（HH-780）。
- 但它是「31 條 lesson 池層已清」這句話唯一的取得路徑，也是 C-5 要不要做的前置。建議批准後用 `high` 開 S1（半天，零訓練）。

---

### §7 操作化（RLHF_Quant，第一筆結果前凍結）

#### 7.1 分段與交付（run 預算：每段一張 `--stage` 子 issue）

| stage | 子 issue | DoD（缺一不標 `done`） |
|---|---|---|
| 1 | S1 普查與登錄 | `registry.yaml`（32 條 × §7.2 欄位，含 m）**單獨一個 commit**，hash 追記於本檔 §8；`t0/s1_pool_change.json`（池籍對稱差，§7.3）、`t0/s1_select_change.json`（選股籍，§7.4）、`t0/s1_k3_lockflags.json`（K3）；P1／P2 讀數與 T0 正式排除寫進 `reports/s1_census.md` |
| 2 | S2 零參數（T1） | 每條 T1：舊池逐位重現（K1）→ full 與三單項 Δ → D1 分級；`t0/s2_<lesson>.json`；K1 ≥ 1/3 無法重現即全卡停 |
| 3 | S3 ML refit（T2） | 決定性檢查 → 20 種子 × {old, full} 配對 Δ_s → D1（含「不可分離」「原讀數單種子不可讀」）；`t0/s3_<lesson>_<arm>_s<NN>.json`；K5 |
| 4 | S4 報告 | T1 簡報（≤ 800 字）、T2 報告、三張標配圖、P1–P5 逐條對照、卡片 7–9 草案 |

S1、S2 不依賴 HH-830；S3 原訂 `blocked_on: HH-830`，HH-830 已於 2026-10-14 `done`（TWD-DAT-004 已歸檔，PR #78），雜訊底方法即該 campaign §5／§7 的
「20 種子配對 Δ_s、同號 ≥ 15/20 且 |Δ 中位| ≥ 門檻」，本卡門檻依 D1 換成 0.25·m。
S4 完成後母 issue 被 barrier 叫醒，標 `in_review` 並開 `[ResearchReviewer]`（`--parent HH-834 --stage 5`）。

#### 7.2 登錄表 `registry.yaml` 欄位（S1；commit 後 m 不得改，K4）

每條 lesson 一筆：`lesson`、`tier`（T0／T1／T2；S1 可改判先驗表，須寫 `retier_reason`）、`claim`（lessons.yaml 原文摘錄）、
`reading`（決定性讀數：數字或比較，含原報告出處 `file:line` 與列印精度）、`surface`（inner-train／inner-val／DEV／FROZEN＋年份範圍）、
`pool_def`（aprime／legacy／hygiene-only／none）、`code_path`（產生讀數的腳本與是否經過 `pool_mask`／`hygiene_mask`）、
`fixes_applicable`（POOL_FIXES 中該路徑實際讀到的項；不經過的項記 `n/a`）、`k`（選股數；非 top-k 記 null）、
`m`＋`m_unit`（或 `m: 號誌`＋`signal`：會翻面的那個比較／門檻的文字定義）、`priority`（卡片優先序層 1–4）。

- **T0 排除條件**：`code_path` 經靜態追蹤（grep 呼叫鏈）確認不經過 `pool_mask`／`hygiene_mask`／`locked_at_1300`；
  有經過就改判 T1（卡片 §「預分流表」）。
- **m 的計算**：m = |讀數 − claim 所依賴的門檻／比較對象|，單位同讀數；比較對象本身也受池影響的（例：L-TSM04 的 LightGBM 腿），
  m 仍以原發表值計，Δ 則對「比較差」計（Δ = (A_new − B_new) − (A_old − B_old)），號誌＝比較的符號。
- **多讀數的 claim**：取最靠近門檻（m 最小）的那一個為決定性讀數；其餘列在 `aux_readings` 只報不判。

#### 7.3 池籍對稱差（S1，P1）

比照 `hh775_pool_fix_displacement/tools/e1_aprime_displacement.py` 的 `pool_change`：
在評估面的每個 (日, symbol) 格上，`sym_diff = |M_old XOR M_new|`，`rate = sym_diff / |M_old|`（舊池 sym-days）。
分 `full`（該路徑適用的全部 fixes）與三個單項，分年（日曆年）與面（inner-train／inner-val／DEV／FROZEN）報。
ML 臂（T2）的 inner-train 段必量。FROZEN 面＝2025-01-01..2026-08-31。

#### 7.4 選股籍變動（S1，P2）

k 小載體（優先序第 1 層，k ≤ 10）：`sel = {(日, 入選 symbol)}`，`sel_rate = |sel_old Δ sel_new| / |sel_old|`；
比值 `R = sel_rate / rate(full, 同面)`。P2 成立＝L-TSM10 或 L-TSM11 至少一條 R ≥ 2。
T2 載體的選股籍要 refit 才有，S1 只報零參數載體；T2 的選股籍在 S3 以 seed 0 報（只報不判）。

#### 7.5 K 條件落實

- **K1 逐位重現**：舊池讀數與原報告值之差 ≤ 原報告列印精度的半個單位（例：印 +15.3 → |差| ≤ 0.05）；
  原報告無數字（只有號誌）→ 號誌與原報告相同即算重現。T1 中無法重現數 ≥ ⌈17/3⌉ = 6 條（以 S1 改判後的 T1 總數 n 計 ⌈n/3⌉）→ 全卡停。
- **K2 基準腿**：凡讀數含 0050 腿者，換池前後 0050 腿逐折數字逐位相等，否則停（0050 依構造不遮罩，變了即儀器錯）。
- **K3 反向陷阱**：aprime、2019 年，`locked_at_1300` 旗標數 old vs `lock_same_track`，比值 old/new ≥ 2（預期約 21,337 對 ~1k）；
  不到 2 倍 → 停（lock 修正沒接上），S2／S3 不開。
- **K4 範圍**：所有修正池讀數經 campaign 內 wrapper 傳 `fixes=`，`tools/`、`modules/` 共用碼的預設值不動（diff 檢查：本 PR 不得改 `tools/tw_xsec/common.py`）；
  不碰 2026-09-03 之後；種子 0–19 封頂。
- **K5 預算**：S3 先計時 seed 0 old 單次 fit；> 300 s → 只跑優先序最高的 3 條 T2，其餘記「未測」。

#### 7.6 D1 計算細節

- T1：Δ = 讀數(full) − 讀數(old)；三單項 Δ 只報不判（分級只看 full，卡片 D1）。
- T2：Δ_s = 讀數_s(full) − 讀數_s(old)，s = 0..19；「Δ」＝ median(Δ_s)；「同號」＝ sign(Δ_s) = sign(median) 的種子數（Δ_s = 0 不計入同號）；
  σ_seed ＝ std(讀數_s(old), ddof=1)；σ_seed ≥ m → 「原讀數單種子不可讀」另列。決定性檢查（seed 0 vs 1 的 `predict_proba` 最大差 = 0）成立 → 照 T1，只跑 seed 0。
- 號誌翻面：`signal` 定義的比較在 full 池下符號相反（或門檻判定相反）即「翻」，不論 |Δ| 與 m。
- `m: 號誌` 的條：只有「穩」或「翻」兩級（無法定義 0.25·m）。

### §8 S1 登錄 commit（S1 追記；此節以外不改）

- registry commit：`de3adad`（`registry.yaml` 單獨一個 commit，早於任何池籍／選股籍／修正池數字；K3 旗標計數為閘門、非 lesson 讀數）。S1 結果見 `reports/s1_census.md`（HH-896）

### §9 卡片 7：結果（S4 追記，結果後寫；§0／§7 不改）

- 32 條已分流：**T0 6／穩 14／動搖 1（L-BP02）／翻 2（L-TWX02、L-TSM06）／不可分離 6（L-TSM01–04、L-TWX06、07）／無法重現 3（L-TWX01、03、05）**。
  另列「原讀數單種子不可讀」3 條：L-TSM04、L-TSM01、L-TWX07（σ_seed ≥ m）。逐條見 `reports/t2_report.md` §4、`t0/s4_summary.json`。
- 池籍對稱差（full，aprime）：2019 14.8% → FROZEN 0.13%；ML 臂 inner-train 8.4–8.6%。K3 17.7×，K1／K2／K5 未觸發，K4 遵守。
- 凍結預測：P1 未命中（2019 超上界）、P2 未命中（R 最大 1.79）、**P3 未命中（2 條翻）**、P4 命中（6/6 可測）、P5 未命中。

### §10 卡片 8：裁決草案（交 ResearchReviewer；裁決權不在本 agent）

- **D1**：如 §9。L-BP02 建議 Librarian 加附註（Δ ＝ +0.0012、m ＝ 0.0043，verdict 不動）。
  兩條翻的性質不同：L-TWX02 是 |Δ| ＝ 5.8·m 的量級翻、號誌更強；L-TSM06 是 Spearman 未越 0.25·m、但五分位階梯子條件 3/4 → 2/4 翻面。
- **D2**：≥ 1 條翻 →「池層已清」維持不可宣稱，**C-5 升為必要**；重測卡由 HypothesisLead 依本卡讀數產出（通道 B）。
- **D3**：前向不受影響（凍結當年池；登錄用修正池）。

### §11 卡片 9：後果

- **關了的軸**：
  - 「池修正 × FROZEN 面」：池籍 0.13%，FROZEN 讀數全穩，不需再量。
  - 「floor_raw_prev 項」：所有讀數 ≈ 0（L-DAT01 再次確認）。
  - 「池修正 × ML refit 讀數」：6 條全部不可分離，與 TWD-DAT-004 同型；在 20 種子上限下不可再追（K4）。
- **開了的 thread（候選，交 HypothesisLead／ResearchReviewer，本卡不開格）**：
  1. L-TWX02、L-TSM06 的重測卡（D2，HypothesisLead）。
  2. C-5：`hygiene_mask()`／`pool_mask` 預設改修正池（A 級 PR），由必要性 D2 觸發。
  3. 新軸候選「以成交量／成交額為分數或只看單一名字的讀數 × 池 turnover 項」：am_volsurge R ＝ 3.33；L-TWX02 的 turnover 單項佔位移 83%。卡片預期的 lock × 動能尾端機制沒有出現（動能類 R 0.84–1.17）。
  4. 「原讀數單種子不可讀」三條（L-TSM04、L-TSM01、L-TWX07）交 ResearchReviewer：lesson 讀數本身要用種子分布重寫。
  5. 未結清單：L-TWX01（tw_daily 無 `ingested_at`，選不出歷史庫狀態）、L-TWX03（無產生腳本）、L-TWX05（單種子列印 vs 種子帶）。
  6. 前哨：選股籍比值 R 可當日後池定義變更的便宜前哨；R ≤ 1 的載體（mom60 0.84、mom20_prev 0.89、pub_volume 0.78）以後可免量。
- exploratory：不寫 `lessons.yaml`，沒有新 `L-*`。
