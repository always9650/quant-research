# Stage 6 — 技術分析理論 demo（observable-defined，雙軌）預註冊 spec

**定稿：2026-08-25（設計於 2026-08-25 三輪討論凍結，唯一設計事實來源 =
記憶 project_stage6_ta_demo_design.md；本檔為其 spec 化）。本檔於普查／G0'／G1'
執行前寫入並 commit（L-S2-04 預註冊紀律）；kill 判準一經寫定不得因讀數回改。**

---

## §0 工程前置查證（2026-08-25，本檔執行前完成）

- **obs 持倉狀態**：`modules/env/base_trading_env.py` 之 `_POSITION_STATE_DIMS = 2`
  ——obs 每步最後 2 維 = `[position_flag, unrealized_pnl_pct]`（Trial 008 起
  **無條件內建**，Stage 4/5 G3 run 皆含）。設計裁決「暫不加入」的實況為「已在」；
  故 §4-G3 的 position channel 消融方向 = **遮罩既有 2 維（zero-out）vs 保留**，
  非新增通道。G2' 不做此消融的理由不變（G2'=開環統計，position=閉環變數，
  離線無此序列；餵 demo position=洩漏退化）。
- **OHLC 源**：宇宙 parquet（`oracle_signals/BTCUSDT_1min_D60_*`）僅 ts+close；
  Track A 掃描器 OHLC 取 `Datas/BTCUSDT_1min_raw.npy`（Date/O/H/L/C），以 ts
  inner join 對齊宇宙（join 覆蓋 assert ≥ 0.999）。會計仍走宇宙 gap-zeroed r。
- **K 線規則庫**：`modules/feedback/kline.py` 9 型態幾何可移植；
  `piercing_pattern` / `dark_cloud_cover` 需嚴格跳空（curr.Open < prev.Low /
  > prev.High）——BTC 24/7 開盤≈前收 → 構造上恆假，即設計卡「排除跳空型態」
  的實作對應。

## §1 動機與定位

回應 **L-S5-03 三分離終局**（教得會＋付得起≠找得到）：Stage 5 demo 段位置是
**未來視窗的函數**，G2 MI≪gate 是設計必然——未來定義的教材本來就找不到。
Stage 6 把 demo 改為 **observable-defined**：TA 理論的 backward-only 演算法標籤
是 **obs 的函數**，「定位缺口」構造上消滅；同時以形狀約束延伸 Stage 5 he/mfe
（移除段內完整反轉=傾角磨損主源）。

**定位聲明（預註冊，L-LR01 碰撞）**：demo=行為先驗定位聲明，不宣稱監督可預測。
**campaign 定位=方法比較**（用戶裁決 b,c）：G0' net>0 僅 dev 域讀數非部署保證；
描述性附 Sharpe/Sortino/MDD/月集中度但**不做第二 kill**；部署宣稱走 frozen test
紀律另案；sizing/leverage 遞延（leverage 常設禁區 + L-AS01）。
**K 線臂結論限定「BTC 域」**（session 錨缺失）；理論層裁決留 TW 復測——標的改
TW 時必納入交易時段結構（session 高低點/開盤區間）。

## §2 臂宇宙（雙軌）

### §2-A Track A — TA 進場臂（五張演算法卡，普查成臂，~19–24 臂）

五卡定義見附錄 A（卡面凍結）。共通約定：

- **座標**：訊號生成於價格空間（raw OHLC）；會計 = 宇宙 gap-zeroed r 的
  additive 前綴和 S（與 `replay_1x` 同會計，7 bps/leg、段末平倉）。
- **TF 網格（普查）**：{1min, 5min, 15min, 1h, 4h}；1min 僅 documentation
  （saga 已證 1min 執行域死，預期普查超上限自動出局）。TF bar = calendar floor
  重採樣（左閉右開、bar 收盤=區內最後 1min close），backward-only。
- **執行語義**：TF bar close 確認 → **次 1min bar 執行**；禁重繪（pivot 類只用
  確認後 pivot；訊號序列須通過截斷不變性 smoke，見 §6）。
- **ATR 正規化**：全卡門檻以 TF 上 Wilder ATR(20) 正規化。
- **翻倉**：允許直接翻倉（反向訊號=平倉+反手；技術指標臂交易次數少，凍結裁決）。
- **逐 (fold × split) 獨立**：每 slice 內獨立掃描（slice 頭 warmup 期不出訊號），
  與 S5 標籤 per-fold 物化前例一致。
- **mfe 平坦區出場變體**：僅 **K 線事件族與 Donchian 族**（凍結：K 線事件＋
  趨勢線/通道兩族；Donchian 已替代趨勢線）加開變體臂——進場同 base、出場改
  「進場後 W_exit 窗內 mfe 平坦區」（平坦判準同 Track B：κ=0.15、m=5，
  |ΔD| ≤ κ·B_ref，B_ref = 3×c_rt）。**出場為未來定義**：臂報告必標
  `future_exit=true`，僅作教材/量尺用途，**不可入執行路徑、不得作執行宣稱**。

**臂名**：`A_{card}_{variant}_{TF}`（變體加後綴 `_mfx`）。

### §2-B Track B — Stage 5 形狀約束延伸臂（36 臂）

基底 = 既有 `Datas/s5_labels_{fold}_{split}_d{Δ}.parquet` 之
**{he, mfe} × {d1W300, d1W60, d15W20} × n ∈ {3, 5}**（n=2 不入，凍結）。
c_rt = 14 bps、B = n×c_rt 沿 S5。

**形狀濾波（κ 單參數；斜率門檻退回報告層）**：對每個 base 段（方向 v、
範圍 [s,e)、段內方向化路徑 vD_u）：

- **段內逆行判準**：`max_u running_drawdown(v·D)_u ≤ κ·B` → 保留；
  否則 → **遮罩**（masked）。此判準消滅「先強升後強降」類段內完整反轉
  （S5 top10 形狀歸因：此類段為傾角磨損主源），保留 緩升/緩降/陡升/陡降
  （緩/陡不再區分——退回報告層）。
- **mfe 臂另加平坦區約束**：出場極值 bar e 的前後 m 格
  （`u ∈ [e−m, e+m]`，格=決策格：d1=bar、d15=block；段外部分用全序列 S，
  越界截斷）：`max |v·(D_u − D_e)| ≤ κ·B` → 保留；否則遮罩。
  保證延遲 m 格出場仍有收益。
- **構造保證不等式**：延遲進出後每段仍淨正 ⟺ **n(1−2κ) > 1**。
  格點全滿足（n=3,κ=0.30 → 1.2；n=5,κ=0.30 → 2.0）。

**格點（κ/m）**：

| 家族 | 格點 | 固定 |
|------|------|------|
| he 形狀臂 | κ ∈ {0.05, 0.15, 0.30} | — |
| mfe 平坦區臂 | m ∈ {2, 5, 10} | κ = 0.15（與 he 中格對齊，避免家族內雙因子混淆）|

2 家族 × 3 (Δ,W) × 2 n × 3 格點 = **36 臂**。
臂名：`B_{he|mfe}_{dΔW}_{n}_{kXXX|mM}`（如 `B_he_d1W300_n3_k015`、
`B_mfe_d15W20_n5_m5`）。

**輸出（物化）**：`Datas/s6_labels_{fold}_{split}_{dΔ}.parquet` — 欄 ts +
每臂一欄 int8 ∈ {−1, 0, +1, **2=masked**}。重放時 masked→0（不交易）；
G3 教材 masked→bc_weight=0（CE 遮罩，現有加權管線天然支援）。
**三分教材**：方向段教 ±1／真安靜 bar 教 0（§8 降權公式沿 S5）／被濾段遮罩。

**d15W20**：G0'–G2' 離線（block 座標 replay 沿 S5）；G3 遞延 15min env 擴充。
**W60 去留**：由濾波後實測密度裁決（§4-G0'），**不繼承未濾波 Stage 5 判死**。

## §3 事件頻率普查（G0' 前置；零訓練）

- **對象**：Track A 每 (規則×模式×TF)；資料 = pooled dev 宇宙
  （全 universe bars，**ts < 2022-01-01 硬性 clamp**）。
- **量測**：觸發次數/日（= 觸發數 ÷ (宇宙 bar 數/1440)）＋事件後 MFE/MAE 分佈
  （事件後 20 TF bars 內，ATR 正規化，quantiles；descriptive）。
- **成臂判準（凍結）**：`0.3 ≤ 次/日 ≤ 10` 才成臂；頻帶外不成臂（記錄存檔）。
- **總量上限（凍結 tie-breaker）**：若成臂總數（含 _mfx 變體）> 24 →
  每 (card, variant) 只保留頻率最接近 2/day 的 TF。
- **_mfx 變體**不另普查（進場同 base、頻率同）；隨 base 成臂而成臂。
- 輸出：`reports/stage6_census.tsv` ＋ 名單定案段（寫入 G0' 報告）。

## §4 Gate 漏斗（kill 判準全部預註冊）

### G0' — 規則自身 costed replay（Track A **真 gate**；Track B 構造檢查）

**Track A**（`replay_1x`，7 bps/leg，逐 fold×split，段末平倉）：

- **K-A1（主 kill）**：pooled valid（F1–F4 net 加總）`net ≤ 0` → 臂紙上關閉。
- **K-A2（對稱 fold kill）**：valid 4 folds 中 `net > 0` 者 **< 2** → 關閉。
- **多空分開報**（descriptive，不 kill——BTC 牛市偏移屬市場性質；單側 net<0
  且該側段數佔比 >30% → 報告 flag）。
- **fold-concentration flag**：pooled 正值但單 fold 貢獻 >80% → 排序降級
  （非 kill；L-RD-V3 集中度紀律）。
- **AL / TSMOM 對照留 G3**（凍結：G0' 不以 AL 為 kill）。

**Track B**（構造必正，讀數裁 W60 去留）：

- **構造 assert**：濾後每段 gross ≥ B − 1e-9（濾波只刪段不改段；違反=實作 bug
  停工修復）。
- **K-B0（密度頻帶 kill）**：濾後 pooled valid 段密度（4 fold 平均段數/fold）
  ∉ **[30, 800]** → 該臂關閉。上限 800 = L-S5-03 觸零帶（he_d1W300 ~510 段/fold）
  × 1.5 buffer；下限 30 = BC 教材最低量。W60 臂之去留即由此讀數裁定。
- 報告：per-shape 濾除率、濾後 net0/coverage/段長分佈、密度 vs S5 未濾對照。

### G1' — 容錯（**真 gate**；wall-clock 化深延遲 + retention，L-S5-01 校正）

對每存活臂 × fold × split（複用 `replay_1x`/`jitter_replay`/segjit 機制）：

- **(a) 整體平移**：wall-clock j ∈ {5, 15, 30, 60} min（d1/Track A = 1min bars；
  d15 = {15,30,60} min = 1/2/4 blocks，5min 不可表示註記缺格）。
- **(b) 逐段隨機 jitter**：進出場各自 d ~ DiscreteUniform{0..j}，
  wall-clock j ∈ {15, 30, 60} min；50 draws（seed 固定 0..49）；後段進場優先
  覆寫、長度 ≤0 段剔除。
- **(c) 漏段**：x ∈ {10, 25, 50}%，50 draws（線性 sanity，非 kill）。
- **(d) 參數擾動 ±20%（Track A only）**：每卡主參數（附錄 A 表列）×0.8 / ×1.2
  各重生成訊號 → costed replay。Track B 參數軸由 κ/m 格點鄰格覆蓋
  （報告層 retention，不另設 kill）。

**臂級 kill（寫死）**：

- **K1'（時間容錯主 kill）**：pooled valid `net(shift 30min) ≤ 0` **或**
  retention `r_s30 = net(s30)/net(0) < 0.5` → 關閉。
- **K2'（段 jitter kill）**：pooled valid segjit j=30min `mean ≤ 0` → 關閉。
- **K3'（參數穩健 kill，Track A）**：兩個 ±20% 變體中 min pooled valid
  retention `< 0.5` 或 `net ≤ 0` → 關閉。
- 60min 深延遲為報告層 retention 曲線（不設 kill；30min 為 kill 錨——
  S5 sj10=10min 已分家族，30min 為 2× 深化，避免 L-S5-01 過鬆重蹈）。
- 存活 = 全 kill 同過；**必要非充分**（僅取得 G2' 入場券）。

**⛔ G1' 報告落盤後 STOP——G2' 臂集待用戶裁決。**

### G2' — MI 期望反轉＋配對鑑別 probe（判準此處凍結；執行待裁決）

- 臂集 = G0'∩G1' 存活臂（用戶裁決範圍）。方法照
  `feedback_icmi_balanced_method`：mi_nat + mi_bal 雙報、各配 20-offset
  circular-roll null；one-vs-rest AUC；obs = market-only GBDT（d1=1min v5 139
  特徵、d15=15min v5，沿 S5 G2 對齊協定）。**無臂級 kill**（期望校準）。
- **MI 期望反轉主測**：Track A 臂（obs 函數標籤）vs 構造匹配之 Track B/S5 臂
  （未來定義標籤）——**配等量下採樣控制**（樣本數與類分佈對齊較小臂）。
  預測見 P-S6-2；若不反轉 → 「定位缺口構造上消滅」主張證偽（重大讀數）。
- **配對鑑別 probe（0 類矛盾主張裁決；零訓練）**：於 Track B he 濾後臂——
  「乾淨趨勢段開頭前段」vs「被濾反轉段前半」**進度對齊取窗**配對樣本，
  GBDT AUC ＋ label-shuffled null（20 次，p95）。
  **裁決規則（凍結）**：AUC > null p95 於 ≥3/4 folds → 「可分」→ G3 教材可
  積極教 0；否則 0 類矛盾主張成立 → 維持遮罩設計。
- **κ 等量/雙儀器控制**：κ 格點間比較配等量下採樣（段數對齊）；
  儀器 = GBDT probe ＋ G3 內 BC policy（教 0 vs 遮罩消融）因子設計互證。
- 交集天花板統計沿 S5 G2（hit/capture/shift-null）供 G3 歸因。

### G3 — PPO+BC（判準此處凍結；執行待裁決）

- **經濟基準 = 規則自身 costed replay（非 AL）**。
  **主判準：capture = RL net / 規則 net > 1 且超 circular-shift null p95
  （嚴格版）**；AL＋TSMOM（4H L=168h）為第二對照組。
- **RL 增量兩通道預註冊**：通道 A「提前」（RL 進場早於規則訊號且該段為正——
  進場延遲分佈負質量）；通道 B「否決」（RL 跳過的規則觸發段其規則重放為負）。
  capture>1 的超額**須由 A/B 之一分解解釋**；不能歸因 → 讀數降級 GREY。
- **教 0 vs 遮罩消融**：冠軍臂 ×2 run（G2' 配對鑑別 probe 的行為層確認）。
- **position channel 消融**：G2' 後 top **2** 臂先行（遮罩 obs 既有
  [position_flag, unrealized_pnl_pct] 2 維 vs 保留；§0 查證），顯著才擴 top5。
- **L-S2-04 三件套**（split-selection／±1 鄰點穩定／train 段重放為正）＋
  集中度 <50% ＋ 鄰點穩定，全套沿 S4/S5。
- **訓練配方**：首臂沿 Stage 5 G3 原配方（`btcusdt_1min_s5.yaml`、λ_BC
  1.0→0.1@1.5M 恆值、3M steps、F3 先行 seed 42、過 gate 才 F4+seed 複製）；
  克隆率 <90% 才開配方軸（單參數）。d15W20 臂需 15min env 擴充（遞延）。
- **混合臂（A 進場＋B/he 出場先到為準）**：暫停，待 Wave 1 G2'/G3 結果再設計
  （用戶裁決）；mfe 不可入執行路徑。

## §5 P-S6 預測預登記（執行前寫死）

- **P-S6-1（Track A 存活排序）**：G0'+G1' 存活率排序預期
  **Donchian ≥ zigzag > SR > 雙頂底 > K線事件**——慢頻趨勢跟隨與 saga 唯一
  存活行為先驗（he_d1W300 / h240 / TSMOM）同構；單根 K 線事件在 BTC 無
  session 錨域信噪最低，預期 K 線事件族存活 ≤ 1 臂。
- **P-S6-2（MI 期望反轉）**：Track A 存活臂 mi_nat 顯著超自身 null **且**
  等量控制下 > 構造匹配 Track B 臂；絕對量級仍 ≪ oracle gate 0.3（不宣稱監督
  可預測）。Track B 濾後臂 MI 相對 S5 未濾同基臂輕微上升（移除反轉段降低標籤
  條件熵）但仍 ≪ 0.3。
- **P-S6-3（mfe 平坦區 MI 比較）**：同 (Δ,W,n) 下 mfe 平坦區臂 MI ≥ he 形狀臂
  （S5 G3 mfe_d1W300 首見超 null 定位讀數的延伸）；但經濟排序不因此翻轉
  （L-S5-03 段密度主導）。
- **P-S6-4（配對鑑別 probe）**：預測「**不可分**」（AUC ≤ null p95 於 ≥2/4
  folds）→ 0 類矛盾主張成立、G3 維持遮罩設計。
- **P-S6-5（W60 去留）**：κ=0.05 嚴濾下 he_d1W60 濾後密度預期仍 >800 段/fold
  → W60 臂多數關閉；若落帶內 = 形狀濾波把 W60 從段密崩潰帶救回的首個證據。

## §6 紅線與紀律

- **zero-lookahead（L-S3-01）**：禁未來 pivot／禁重繪。掃描器 smoke 必含
  **截斷不變性測試**：任取截點 t，signal[≤t] 於全序列 vs 截斷序列計算須逐位
  一致（≥3 個隨機截點 × 全卡）。merge/join 類對齊附特徵值抽查。
- **mfe 不入執行路徑**：_mfx 變體與 Track B mfe 臂僅平坦區教材＋量尺/BC 加權；
  報告必標 `future_exit=true`。
- **frozen test**：ts ≥ 2022-01-01 不讀（普查與所有 gate 硬性 clamp）。
- **無訓練階段**：普查/G0'/G1'/G2' 全離線；G3 訓練 sequential 禁並行。
- 置信度用 MSP；IC/MI 用 imbalance 方法；commit 分層（spec/code/report 拆開）；
  程式碼變更走 worktree、flag-gated 預設關。

## §7 資料、工具與產出

- 宇宙 = `oracle_signals/BTCUSDT_1min_D60_{train,valid}.parquet`
  （`load_universe_ts`；dev < 2022-01-01）；fold = `wf_folds.json`（F1–F4）；
  OHLC = `Datas/BTCUSDT_1min_raw.npy`（§0）。
- 新工具（`tools/mcts_oracle/`）：`s6_ta_scanner.py`（五卡＋普查）、
  `s6_shape_labels.py`（Track B 生成器）、`s6_g01_replay.py`（G0'/G1' 裁決儀，
  複用 `replay_1x`/`jitter_replay`/segjit）、`test_s6_smoke.py`
  （含截斷不變性）。
- 產出：`reports/stage6_census.tsv`、`reports/stage6_g0g1.md`、
  `reports/stage6_g0g1.tsv`、`reports/stage6_g1_jitter.tsv`、
  `reports/stage6_param_jitter.tsv`、`Datas/s6_labels_*.parquet`、
  research_tree.md 節點。

---

## 附錄 A — 五張演算法卡（凍結）

共通：TF 上 Wilder ATR(20)＝`ATR`；訊號於 TF bar close 確認、次 1min bar 執行；
slice 頭 warmup（≥ 60 TF bars）不出訊號；反向訊號=直接翻倉。

### 卡 1 — K 線事件（kline_ev）

- **幾何集**（`modules/feedback/kline.py` 幾何移植；排除跳空型態
  piercing/dark_cloud——24/7 構造恆假）：
  `hammer_geom`（實體<0.2×range、下影≥2×實體、上影<實體）、
  `invham_geom`（鏡像）、`engulfing`（吞噬，自帶方向）、
  `star`（morning/evening star，自帶方向；gap 條件按 repo 實作原樣）。
- **前置趨勢 filter（1×ATR(20)）**：`|Close[t] − Close[t−20]| ≥ 1×ATR` 且方向
  符合語義——hammer_geom＋前置下跌→long（hammer）、＋前置上漲→short
  （hanging man）；invham_geom＋前置下跌→long（inverted hammer）、＋前置上漲
  →short（shooting star）；engulfing/star 需前置趨勢與型態方向相反（反轉語義）。
- **出場**：反向事件翻倉 ∨ 時間出場 20 TF bars 先到。
- **主參數（K3'）**：前置趨勢門檻 1×ATR。
- **_mfx 變體**：出場改進場後 W_exit=20 TF bars 窗內 mfe 平坦區（§2-A）。

### 卡 2 — 支撐壓力（sr；fractal p5、聚類 0.25ATR、雙模式、不加 regime gate）

- **pivot**：5-bar fractal（中 bar High/Low 為兩側各 2 bar 極值；確認延遲
  2 TF bars）。
- **水平聚類**：僅過去已確認 pivots；0.25×ATR 內聚為一 level（level 價=聚類
  均值、rolling 更新）；level 需 ≥2 touches 才 active。
- **bounce 模式**：TF bar Low ≤ support + 0.25ATR 且 Close > support → long
  （resistance 鏡像 short）。
- **breakout 模式**：Close 由上而下穿越 support − 0.25ATR → short
  （resistance 鏡像 long）。
- **出場**：反向訊號翻倉 ∨ 時間出場 20 TF bars。
- **主參數（K3'）**：聚類/帶寬 0.25×ATR。

### 卡 3 — Donchian 通道（donch；N ∈ {20, 55}，替代趨勢線）

- **進場**：Close > max(High[t−N..t−1]) → long；Close < min(Low[t−N..t−1])
  → short。
- **出場**：對向 N/2 通道突破出場（20 進 10 出、55 進 27 出）∨ 反向全通道
  訊號翻倉。
- **主參數（K3'）**：N（20→{16,24}；55→{44,66}）。
- **_mfx 變體**：同卡 1 語義，W_exit=N TF bars。

### 卡 4 — zigzag 趨勢跟隨（zz；k_z=3）

- **狀態機**：自最近確認 pivot 反向累積 ≥ k_z×ATR → 反轉確認 → 順新 leg 方向
  進場（確認 bar close）。pivot 僅於確認時固定，確認前不使用（禁重繪）。
- **出場**：下一次反轉確認（always-in 翻倉）。
- **主參數（K3'）**：k_z=3（{2.4, 3.6}）。

### 卡 5 — 雙頂底（dtb；zigzag pivot 基底）

- **型態**：zz（k_z=3）相鄰同向 swing 極值 P1、P2（P2 已確認）價差
  ≤ 0.25×ATR；neckline = 中間反向 swing 極值。
- **進場**：P2 確認後 Close 突破 neckline（雙頂向下 short／雙底向上 long）；
  型態失效 = 新確認 pivot 超越型態極值 0.25×ATR。
- **出場**：measured move（neckline ∓ 型態高度）達標 ∨ 時間出場 40 TF bars
  ∨ 反向訊號翻倉。
- **主參數（K3'）**：雙峰價差容差 0.25×ATR。

---

## §8 G2' 執行 addendum（2026-08-25，用戶裁決「擴充臂集：納入被 kill 的可執行 base 臂作純方法學 MI 讀數」；本節於 G2' 執行前 commit）

- **臂集（10 臂 × F1–F4）**：2 存活教材臂（engulf_mfx / hammer_mfx）＋ 8 個
  G0' 被 kill 的可執行 base 臂——後者為**純方法學 MI 讀數**（量測 obs 對
  TA 標籤的可預測性；不構成任何經濟宣稱，G0' kill 不因此翻案）。
  Track B 0/36 全滅 → 不入 G2'。
- **儀器**：沿 s5_g2_mi_probe 協定逐字（HGB `GBDT_KW` seed 0、train fit /
  valid 評估、MI_LB 雙權重 mi_nat/mi_bal 各配 20-offset circular-roll null、
  one-vs-rest AUC、balanced accuracy、交集統計 hit/capture/shift-null——
  此處 demo=臂自身 target、capture 對臂自身 replay）。Track A 全臂 Δ=1 grid、
  obs = 1min v5 cache 139 特徵 ts join（覆蓋 assert >0.98）。
- **MI 期望反轉配對測試（P-S6-2 主測）**：每個 Track A 臂配 S5 未濾構造匹配臂
  **he_d1W300_n3**（主對照；G1 容錯冠軍、G2 已測 hit<null）；2 存活教材臂另配
  **he_d1W60_n3**（次對照）。**等量下採樣控制**：per (pair × fold × split)
  各類取兩臂較小者 n_c = min(count_A(c), count_ref(c))，deterministic
  subsample（rng seed [8, pair_idx, fold_idx] 固定）保持時間序；兩臂各自於
  下採樣 train 重 fit、下採樣 valid 評 mi_nat/mi_bal＋自身 circular-roll null。
  讀數 = Δmi_nat = A − ref（逐 fold）；預測 P-S6-2：A 顯著超自身 null 且
  Δ > 0 跨 folds（絕對量級仍 ≪ oracle gate 0.3）。
- **配對鑑別 probe（P-S6-4 裁決）**：基底 = s6_labels **he_W60_n5_k030**
  （主；濾後 kept ~124 段/fold）＋ he_W60_n3_k030（副）——Track B 臂經濟層
  已死不影響此零訓練統計儀器。樣本 = 每段一列：kept（乾淨趨勢）vs masked
  （被濾反轉）於**進度對齊點** p ∈ {10%, 25%}（段長 ×p 處 bar，min 第 2 bar）
  取 v5 特徵＋方向欄；GBDT 二分類（同 GBDT_KW），train 段 fit → valid 段
  AUC；null = valid label-shuffled 20 draws p95。**裁決規則（spec §4 凍結）**：
  AUC > null p95 於 ≥3/4 folds → 「可分」→ G3 教材可積極教 0；否則 0 類
  矛盾主張成立 → 維持遮罩設計。
- **不可執行項記錄**：P-S6-3（Track B mfe 平坦區 vs he 形狀臂 MI 比較）與
  κ 等量控制因 Track B 教材量歸零（κ015 以下近空集）**本輪不可執行**，
  於報告記錄不裁決；雙儀器之 BC policy 側屬 G3。
- **無臂級 kill**（G2' = 期望校準）；輸出 stage6_g2_mi.tsv／
  stage6_g2_pairtest.tsv／stage6_g2_pairdisc.tsv／報告 stage6_g2_mi.md。
