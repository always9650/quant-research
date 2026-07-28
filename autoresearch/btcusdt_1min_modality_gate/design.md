# Design — btcusdt_1min_modality_gate(新資料模態離線 oracle-MI gate)

> **Status: FROZEN(2026-07-28)。** 凍結後不事後調;任何偏離須在 closure 如實記錄為 deviation。
> 開題依據:mcts_oracle closure 根因 A(observation 缺訊號,oracle-MI 全 TF << 0.3)+ Tier 1 主投=新資料模態;
> calib_tape closure 終局:「任何新訊號宣稱先過離線 oracle-MI gate 再投算力」。
> **本 campaign 零 RL、零部署宣稱、HGB fits = 0**——只回答:哪些新模態的 oracle-MI 邊際貢獻值得投下一輪算力。

## §0 裁決點凍結:gate 門檻三級制

兩處原文表述不一:mcts_oracle closure Tier 1「**過 ~0.1 才進 RL**」vs calib_tape closure「先過離線 oracle-MI gate(**≥0.3**)再投算力」。核對原文後裁決:0.3 在 mcts_oracle 原文中是「**重建門檻**」(features-MI 遠低於此 = 根因 A 的判定線),0.1 是「進 RL 投算力」線;calib_tape 引述時把重建門檻誤植為投算力門檻。**以 mcts_oracle 原文為準源**,凍結三級(套用於主判準 ΔMI_excess,見 §3):

| 級 | 門檻 | 含義 |
|---|---|---|
| 報讀線 | **0.05** | 過此線才值得寫進結論正文(亦為 oracle_mi_tf.py 既有 Go ≥0.05 慣例) |
| 立案線 | **0.1** | 過此線 + n_valid 過地板 → R-MG01 立案,下一 campaign = 該模態監督 probe(三面協定,非直接 RL) |
| 重建線 | **0.3** | oracle 重建可行性參考錨,本 campaign 不預期任何模態觸及 |

輔助報讀(非判準):單獨 MI 對照 oracle_mi_tf.py 慣例錨 borderline ≥0.025 / Go ≥0.05。

## §1 凍結載體(逐字沿用,不重造)

| 元件 | 載體 | 核對結果 |
|---|---|---|
| oracle 目標 | `autoresearch/btcusdt_1min_mcts_oracle/oracle_signals/BTCUSDT_1min_D60_{train,valid}.parquet` 之 `best_target_flat`(≥0 有效) | 已存,DP 重算 = 零;**test parquet 本 campaign 不讀** |
| 高 TF oracle | `tools/mcts_oracle/oracle_mi_tf.py` 之 DP 重算(D=20 TF-bars,per-split) | 秒級,沿用 |
| 單獨 MI 估計器 | `sklearn.mutual_info_classif`,per-feature、finite mask ≥1000、subsample 50k、`rng=default_rng(0)`、`random_state=0` — 逐字沿用 `tools/mcts_oracle/joint_v3_mtf_funding.py` | 準源:1MIN baseline 0.0135 = RSI_100(D60 valid,n=687,639,`reports/features_mi_D60_valid.tsv`) |
| joint MI 估計器 | KSG/Ross-2014 多變量推廣(連續 X ∈ R^d vs 離散 y;cKDTree、k=3、每維 rank-gauss 標準化 + 1e-10 抖動、subsample 50k、seed 0)— sklearn 單變量版的直接多維化,**新探針內自含實作** | sklearn 無多變量介面;HGB CE-下界路線(sequence_joint_probe)因 fits=0 預算排除 |
| 1MIN joint baseline | V3_TOP 4(`RSI_HLC3_100, RSI_100, Regime_Quadrant_100, BB_Position_100`)+ MTF 9 條 = **13 條**,取自 `Datas/BTCUSDT_1min_v3_mtf.npy`(bar_idx 對齊)— 逐字沿用 joint_v3_mtf_funding.py | cache 在位 |
| 高 TF joint baseline | 該 TF V4 單獨-MI top-13,排序由既有 `reports/oracle_mi_{tf}_D20_valid.tsv` 決定(非本 campaign 自由度) | 報表在位 |

## §2 基線(要打敗的數字)與資料幾何

- V3+MTF oracle-MI 曲線(單獨,L-MO13):**1MIN 0.0135 / 4h 0.0239 / 6h 0.03895 / 12h 0.05459 / 1D 0.05911**(n_valid 11476/2873/1915/957/478);監督上限佐證 joint GBM 52.68% vs majority 51.25%(+1.43pp,L-MO16)。
- 時間軸:v3-94 npy(`BTCUSDT_1min_v3.npy`,94 特徵,與 raw npy 同軸)。**DEV = row [0, 2292228)**(2292228 = first row Date ≥ 2022-01-01 UTC,gbdt saga 凍結邊界);**gate 讀數只准用 DEV 段,test 段零消費**。oracle valid split(2020-09-09 ~ 2022-01-01)⊂ DEV,故沿用 valid split 讀數即自動合規;train split(⊂ DEV)僅作 M2 的 per-split 輔助報讀。
- **n_valid 地板(凍結)**:每個讀數必報 n_valid;**n_valid < 1000 → 記錄不立案**(沿用 mcts_oracle 前例:12h 957 / 1D 478 均因樣本不足無法立案)。單特徵 finite-mask < 1000 → 該特徵 skip(joint 工具慣例)。

## §3 主判準:邊際性(ΔMI)+ shuffle null 校正

每模態報三個數(各 TF 點):

1. **單獨 oracle-MI**:per-feature `mutual_info_classif`,取模態內 max。
2. **ΔMI** = KSG_joint(baseline-13 ∪ 模態特徵) − KSG_joint(baseline-13)。單獨高但 ΔMI≈0 = 與既有 observation 冗餘(funding 死法,L-MO10)→ NoGo。
3. **ΔMI_excess** = ΔMI − mean(ΔMI_null):KSG 維度增加本身帶偏差,即使模態零資訊 ΔMI 也非 0。null = 模態列整組 **circular shift**(隨機 offset,保留自相關、破壞與 y 對齊)後重算 ΔMI,**5 次**(offset 由 seed 0 生成)。**門檻三級套用於 ΔMI_excess**;同時報 ΔMI_null 的 max 作離散度參考。

## §4 候選模態(凍結清單,禁止中途加項)

### M2 — aggTrades 逐筆衍生(零下載,首做)

- 資料:`Datas/l2/aggTrades/`,303 個日檔(2018-07 ~ 2021-12,l2_exec 遺產);valid 段內 **142 日**(2020-09/10/11 + 2021-10/11/12)。
- **選擇偏差如實記錄**:日檔母體 = l2_exec 事件日采樣,非均勻覆蓋;若過線,監督 probe 前須補均勻下載。
- **L-MO19 範圍核對(已完成)**:L-MO19 死的是 spot klines 聚合 taker imbalance(`ti`/`ti_{5,30,240}`/`ti_z`/`netflow_{30,240}`/`vol_z`,oracle-MI ≤0.0025)。**純聚合 CVD/imbalance 不得復做**;M2 只做逐筆才有的維度:size 分佈、成交強度、價格衝擊。
- 構造(**7 條**,per-day 獨立計算、日內視窗 ≤60min、每日前 60min warmup 丟棄;大小單門檻 = **前一日** per-trade size 之 p90/p50,防 look-ahead):
  `tsize_mean_z`(平均單筆 size z,日內 60m)、`tcount_z`(筆數 z)、`large_cvd_60`(大單 signed flow 60m 和/大單量和)、`large_cvd_15`(15m 版)、`small_cvd_60`(小單版)、`large_share_60`(大單量占比)、`kyle_lambda_60`(|Δlog p| 對 signed volume 的 rolling 60m 回歸斜率)。
- TF 掃描:M2 為日內微結構,僅掃 **1MIN**(高 TF 聚合會退化為 L-MO19 已死的聚合面,且 142 非連續日不支撐高 TF bar 數)。

### M1 — Open Interest 5min(Binance Vision futures metrics,OQ-26 指定)

- 取得性(已實測):`data.binance.vision` 遭本地 DNS 污染(→0.0.0.0,obs_edge 舊記錄之真因);**`curl --resolve` + 公共 DNS IP(65.9.180.6)可下載**。歷史起始 **2020-09-01**(2020-08-01 及更早 404)。
- 下載預算:2020-09-01 ~ 2021-12-31 = **487 日檔 × ~12KB ≈ 6MB**,落地 `Datas/external/BTCUSDT_metrics_5m.parquet`。
- 欄位:`sum_open_interest, sum_open_interest_value, count_toptrader_long_short_ratio, sum_toptrader_long_short_ratio, count_long_short_ratio, sum_taker_long_short_vol_ratio`(5min)。
- 構造(**8 條**,5min→1MIN 以 `shift(1)` 後 ffill,防洩漏同 phase2c 紅線):
  `oi_z_240`(OI z,240m)、`oi_chg_60`(1h log change)、`oi_chg_1440`(24h)、`oi_x_ret_60`(sign(ret_60)×oi_chg_60)、`oi_pct_rank_30d`、`toptrader_ls_ratio`、`toptrader_ls_z_240`、`taker_ls_vol_ratio`。
  (futures taker LS ratio 與 L-MO19 spot taker 同族,冗餘風險預先記錄;其餘 5 條為 OI/positioning 新資訊。)
- TF 掃描:1MIN(D60 valid parquet)+ 4h/6h/12h/1D(oracle_mi_tf.py DP 機制,特徵 resample-last 對齊;12h/1D 過線亦因 n_valid<1000 記錄不立案)。**覆蓋僅 2020-09 起** → 1MIN aligned n ≈ 487 日 ≈ 700k bars(valid 段幾乎全覆蓋);per-TF n_valid 另報。

### M3 — cross-asset:DXY(外部源)

- 取得性(已實測):既有 `Datas/external/macro/DXY_1h.parquet` 起自 2024-01(fomc_macro 遺產,yfinance 1h 730 天限制)與 DEV 段**零重疊,不可用**;**yfinance `DX-Y.NYB` 日線 2017-08 ~ 2021-12-31 共 1114 bars 可得** → M3 用日線。BTC.D 無免費歷史源,不硬湊(誠實邊界:M3 = DXY only)。
- 構造(**6 條**,日線 `shift(1)` 後 ffill 至 1MIN;DXY 收盤 ~17:00 ET,shift(1) 日級保守防洩漏):
  `dxy_ret_1d`、`dxy_ret_5d`、`dxy_ret_20d`、`dxy_z_60d`(level z)、`dxy_vol_20d`、`btc_dxy_corr_20d`(日報酬 rolling corr,BTC 日報酬由 1MIN resample 而得)。
- TF 掃描:1MIN + 1D(中間 TF 對日線模態無新資訊;1D n_valid=478 <1000,過線記錄不立案)。

### 排除項(不得復活)

funding(L-MO10 冗餘)、OHLC/頻域/小波變體(L-MO04/12/17)、Kronos embedding(L-KEMB)、spot klines 聚合 taker imbalance / basis(L-MO19)。**禁止見讀數後加特徵**(heldout 釣魚的 MI 版);特徵清單以上為終版。

## §5 判定樹(凍結)

| 條件 | 判定 |
|---|---|
| 任一模態 ΔMI_excess ≥ 0.1 且 n_valid ≥ 1000 | **R-MG01 立案**:下一 campaign = 該模態監督 probe(三面協定,非直接 RL) |
| ΔMI_excess ∈ [0.05, 0.1) | **GREY**:記錄不投算力 |
| 全模態 ΔMI_excess < 0.05 | **L-MG01 NoGo**:觀測模態軸關閉;寫明剩餘選項只剩部署工程與非 BTC 標的 |
| 過線但 n_valid < 1000 | 記錄不立案(比照 12h 前例) |

## §6 Smoke 錨(失敗即停)

1. **1MIN**:以凍結估計器重算 RSI_100 單獨 MI(D60 valid,n=687,639)→ 須落 0.0135 ± 25%(kNN subsample 抖動容差;準源 0.013513)。
2. **1D**:以 oracle_mi_tf.py 原機制重跑 1D → best_mi 須 = 0.05911 ± 1e-3(同 seed 同碼,近決定性)。
3. **KSG 自檢**:joint KSG 對單一特徵(RSI_100)之 MI 須與 mutual_info_classif 同特徵讀數同量級(比值 ∈ [0.5, 2]);null 校正自檢:純噪音 8 條 vs baseline-13 的 ΔMI_excess 須 < 0.01。

## §7 預算

- fits:HGB/GBM = **0**。計算:DP 重算僅高 TF(秒級);KSG MI ~13–21 維 × 50k × (3 模態 × TF 點 × 6 null/真值) — 分鐘級/點。
- 下載:M1 ≈ 6MB(487 檔);M3 ≈ 60KB(yfinance);M2 = 0。
- 探針:`tools/feature_diagnostics/modality_gate_probe.py`(單檔,子命令 fetch/build/smoke/gate;worktree 開發)。

## §8 產出物

`autoresearch/btcusdt_1min_modality_gate/{design.md, closure.md, research_tree.md, results_gate.tsv, reports/}`;結案後更新 `autoresearch/baseline.md`(R-MG01 或 L-MG01 + 時間線 #41)與 saga/memory 索引。

## §9 執行順序

smoke 錨 → M2(零下載先行)→ M1 → M3 → 判定樹 → closure + baseline 更新。
