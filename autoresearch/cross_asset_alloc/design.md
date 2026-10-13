# cross_asset_alloc — Campaign 設計

> 分支 `exp/cross-asset-alloc`（從 autoresearch）。全離線 npy-first，複用 `tools/universal_probe/`。
> 承接 [cross_asset_equity closure](../cross_asset_equity/closure.md)：固定等權 + vol-parity 已近最佳化上界，
> 本 campaign 測「**模型能否打贏啟發式『配置』**」。

## 核心問題

方向維持零參數 TSMOM 規則（saga + cae G2 已證 ML 不勝**方向**）。模型只決定**配置**
（capital allocation across per-asset strategies）：能否學一個
`{趨勢強度, 波動, cross-sectional 排名} → 權重` 函數，打贏啟發式配置？

## 池與載體（承襲 cae 口徑）

- **池 = 34 標的**：25 美股（long_only，依 cae_006）+ 9 crypto（long_short）。保留 cae G1 的 5 檔負 edge 美股
  輸家（HPQ/INTC/TXN/IBM/ADI）破 survivorship 記憶——配置層必須能在含輸家的池裡運作。
- **載體**：零參數 TSMOM，L=120 / H=20（與 cae g3 共同日線載體一致），per-asset net 日報酬。
- **成本** per-side：crypto 2bps（maker）、equity 10bps（cae closure 保守口徑，已證不 binding）。
- **kline_freq = 1day**。

## Stage 0 切分（已固定，frozen test）

joint 期 2018-01-01 →（crypto 有意義介入起點）。兩種切法當 ablation：

| split | train | valid | test（frozen） |
|---|---|---|---|
| **A**（primary） | 2018→2021-12-31 | 2022→2023-12-31（含 2022 熊市） | 2024-01-01→ |
| **B**（ablation） | 2018→2022-12-31 | 2023→2024-06-30 | 2024-07-01→ |

## Benchmark（Stage 0 已量；見 cae_alloc_000）

> **主對手定義（2026-06-16 用戶裁示）**：Stage 0 證 vol-parity 為池中最弱合理 benchmark，
> equal-weight 才是真正難打的啟發式。**後續每個 gate 以 equal-weight 為主 gate**（valid 須顯著 >
> equal-weight 才往下），vol-parity 降為次要參考。

| benchmark | 角色 | 定義 |
|---|---|---|
| equal_weight | **主 gate（裁示）** | w_i = 1/N_avail |
| vol_parity_wf | 次要參考 | w_i ∝ 1/σ_{trailing 60d, shift1}（walk-forward 可實作） |
| random_null | 地板 | Dirichlet 靜態權重 × 2000 → Sharpe 分佈（p5/p50/p95/max） |
| ex_post_optimal | 上界 | 該 split in-sample max-Sharpe simplex 權重（含 look-ahead） |

## Gate 序列

每關 valid 須贏 benchmark 才往下；test 只在最後對贏家評一次。

- **Stage 0** 基準 + 切分（✅ 完成）
- **Stage A1** Path A（序列單倉輪動 k=1，MultiTargetEnv + MaskablePPO）固定方向：supervised ∥ RL → GATE
- **Stage A2** Path A 開放方向（multi_longShort）→ 前置硬 gate：短訓 + trade-log 驗證 conditional mask 正確性
- **Stage B1** Path B（組合權重，新建 allocator）固定方向：supervised ∥ RL
- **Stage B2** Path B 開放方向
- **Final** 凍結 test 只評一次

## 誠實先驗

- 預期多數 cell NoGo；價值 = 用乾淨 test 把「模型配置 vs 啟發式」問清楚 + 補 saga 最大的洞（frozen test）。
- RL reward 需多次迭代調整（用戶提醒）。
- survivorship：池仍為今日存活集合，隨機子集只破「記憶特定贏家」不破「池本身偏誤」。
- 模型 ∥ 對照：supervised（GBDT/XGB 預測下期風險調整報酬 → 配權）∥ RL（PPO），並行對照。

## 前向凍結裁決紀錄（HH-774，append-only）

> 只追加、不改寫。每筆寫明日期與 issue；本節 commit 早於第一筆**凍結配方**重訓讀數。

### F1 — D1 W2 tilt（HistGBR，Path B 軟權重 tilt）凍結設定（2026-10-13，HH-786）

**研究讀數（對帳目標）**：`cae_alloc_012_frozen_test_v3.tsv` 的 PRIMARY 列（W=48、τ=1.5，test ≥ 2024-01，7 折 rolling，`closure.md:22`）：
tilt Sharpe **+0.6453**、等權 +0.5165、Δ **+0.1288**、fold 勝率 71%（5/7）。報告只有合計，沒有逐折值。

**輸入出處（本節 commit 之前已做，屬輸入驗證、不是凍結讀數，照實記錄）**：
- 研究讀的 `autoresearch/cross_asset_alloc/_a1_samples_v3.pkl`（gitignored 的 campaign 內快取，2026-06-16）**不在分享上**（MANIFEST 4443 筆無此檔），也不在草稿 §11.3。
- 它的來源是分享上的 `universal.npz`（pack，`file_sha256` `b514ab01…`，2026-09-14 打包；34 標的 `universal/<sym>_1day.{npy,txt}`，資料尾 equity 2026-06-15／crypto 2026-06-11，與 06-16 建檔時相同）。`sync_mirror --only universal.npz` 與 `--check --only universal.npz` 皆 0 missing／0 mismatch。
- 以研究碼（`alloc_a1_rl_proxy.get_samples('v3')`，V3 processor 109 特徵＋3 個橫斷面 rank）在鏡像上重建 → 跑 `alloc_b1_frozen.run(W=48, τ=1.5)` **當年配方逐字**：tilt +0.645271184272648／等權 +0.5165101519509623／Δ +0.12876103232168568／7 折／勝率 71.43%，**與 TSV 逐位元相同**。所以重建產物可當快照輸入（`sha256: null` ＋ `rebuilt_from`，F2 記 sha）。
- 這一步跑的是研究配方、不是凍結配方；凍結配方與它的差別只有下表「determinism」一列，預期讀數相同——容差因此**不依觀測值**定，依研究自己的 noise floor 定（見下）。

| 項 | 凍結值 | 理由 |
|---|---|---|
| 模型 | `HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=40, l2_regularization=1.0, random_state=0, early_stopping=False)` | 研究配方（`alloc_b1_frozen.py:51`）＋顯式關 early-stop |
| 樹數 | **200**（`max_iter`） | 研究 `early_stopping='auto'` 只在 n > 10000 時啟動；各折訓練列 767～870 → 研究實際就是 200 棵，`n_iter_` 在 F2 驗 |
| seed | `random_state=0` | 研究值 |
| determinism | `early_stopping=False`、環境 `OMP_NUM_THREADS=4` | HGB 沒有 `deterministic` 參數（母 issue 約定） |
| 函式庫 | scikit-learn **1.8.0**（S1 pin；重建逐位元復現證明與當年同行為） | HH-695：1.9.1 vs 1.8.0 差 14% |
| target | `fwd_radj`（方向化前瞻 H=20 bar 風險調整報酬） | 研究值 |
| 特徵 | V3 processor 109 欄（`proc.get_feature_columns()` 順序）＋ `rank_mom`／`rank_absmom`／`rank_vol`，共 112；rolling z-score（窗＝`max(window_sizes)`，causal） | 研究 `feat_cols + XS` |
| 列序 | `make_feature_samples` 的 (rebalance date, 標的) 產生序，未打亂 | 重建碼決定、可重現 |
| 配置 | 候選集內分數 z-score → `softmax(z/τ)`，τ=1.5；方向固定＝TSMOM L=120／H=20（equity long_only 且 mom>0 才合格、crypto long_short）；成本 crypto 2 bps／equity 10 bps | 研究冠軍配方 |
| 前向訓練窗 | 最後 **48** 個有 label 的 rebalance：**2023-10-22 → 2026-05-19**（796 列）。2026-06-08 那一期沒有 H=20 的前瞻 label，剔除 | 研究協定「每折只用其前 W=48 個 rebalance」；前向第一折就是緊接資料尾的那一折 |
| 重訓頻率 | **rolling：每 V=6 個 rebalance（6×H=20 union bar ≈ 120 曆日）重訓一次，每次用最近 48 個有 label 的 rebalance** | 母 issue「依研究的 rolling 協定寫死」；凍結的是**配方**，本段存的模型是協定下的第一個模型 |
| 特徵碼 pin | `code_hash` 涵蓋 `alloc_a1_rl_proxy.py`、`alloc_a1_features.py`、`alloc_a1_supervised.py`、`alloc_b1_supervised.py`、`alloc_b1_frozen.py`、`alloc_stage0.py`、`tsmom_scan.py`、`modules/processors/realtime_dataprocessor_v3.py`、`modules/params.py`、本段 entrypoint | 草稿 §4「特徵碼 pin 缺」 |

**關於 2024-01 之後的 test 面**：前向模型的訓練窗含 2024-01～2026-05，也就是當年 frozen test 期。這與研究協定一致（test 第 2～7 折本來就用 2024+ 的資料訓練），test 面已在 cae_012 讀過一次、不再做新裁決；本段對它只做對帳。若 HH-774 要求前向模型不得含 test 期資料，替代方案是改凍結 test 第 1 折的訓練窗（2021-05-25 → 2023-12-21）——那就不是研究協定下的前向模型，本段不採。

**凍結對帳**：當年面＝test ≥ 2024-01 的 7 折 rolling，同 fold、同成本、同 τ。每折以凍結配方在該折前 48 個 rebalance 擬合，讀該折的 **tilt Sharpe**（6 個 rebalance ≈ 120 日，`alloc_a1_supervised.sharpe`，年化 252）。等權腿與模型無關，所以逐折 tilt 差＝逐折 Δ 差。
「研究讀數」逐折欄＝當年配方逐字在重建產物上的逐折 tilt Sharpe（合計已與 TSV 逐位元相同，逐折是同一份計算）。
讀回的前向模型只驗 `n_iter_`、主要超參數與特徵數（同 E1／E3／E5a：前向模型的窗在 test 第 7 折之後，對帳驗的是配方）。

**對帳容差（tilt Sharpe）**：逐折 |差| ≤ **0.30**、|中位差| ≤ **0.10**、|Q1 差| ≤ **0.10**；另列合計 tilt Sharpe 與 Δ（只列）。
依據：研究的 GO 門檻是 Δ > noise floor **0.10**（cae_012 判定式）。凍結造成的中位／Q1 移動不得超過這個 floor；
單折只有 ~120 日，取 3 倍 floor。

### F2 — D1 重建與儀器復現（2026-10-13，HH-786）

- 重建：`forward_freeze_d1.py rebuild --datas ~/.cache/rlhf/Datas`。68 個 `universal/<sym>_1day.*` 成員逐檔對 MANIFEST 的 `universal.npz` members sha 全部相符；產物 `xasset_d1_samples_v3.pkl` sha256 **`f92479a106703b4c9c2cf437639a35410f99576de57b33dba8c710c4fde8218d`**（2393 列、149 個 rebalance 2018-05-01 → 2026-06-08、109 個 processor 特徵）。F1 前的探針也重建出同一個 sha，所以重建是可重現的。
- 儀器復現：`alloc_b1_frozen.run` 逐字在重建產物上，與 `cae_alloc_012_frozen_test_v3.tsv` 的 tilt／等權／Δ／勝率差全部 **0**。本檔的 rolling 迴圈以逐字配方重跑，與 `run()` 的合計差也全部 **0**（迴圈忠實）。
- 研究逐折讀數（逐字配方，逐折 tilt Sharpe；寫入 config `research_tilt_sharpe_by_fold`）：

| 折 | 訓練窗（48 rebalance） | 驗證窗（6 rebalance） | 訓練列 | n_iter_ | tilt | 等權 |
|---|---|---|---:|---:|---:|---:|
| 1 | 2021-05-25 → 2023-12-21 | 2024-01-10 → 2024-04-19 | 794 | 200 | +1.5106 | +1.7288 |
| 2 | 2021-09-22 → 2024-04-19 | 2024-05-09 → 2024-08-17 | 781 | 200 | −0.0720 | +0.0787 |
| 3 | 2022-01-20 → 2024-08-17 | 2024-09-06 → 2024-12-15 | 767 | 200 | +3.5257 | +2.5450 |
| 4 | 2022-05-20 → 2024-12-15 | 2025-01-04 → 2025-04-14 | 789 | 200 | −0.9549 | −1.0886 |
| 5 | 2022-09-17 → 2025-04-14 | 2025-05-04 → 2025-08-12 | 833 | 200 | −0.0413 | −0.2368 |
| 6 | 2023-01-15 → 2025-08-12 | 2025-09-01 → 2025-12-10 | 870 | 200 | +0.1510 | −0.5993 |
| 7 | 2023-05-15 → 2025-12-10 | 2025-12-30 → 2026-04-09 | 853 | 200 | +1.6230 | +1.4109 |

- 各折 `n_iter_` 都是 200，證實研究的 `early_stopping='auto'` 沒有啟動（訓練列 < 10000）。所以凍結配方（顯式 `early_stopping=False`、4 執行緒）與研究配方只差在形式上，**F1 的判準與容差一字不改**。
