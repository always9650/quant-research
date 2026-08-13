# PROMPT: Stage 2 — cell (Δ15, h15) DQfD 引導探索 + 三曝險臂（oracle_tolerance 後繼）

> 立案：2026-08-13（**定稿**——§8 七項已全數裁決，裁決紀錄見 §9；spec commit 入庫後開跑）。
> 前作：Stage 1 oracle tolerance map（spec `fc3ec54`、report `ebf9fec`、工具 merge `d0db5a0`，全部已在 autoresearch branch）。
> 開戰依據：Stage 1 交叉區 = {(Δ15, h15, τ0.6)} 依預登記條款 5 觸發——監督執行器 4/4 folds 正、F3/F4 過全套 econ gate 勝 always-long 3–4×、placebo/delay 雙否證器存活。

## 0. 新 session 必讀（context 重建，依序）

1. `reports/oracle_tolerance_map.md`（Stage 1 封口報告：§3 三代儀器迭代 + L-DH01/02/03 + §5 開戰登記）
2. `PROMPT_oracle_tolerance_explore.md` §3/§9（Stage 2 原始設計 + 八項裁決，含曝險幾何=三臂全測）
3. `autoresearch/baseline.md` BTC 段（冠軍 CLI：lr 3e-4 / clip 0.10 / vf 0.3 / ff 256 / dropout 0.2 / 3M steps / noES）
4. 本檔 §1 關鍵數字表（省去重算）

### 既有關鍵數字（皆已驗證，出處 = Stage 1 三 TSV，直接引用）

| 量 | 數值 | 出處 |
|---|---|---|
| cell (15,15) oracle premium | fold-med net +1,790 bps/day @1×（gross 2,230；trades ~5,800/fold） | premium_dh_grid.tsv |
| 監督執行器（τ0.6）net | F1 +8.4 / F2 +46.1 / **F3 +81.7** / **F4 +82.6** bps/day @1× | dh_exec_probe.tsv |
| 同 fold always-long | F1 +25.6 / F2 +67.1 / F3 +28.5 / F4 +21.7 | 同上 |
| 執行器 capture ratio | ~4.6%（82 / 1,790）——RL 上方空間的量尺 | 推導 |
| 執行器形態 | trades 277–864/fold（1.5–5/day）、long_share 0.60–0.70、holds ~hours、flat_share ≈0 | dh_exec_probe.tsv |
| gate 細節 | F3 p=0.01 conc 0.46；F4 p=0.000 conc 0.30；F1 conc 2.17（假象）；F2 輸 beta | 同上 |
| placebo 基線 | ≈ −80 bps/day（τ0.6 亂翻的成本地板；36 draws 34 負） | dh_exec_robustness.tsv |
| delay 保留 | delay15（一整 block）：F3 +93 / F4 +80 / F2 +39——hours 級訊號非邊界假象 | 同上 |
| Δ=1 對照 | 執行層全列深負（argmax −4,690；τ0.6 −514~+1）——saga 複現 | dh_exec_probe.tsv |
| cell (15,15) jitter | oracle 路徑 jit5 保留 0.60（fold-med）；執行器 delay15 見上 | premium_dh_grid.tsv |

### 紅線與 lessons（全沿用）

- **L-DH01**：oracle-derived 標籤的 AUC/CE 類讀數不可作 gate——一切裁決落 **P&L 執行直測**（本輪所有 gate 均為重放淨值）。
- L-RD-V2/V3：正讀數必配 always-long + circular-shift null + 歸因集中度（單月 ≥50% 棄）；eval 片段虛高（L-D09）→ 一切宣稱附全段重放。
- MCTS oracle 設計紅線：V* 不餵 value head、observation 零洩漏、V*/kline shaping 互斥。
- test 2022+ 凍結；不並行訓練；npy；worktree flag-gated 預設關；commit 分層 code/config/report。

## 1. 命題與定位

Stage 1 證明 cell (15,15) 存在「監督可捕捉、容錯充分」的通道（capture 4.6%）。Stage 2 問題：**DQfD 引導 + 受限 reward 工程的 RL，能否在同 cell 把 capture 拉高並在全段重放勝過規則 baseline？** 這是 saga 首次在「已證有訊號的操作點」上開 RL 訓練（歷次 NoGo 均為無訊號硬訓）。

## 2. 實驗矩陣（sequential，一次一訓練）

### 臂結構（per fold）

| 臂 | 內容 | 角色 |
|---|---|---|
| B0 | FLAT | 成本座標最優反應基線 |
| B1 | always-long | beta 對照 |
| B2 | **τ0.6 監督執行器**（Stage 1 原樣，凍結不重調） | 規則 baseline——RL 必須贏它才有存在意義 |
| A0 | 無注入 RL（same env/reward，純 PPO） | DQfD 消融對照 |
| A1 | DQfD RL（示範 = cell (15,15) 受限 oracle 軌跡） | 主臂 |

### 曝險幾何三臂（用戶 2026-08-12 裁決；套用於 A0/A1 的 env 配置）

| 幾何臂 | 配置 | 備註 |
|---|---|---|
| G1 低槓桿常數 | `trade.leverage` 固定 1–2×（宣告例外，非調參軸） | 主幾何臂，先跑 |
| G2 離散槓桿頭 | `single_longShort_leverage`，levels (1,2,5) | G1 有正結果才開 |
| G3 position_ratio | leverage 50× 不動、PR↓ 至有效曝險 ~1× | isolated margin 強平線不動——結構性 handicap 對照，G1 正結果後跑 |

> 預算控制：G2/G3 僅在 G1 的 A1 出現「勝 B2」訊號後展開；否則 G1 全滅即按結案條款收口。

### fold 順序

先 **F3 + F4**（訊號已證 folds，快速判生死）→ 任一勝 B2 → 補 F1 + F2 全 WF。

## 3. 工程設計（裁決後定形，細節見 §9）

- **env (Δ,h) 約束**：**15MIN env 資料頻率層實現**——cell (15,15) 在 15min TF 上退化為無約束（每 bar 一決策點、min-hold 自然滿足），零 env 修改；終局裁決會計 = 1min `replay_1x` 不變（§9-1）。
- **obs 對等性**：15min v5 cache（B2 同代碼路徑產生，逐欄相同）+ slide_window 20（§9-2）。
- **DQfD**：`MaskablePPOWithDemo` collect_rollouts 內 demo-action forcing（W=16 強制窗、p_start 0.02→0 線性退火至 1.5M）；學習端 env reward 更新（非模仿 loss）（§9-3）。
- **Reward 兩機制（預登記，不開放調參）**：①trade-level 結算 `raw_pnl_trade`；②potential-based shaping：Φ = 𝟙[有倉]·σ̂/σ̄，σ̂ = B2 同管線 GBDT 幅度回歸，c=0.0003（Ng 定理保最優解不變；V* 不入 obs/value head）（§9-5）。
- **選模/監控**：eval = argmax 全 valid 重放（`total_assets` + min_trades 50）；熵記錄不干預（§9-4）。

## 4. 預登記預測（定稿鎖定，2026-08-13）

1. A0（無注入）複現 saga：FLAT 點質量或交易即破產，capture ≈0。
2. A1 訓練期指標顯著優於 A0（示範注入至少改變學習動態）。
3. **主賭注**：A1 全段重放 net——押 A1 落在 (B0, B2] 區間（正但不勝規則 baseline）；若任一 fold A1 > B2 且過全套 null/集中度 → saga 首個 RL 正結果，立即擴 G2/G3+全 WF。
4. G3（handicap 臂）若與 G1 終態無差 → 清算幾何非 binding 的直接證據（isolated margin 假說反證）。
5. 結案條款：G1 的 A0/A1 於 F3/F4 全滅（無一勝 B2）→ Stage 2 以「DQfD 在已證訊號操作點仍不敵監督規則」結案，B2 升格為 saga 最終部署候選（與 R-CT01/R-DC01 並列），campaign 收口。

## 5. 產出

- `reports/stage2_dqfd_cell1515.md` + `stage2_results.tsv`（臂×fold×幾何全表）
- 工具：env (Δ,h) 約束 flag、DQfD 注入管線、trade-level reward、V̂ shaping（全 flag-gated 預設關）
- checkpoints `saved_models/s2_{geom}_{arm}_{fold}/`

## 6. 成本估算（草案）

G1：2 folds × 2 RL 臂 × ~2.5 hr ≈ 10 hr 訓練 + 重放/報告 ≈ 1.5 天。G2/G3 條件展開各 +½ 天。B2 重放即 Stage 1 產物（零成本）。

## 7. 紀律

§0 紅線全沿用；30 分鐘背景監控節奏；引用數字以 TSV 為準；報告同步 research_tree.md；memory 索引一行。

## 8. 立案討論待決清單（已全數裁決 → 裁決紀錄與依據見 §9）

1. **env 約束實作層**：action mask（決策點+min-hold 鎖 hold）vs env step 內部 gating——與既有 Rule A/C mask 的組合方式。→ **§9-1**
2. **obs 方案**：15min v5 cache（B2 對等）vs 1min+MTF——資訊集不得劣於 B2 為硬條件。→ **§9-2**
3. DQfD 注入機制（off-policy 修正 vs demo-as-env-reset vs BC warm-start 三選）與退火 schedule。→ **§9-3**
4. 塌縮護欄參數與 eval 節奏。→ **§9-4**
5. V̂ 幅度頭來源與 shaping γ-位勢式具體形。→ **§9-5**
6. G1 槓桿常數值與 position_ratio 配套。→ **§9-6**
7. 預登記預測定稿 + Go/NoGo 門檻數值。→ **§9-7**

## 9. 立案裁決紀錄（2026-08-13 定稿；全部經 codebase 實測驗證）

### 9-1 env 約束實作層 = **資料頻率層（15MIN env），零 env 修改**

- 關鍵洞察：(Δ15, h15) 在 15min TF 上**退化為無約束**——每 bar 一個決策點（≡Δ=15min）、
  變更後下一決策點自然距離 ≥15min（≡h=15min）。不需要決策點 mask、不需要 min-hold 鎖
  （`trade.min_holding_period` mask 已存在，保持 0 不啟用）。
- 可行性實測：`data.kline_freq` Literal 原生含 `15MIN`（params.py:332）；npy stem 解析為
  `BTCUSDT_15min_v5`（load_data.py:311）；`_resolve_npy_suffix` v5→`_v5` ✓。
- 臂間會計對等（與 Stage 1 裁決儀同座標）：`settlement_times: []`（Rule A/C 不觸發）、
  `enable_funding_rate: false`（Stage 1 重放無 funding；預設 true 須顯式關）、
  `trading_cost: 0.0007`（= Stage 1 taker 7 bps/side；預設 0.0005 須顯式改；
  slippage_rate 實測不入帳——account.py 僅用 trading_cost_rate）。
- **終局裁決會計不變 = 1min `replay_1x`**（§9-7）；訓練 env 的 15min 會計只是學習載體。
- 廣義 (Δ,h) flag-gated mask 層（其他 cells 用）不在本 Stage 範圍——cell (15,15) 恰為退化情形。

### 9-2 obs = **15min v5 cache，與 B2 逐欄相同（嚴格對等）**

- 產物 `Datas/BTCUSDT_15min_v5.npy`(+.txt)：**同 B2 代碼路徑**產生——
  `load_dev_ohlcv()`（dev <2022-01-01，test 物理隔離）→ 15min resample →
  `build_v5()`（v5 全特徵、volume on、hour/minute off、mtf off；
  `sequence_joint_probe_wf.py` 同函式）。特徵集與 B2 GBDT 輸入逐欄一致。
- RL obs = 上述特徵的 `slide_window: 20` 序列（B2 資訊集的 superset）+ position state；
  `run.fit_model: Tw_Daily`（drop_column=[]——BTCUSDT 預設剔除 BB_Width_{100,50,20}
  會使 obs ⊂ B2，違反硬條件）。
- fold 切分：以 15min cache bar 數重算各 fold `train_valid_split_rate`
  （fold_calc 步驟，valid 起點正落 `wf_folds.json` 邊界；1min 版 rate 不可沿用）。

### 9-3 DQfD 注入 = **collect_rollouts 內 demo-action forcing（window 式）+ 線性退火**

- 三選裁決：採「demo 驅動 env 產真實 (s,a,r,s') 混入 rollout」——
  ①非 BC warm-start（模仿 loss 紅線：學習端只吃 env reward）；
  ②非 off-policy replay（MaskablePPO 無 replay buffer，強行修正引入新失效面）；
  ③實作為 `MaskablePPOWithDemo` subclass，覆寫 `collect_rollouts`
  （前例 = `MaskablePPOWithAux`，sb3_contrib 2.7.1 對齊、bar_idx 追蹤基建可重用）。
- 強制窗機制：非強制狀態下每 step 以 p_start 進入長 **W=16 bars（4 hr）** 的強制窗——
  覆蓋 oracle (15,15) med 持有（~3 blocks）的**完整進出場段**，保證 demo 段含成交
  的 trade-level reward；強制步 action = demo target（bar ts 查表）、
  `old_log_prob = log π_θ(a_demo|s)`（視為自 policy 取樣，PPO ratio 起點 = 1）。
- 退火 schedule（預登記，不開放調參）：p_start = **0.02 → 0 線性於 [0, 1.5M] steps**
  （初始強制佔比 ≈ 0.02·16/(1+0.02·16) ≈ 24%；1.5M 後純 on-policy）。
- demo 來源：Stage 1 `solve_dh`（51 單元測試含 brute-force 金標準）於 fold train 段
  1min r 解 (15,15) → 展開 1min grid → 以 15min bar ts 取樣 → per-fold parquet。
  紅線：V* 值不落 obs / value head；demo 只作行為端。

### 9-4 護欄與 eval

- eval = `MaskableEvalCallback` **argmax 全 valid**（`valid_segment_ratio: 1.0`、
  `n_eval_episodes: 1`、`eval_hysteresis_n: 0.0`）——target-state 語義下 policy 本身
  就是執行器，選模座標與終局讀數同座標（遲滯執行器降為 §9-7 robustness 欄）。
- `evaluation_interval: 5`（L-EP01 建議；eval_freq = 5×16384 ≈ 82k → ~36 evals/3M）。
- 選模：`metric_for_best_model: total_assets` + `best_model_min_trades: 50`
  （raw PnL reward 與 assets 同向；min_trades 防 0-trade Hold checkpoint，L-V01）。
- checkpoint：`enable_checkpoint: true`、`checkpoint_interval: 163840`（10×n_steps，~18 顆）。
- 熵護欄 = **記錄不干預**（L-EP01：崩潰=時鐘非門，硬地板=延長放血）；`ent_coef: 0.05`
  冠軍值；`enable_earlystop: false`。
- 已知風險記錄：15min 下 3M steps ≈ 25 epochs over ~118k bars（F3），過擬合以
  best-model-on-valid 承接，僅監控不加軸。

### 9-5 V̂ 幅度頭 = **B2 同管線 GBDT 幅度回歸（offline 物化）**；shaping 位勢式定形

- 裁決：`HistGradientBoostingRegressor`（B2 同 15min v5 特徵、同 fold train-only）
  擬合 |下一 15min block return| → per-bar σ̂，物化 per-fold 檔案；
  **不**重用 v3 1min 網路 MSE 臂（管線不同；幅度可擬合的資產已由同特徵 GBDT 承接）。
- 位勢式：Φ_t = 𝟙[pos_t ≠ 0] · σ̂_t / σ̄_train；r_shape = c·(γ·Φ_{t+1} − Φ_t)，
  γ = ppo.gamma = 0.99，**c = 0.0003**（≈ 典型 B2 單筆 trade reward ~3e-3 的 10%；
  預登記常數非調參軸）。σ̂ 僅入 reward、**不入 obs**（obs 對等性維持逐欄 = B2）。
- base reward 機制①：新 feedback `raw_pnl_trade`（flag-gated，registry 新增）——
  僅於 `is_complete_trade`（平倉/翻轉）結算該筆 realized net PnL / initial_balance，
  其餘步 0；閒置 hold 0。Ng 位勢定理保最優解不變；V*/kline shaping 互斥紅線 ✓
  （feedback_type 唯一、kline 不啟用）。
- **兩機制同時作用於 A0 與 A1**（reward 屬 env 設計非臂差異；A0/A1 唯一差 = demo 注入）。

### 9-6 G1 = **leverage 1.0 × position_ratio 1.0**

- 1×（非 2×）：與 Stage 1 全部 bps/day@1× 座標嚴格同座標，B2/oracle 對照零換算。
- `position_ratio: 0.99`（**實作修正 2026-08-13**：1.0 因 notional+fee > cash 使開倉
  永遠失敗——smoke 實測 Safety Override Rate=1.0/0 trades；0.99 留手續費餘裕。裁決儀
  取 sign(position) 重放 1×，env 曝險比例不影響讀數）；`margin_mode`
  沿預設 isolated（1× 下強平物理不可觸發，無行為差）；`initial_balance` 沿預設。
- leverage_off_limits 例外沿前作 spec §9-1 用戶裁決（三臂固定配置，非連續調參軸）。

### 9-7 Go/NoGo 門檻（預登記數值）

- **讀數儀 `s2_arm_replay`**：checkpoint policy 於 fold valid 全段 deterministic argmax
  rollout（masked）→ 倉位序列（bar t 決策持有於 bar t+1，同 env 語義）→ **1min
  `replay_1x`（taker 7 bps/side）** → net bps/day + 全套 gate。primary = best-model
  checkpoint；final model 同表 robustness 欄（L-D09：宣稱附全段重放）。
- **fold-win(A, F)** := net_A > net_B2(F)（F3 +81.7 / F4 +82.6，dh_exec_probe.tsv）
  ∩ econ gate（net>0 ∩ trades≥50 ∩ shift-null p<0.05 ∩ 單月集中度<0.50）
  ∩ net_A > always-long(F)（F3 +28.5 / F4 +21.7）。
- **擴展條款**：A1 於 {F3, F4} 取得 ≥1 個 fold-win → 先 seed 複製（加跑 {123, 0}；
  含原 seed 42 須 ≥2/3 seeds 維持 fold-win）→ 通過才開 G2/G3 + F1/F2 全 WF。
- **結案條款**：A0 與 A1 於 F3、F4 皆無 fold-win → Stage 2 依 §4 預測 5 結案，
  B2 升格 saga 部署候選（與 R-CT01/R-DC01 並列）。
- 記錄欄（非 gate）：capture ratio（net/1,790）、A1−A0 差（DQfD 效果）、
  A1 是否落 (B0, B2]（§4 主賭注）、遲滯 τ0.6 執行器重放。
