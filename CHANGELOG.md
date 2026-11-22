# CHANGELOG — RLHF_Quant 研究平台

平台 = `modules/`、`configs/`、可重用 `tools/`、資料契約。版本跟著 `PLATFORM_VERSION`（SemVer）。
每條 lesson 記錄它在哪個平台版本下成立；儀器修正必在此留痕，讓 Librarian 能查「哪些 lesson 用過這個儀器」。

規則：
- **MAJOR**：資料契約或 observation 定義改變（既有 lesson 需重看）
- **MINOR**：新增儀器 / 模組，向後相容
- **PATCH**：bug 修正（列出受影響儀器與可能失效的 lesson ID）

## 1.14.13 — 2026-11-22

公開版盲審 r11（HH-2350）。PATCH：修 `tools/compare_runs.py` 選最佳步的方向；預設 `--metric-for-best sharpe` 行為不變。

- **`compare_runs --metric-for-best drawdown` 選錯最佳步**：選最佳步一律取 `max`，而 `--metric-for-best` 的 choices 含 `drawdown`，
  傳 drawdown 會選到回撤**最大**的一步。改成依指標方向取 `max`／`min`（新增 `pick_best_step()`）。
  方向定義從 `modules/callback.py` 的 `_MINIMIZE_METRICS` 搬到無相依的 `modules/metric_direction.py`，
  `callback.py` 改為 import 同一份（訓練端 best-model 行為不變），兩邊不會再漂移。
  `sharpe`／`sortino`／`cagr`／`winrate` 仍取 `max`、平手取第一步，與舊版逐位相同（測試釘住）。
  受影響儀器：`compare_runs`（只有 `--metric-for-best drawdown`）。受影響 lesson：無——repo 內沒有任何 campaign 以 drawdown 呼叫過 compare_runs
- **README 覆蓋率改成不會過時的寫法**：`modules/` 改寫「CI 以 `pyproject.toml` 的 `fail_under` 擋」並指向量測指令，
  不再寫日期與小數（原「50.7 %（2026-11-19）」已過時）；`tools/` 同樣拿掉「3.95 %（2026-11-21）」
- **README hash 說法一致**（HH-2336 的 PR #138 LOW）：「~90」改確數 90；1.0.0 之前的例外列出兩個
  （`well_frozen1`、`tw_stock_daytrading_operator` 的 `gap_v3` 重跑），campaign 檔案表指向同一段

## 1.14.12 — 2026-11-22

公開版盲審 r10（HH-2347）：只改 README，無行為變更。PATCH（沒有 lesson 受影響；`modules/`、`configs/` 未動）。

- **code hash 主張改成實際範圍**：README 原寫「每個結果都記 platform version、code hash、data hash」（四處）。
  實測 103 個 `campaign.yaml` 都有 `platform_version`；逐 trial 的 `code_hash`／`data_manifest_hash`（T0 schema，1.0.0 起）
  只在 platform 1.5.0 以後的 13 個 campaign（`t0/*.yaml` 或結果檔欄位）；之前約 90 個 campaign 只有 `<1.0.0 (<commit>)`。
  凍結研究紀錄未改
- **`configs/btcusdt_1day.yaml` 只走 PostgreSQL**：沒有 `Datas/BTCUSDT_1day_v4.npy` 時退回 SQL 只拿到原始 K 線，
  第一次 `reset()` 報 `_data_array width (0) != total_feature_dim (91)`；README 寫明要加 `--data.enable_data_process true`
  （不改載入行為：快取缺檔時自動改走執行期特徵，會讓同一份 config 在不同機器上默默產生不同的特徵路徑）
- README 首屏加 5 格流程圖（提案 → 規則檢查 → 訓練 → `compare_runs.decide()` → 結果紀錄），每格指向本 repo 的檔案，
  並註明規則檢查的程式化版本在 quant-research-agents 的 `hpo/proposal.py`

## 1.14.11 — 2026-11-22

公開版盲審 r9（HH-2341）：文件與 docstring 修正，無行為變更。PATCH（`modules/device.py` 只改 docstring；沒有 lesson 受影響）。

- `modules/device.py` docstring：裝置順序直接寫明（CUDA → MPS → CPU），不再引用公開版沒有的 CLAUDE.md；
  float64 在 MPS 失敗的例子改為一般性描述（原例 auxiliary-target lookup 實際回傳 float32，`modules/aux_value_head.py:152`（`AuxOracleLoader.lookup`）；HH-2336 LOW）
- `tests/README.md`：`tools/` 覆蓋率指令改成與 `.github/workflows/ci.yml` 相同的 `--skip-covered --fail-under=3.5`（防退步地板），
  拿掉「只回報、不設門檻」
- `autoresearch/btcusdt_1min/reports/bug_summary.md`：`bug_001.md`／`bug_002.md`／`analysis_risk_adjusted_learnability.md`
  從未存在，連結改成文字「當時未另寫報告」
- `autoresearch/btcusdt_1min/reports/bug_003.md`：加路徑註記（`modules/trading_environment.py` → `modules/env/base_trading_env.py`），
  兩條相對連結的層數修正（原本少一層 `../`）

## 1.14.10 — 2026-11-21

公開版盲審 r8（HH-2331）：`compare_runs` 可測、device 選擇、`psql_db` 必填、tune 搜尋設定改為 config、tools 覆蓋率防退步。PATCH。

- **`tools/compare_runs.py` 沒有 tensorboard 就 import 失敗（bug）**：檔頭的 `EventAccumulator` import 移進 `read_run()`，
  純函式與 `--help` 不再需要訓練堆疊。新增 `tests/test_compare_runs.py`：`standardized_delta`（含 `|base| < EPS`）、
  `compute_improvement`（drawdown 取負號、缺欄位略過）、`decide` 的 Keep／Noise／Refine 在 noise floor 兩側與剛好等於時、
  門檻不低於 0.05、`n_trials_lt_3` 分支；沒有 tensorboard 也能 `--help`；真的 tfevents 檔在最佳 Sharpe 步讀值
- **device（行為變更）**：新增 `modules/device.py` 的 `select_device()`，`run.device`（`auto`／`cuda`／`mps`／`cpu`，預設 `auto`）：
  `auto` = cuda → mps → cpu；指定的後端不存在就 raise。`modules/train.py` 建模型與載入模型兩處都改用它（原本只判 cuda／cpu）。
  **Apple 機器上 `auto` 改選 MPS**：1.14.9（含）以前的 mac 讀數是 CPU 訓練的，要逐 bit 重現用 `--run.device cpu`。
  MPS 不支援 float64 張量（SB3 本身也不會自動選 MPS），把 float64 陣列搬上 device 的擴充要用 `cpu`；說明在 `modules/device.py` docstring。
  `tools/device_bench` 的 CPU 對照組原本只設 `CUDA_VISIBLE_DEVICES=""`（關不掉 MPS），改為另帶 `--run.device cpu`
- **`psql_db` 必填（行為變更）**：移除 `modules/db.py` 的 `DEFAULT_DB` 與 `modules/load_data.py` 的內建庫名；五個連線變數
  （`REQUIRED_ENV`）缺任一即 raise 並列出缺的名稱。**升級前 `.env` 要有 `psql_db`**，否則 DB 載入在連線前就報錯
- **tune 搜尋設定改為 config 欄位**：`run.tune_n_trials`（預設 50，原本寫死）、`run.tune_learning_rate_min`／`max`
  （預設 1e-4～1e-3，原本寫死 1e-6～1e-5）。預設依 `autoresearch/baseline.md` A-1：冠軍 3e-4 在範圍內、Network3 T012 的 5e-5 癱瘓點在範圍外。
  不合法的設定由 `check_tune_search` 在載入資料前報錯（`main.py` 與 `run_tune` 都檢查）
- **CI：`tools/` 覆蓋率加防退步門檻** `--fail-under=3.5`（CI 等價指令實測 3.95 %）；只防退步，不追數字
- README 頂端加 agent 程式的直接連結（`hpo/proposal.py`、`hpo/loop.py`、真模型執行紀錄與其重播測試）
- **影響範圍**：`--run.mode tune` 的搜尋空間與 1.14.9 不同（舊 study 的 learning_rate 分佈不可直接比較）；Apple 機器上的
  `train`／`evaluate`／`retrain` 預設 device 由 CPU 變 MPS。CUDA 機器與 `--run.device cpu` 的讀數不變。沒有 lesson 依賴舊的 tune 範圍
  （`docs/hyperparameters.md` 已註明舊範圍過時、不可據以下結論）

## 1.14.9 — 2026-11-21

公開版盲審 r7（HH-2323／HH-2325）：tune 的 trial 評估觸發（致命）、剪枝暖機、未知 `feedback_type`、搜尋空間。PATCH。

- **`main.py` 在建立 `DataLoader` 前就做 tune 的評估檢查**（審核 HH-2326 MEDIUM）：評估不到的設定不必先付完整的資料載入時間或連 DB 才看到建議值；`run_tune` 開頭的檢查保留。測試：`test_main_rejects_unreachable_tune_before_loading_data`
- **trial 評估不到（bug，致命）**：每個 trial 只訓練 `total_timesteps / 20` 步，PPO 進位到整個 rollout（`n_steps × n_envs`），
  評估在 `evaluation_interval × n_steps × n_envs` 步才觸發；到不了就沒有分數，trial 一律 `FAIL`。`run_tune` 改在準備資料前呼叫
  `check_trial_reaches_eval`，評估不到就 raise `ValueError`，訊息給出剛好評估得到的 `--ppo.total_timesteps` 與 `--run.evaluation_interval`。
  以真的 `MaskableEvalCallback._on_step` 逐一驗證 `configs/` 全部 20 個 profile：評估不到的是 6 個（`btcusdt_12hour`、`btcusdt_1day`、
  `btcusdt_1min_p0v2`、`btcusdt_6hour`、`btcusdt_1min_s4`、`btcusdt_1min_s5`）；3M 步、interval 10 的 profile 剛好在最後一個 rollout 評估一次。
  README 的 tune 範例改為 `--run.evaluation_interval 1`（有測試鎖住）
- **剪枝暖機（bug）**：`MedianPruner(n_warmup_steps=0.3 × total_timesteps)` 比 trial 本身（`0.05 ×`）還長，剪枝從未發生。
  改為 `0.3 × trial 步數`、`interval_steps` 為其 10 %、至少 1（`pruner_warmup`）
- **未知 `feedback_type`（bug）**：`make_expert_feedback` 原本靜默退回 `kline`，改 raise `ValueError` 並列出支援的名稱；`configs/` 的值全部在註冊表內
- **搜尋空間**：六個 `expert_reward_weight_*` 只在 `kline`／`combined`／`combined_sortino` 下搜尋（其他類型不讀它們，原本是白搜的維度）
- **trial 參數寫回**：trial 期間把搜尋值寫進共用的 `trainer.hp`，結束（含崩潰、剪枝）後還原。不用副本：環境的 reward 模組
  （`modules/feedback/kline.py`）每一步讀建立時拿到的那個 hp 物件，副本上的權重到不了環境（`docs/hyperparameters.md` 規則 10）
- 文件：`docs/hyperparameters.md` 規則 7～10；README 的 Optuna 對照移到 `docs/optuna-comparison.md`；
  `autoresearch/program.md`、`debug_program.md` 加英文摘要；`debug_program.md` 補 `bug_log.tsv` 的 `fix_result` 定義
- **影響範圍：只有 `--run.mode tune`**；`train`／`retrain`／`evaluate` 的讀數不變。1.14.8（含）以前，500,000 步的 profile 跑 tune 時
  每個 trial 都是 `FAIL`，且剪枝從未發生——那段期間的 tune 輸出不能當作搜尋結果。`autoresearch/lessons.yaml` 沒有引用 tune／Optuna 讀數的 lesson（2026-11-21 grep 確認）
- 測試：`tests/test_tune_eval_reachability.py`（新）；`tests/test_tune_retrain_scoring.py`、`tests/test_tuned_params_roundtrip.py` 更新

## 1.14.8 — 2026-11-20

每日清掃（HH-2267，PR #125 審核 HH-2266 殘餘 LOW）：tune 全數失敗時的錯誤訊息。

- **`run_tune` 沒有任何 `COMPLETE` trial 時（例如 50 個全部崩潰）**：原本由 `study.best_trial` 拋 optuna 的
  `ValueError("No trials are completed yet.")`，看不出是全數崩潰。改為先檢查前 N 名，空的就 raise `RuntimeError`，
  列出各狀態的 trial 數（`FAIL=50` 等）與第一個 `FAIL` trial 的 `user_attrs["error"]` 末段（新 `_no_completed_trials_error`）；
  `best_params.json` 照舊不寫。最佳 trial 改取前 N 名第一個（單目標下與 `study.best_trial` 相同）
- 不影響任何讀數或 lesson：只改「本來就會失敗」的路徑的例外型別與訊息
- 測試：`test_run_tune_all_trials_failed_raises_clear_error`、`test_no_completed_trials_error_counts_states`

## 1.14.7 — 2026-11-19

公開版盲審 r3 致命修正（HH-2274）：retrain 靜默丟掉 tune 調出的參數與 seed。

- **retrain 沒用到調出的參數（bug）**：Optuna 存裸名稱（`learning_rate`），`_params_to_namespace` 把它變成 dest `learning_rate`，
  而 `Hyperparameters.from_args` 只讀 `{section}__{field}`——11 個調出的參數全部被丟掉。改為依欄位反查唯一區段
  （新 `_tuned_param_dest`；也接受 `section.field`），對不到欄位的 key raise `ValueError`
- **retrain 每個 seed 都是 42（bug）**：seed 寫到 `ppo__seed`，但 `seed` 在 `RunConfig`；`from_args` 不讀 → 全部 `run.seed=42`。改寫 `run__seed`
- **`Hyperparameters` 讀寫不對稱**：只有 `__getattr__` 代理，`hp.learning_rate = x` 在 `Hyperparameters` 上長出影子屬性，
  扁平讀取拿到新值、`hp.ppo.learning_rate` 仍是舊值。新增對稱的 `__setattr__`（寫進唯一擁有該欄位的區段；未知或歧義名稱 raise），
  與 `field_section()`。tune 的 trial 本來就讀扁平名稱，所以 tune 本身的讀數不受影響
- `run_retrain` 載入 `best_params.json` 後先驗證每組候選的 key，任何一組對不到就在訓練前失敗
- `run_retrain` 的 per-seed `model_dir` 改以 `hp.model_dir` 判斷（原本判斷 `hp_seed.model_dir` 卻拼接 `hp.model_dir`）
- 測試：`tests/test_tuned_params_roundtrip.py`（14，在 1.14.6 上 12 條失敗）；`test_run_retrain_uses_real_metrics_and_records_failures`
  改用真的 `Hyperparameters`，分數以 retrain 實際拿到的 `(ppo.learning_rate, run.seed)` 查表
- 文件：`docs/hyperparameters.md` 規則 6 與「搜尋空間」（`learning_rate` 1e-6～1e-5 的來源與它和 baseline 的矛盾）、README
- **受影響的過去輸出**（只記錄，不改任何已凍結的裁決）：
  - `f470693`（2026-03-26，巢狀 `Hyperparameters` 重構）起到本版：每一份 `retrain_results.json` 的所有候選組都是同一組預設參數＋`seed=42`，
    組間差異只來自非決定性；1.14.6 之前分數又寫死 0.0／-1.0。這段期間的 retrain 輸出沒有任何資訊量
  - `f470693` 之前（扁平 `Hyperparameters`）：retrain 帶入 5 個 PPO 參數與 seed，但沒有帶入 6 個 `expert_reward_weight_*`，分數同樣寫死
  - repo 內沒有任何 campaign、lesson、`baseline.md` 條目引用 retrain 的排名或 `best_params.json`（`autoresearch/` 全文搜尋無命中），故無 lesson 失效
  - 受影響儀器：`main.py --run.mode retrain`；`modules/` 的 `code_hash` 會改變

## 1.14.6 — 2026-11-19

公開版盲審 r2 修正（HH-2264）：tune／retrain 的分數不再有寫死值或哨兵值、DB URL 統一、`main.py --help` 免訓練依賴、coverage 範圍。

- **retrain 分數寫死 0.0（bug）**：`run_retrain` 每個 seed 原本成功記 `0.0`、失敗記 `-1.0` 再依 `mean_score` 排序，
  多 seed 檢驗等於沒做。改為讀 `trainer.eval_ctx.best_metric`（`metric_for_best_model` 的最佳驗證值，與 `SaveBestModelCallback` 同一個數）；
  失敗或沒有任何評估完成的 seed 記 `null`＋traceback、不計入平均；排序為「全部完成 > 部分失敗 > 全部失敗」，同組內依平均。
  `retrain_results.json` 改為 `{"metric", "n_seeds", "results": [...]}`，每組多 `n_ok`／`n_failed`／`errors`
- **tune 崩潰 trial 拿 `-1.0`（bug）**：`modules/tuning.py` 的 `objective` 改為記 traceback（`trial.user_attrs["error"]`）後重新拋出，
  `run_tune` 以 `study.optimize(catch=(Exception,))` 標成 `FAIL`、搜尋繼續；沒有評估完成的 trial 同樣 `FAIL`。剪枝維持 `PRUNED`
- **tune 只存一組候選（bug）**：`study.best_trials` 是 Pareto 前緣，單目標只有一個 trial；改為取 `COMPLETE` trial 依分數前 5 名（`_top_completed_trials`）
- **DB URL**：`modules/db.py` 新增 `build_db_url()`／`make_engine()`（`sqlalchemy.engine.URL.create`），`get_engine()` 與
  `load_data.DataLoader._connect_db` 共用；密碼含 `@ : / %` 不再拼壞。環境變數名稱不變
- **`main.py`**：訓練依賴（torch、SB3、DB）移到參數解析與模式檢查之後，`--help` 只需參數解析器；`Fit_Model.yaml` 以 `main.py` 所在目錄定位
- **coverage 範圍**：`[tool.coverage.run] source` 加入 `tools`（排除測試檔與 kronos_vendor）；`fail_under` 只套 `modules/`（48 → 50），`tools/` 只回報。
  CI 拆成兩段 `coverage report`；README 寫明「`autoresearch/<campaign>/tools/` 是凍結研究紀錄、不測試、不量測」
- `tools/universal_probe/loso_probe.py`：無效的 `# noqa: E402（Barber–Agakov）` 改為有效 noqa，說明移到上一行（只改註解）
- 測試：`tests/test_tune_retrain_scoring.py`（11）、`tests/test_db_url.py`（8）、`tests/test_main_entry.py`（6）。
  `modules/` 行覆蓋率 48.6 % → 50.7 %，`tools/` 3.7 %
- 受影響儀器：`main.py --run.mode tune|retrain`。既有 `retrain_results.json` 的分數全是 0.0／-1.0，不可作為任何結論的依據；
  repo 內沒有 campaign 或 lesson 引用 retrain 的排序，故無 lesson 失效。`modules/` 的 `code_hash` 會改變

## 1.14.5 — 2026-11-19

`[追補]` HH-2235（PR #123 審核 HH-2234 的 LOW）：env 讀進場時間不再靜默退回 `None`。

- `modules/env/base_trading_env.py` 的 `_get_valid_actions`／`_get_valid_targets` 改直接讀 `Broker.entry_datetime`，
  取代 `getattr(..., 'entry_datetime', None)`——屬性若再改名會直接拋 `AttributeError`，不會默默關掉當沖／隔夜遮罩
- `tests/test_env.py` 新增 `test_mask_receives_broker_entry_datetime`：無倉時遮罩拿到 `None`、持倉後拿到 `Broker.entry_datetime`
  （已驗證：把讀取改回錯名 `getattr` 時此測試失敗）
- 受影響儀器：無（現行屬性名正確，讀數不變）；不影響任何 lesson。`modules/` 的 `code_hash` 會改變

## 1.14.4 — 2026-11-18

平台核心單元測試第 2 段＋行為不變的重構（不改任何計算結果）。

- 新增合成資料測試（不讀 `Datas/`、不連 DB），每個測試引用規則所在段落：
  - `tests/test_env.py`：`SingleTargetEnv` 的 reset／step 不變量、動作遮罩、truncated／terminated（`docs/action_space.md`「Episode 生命週期」§E1–§E4，新增）
  - `tests/test_processors.py`：V1／V2／V3 的輸出形狀、無 NaN／inf、可重現，以及兩種 look-ahead 檢查（截斷未來列、擾動未來價格）（`docs/processors.md`「輸出契約」§P1–§P2，新增）
  - `tests/test_performance_metrics.py`：年化因子、CAGR／回撤／Ulcer、比率上限、交易配對與勝率、方向診斷與 reward–return 相關的例外路徑（`docs/performance_metrics.md`，新增）
- 重構（先有上面的測試再改；同一組 112 個具名測試重構前後逐條相同）：
  - `AccountManager` 新增唯讀 `average_buy_price`、`average_short_price`、`isolated_margin`；`Broker` 不再讀 `account._pos`
  - `Broker` 新增 `entry_datetime`（唯讀）、`liquidation_price()`、`is_settlement_bar()`、`open_amount()`，取代 `_isolated_liq_price`、`_is_settlement_bar`、`_calc_amount`（舊名移除；repo 內沒有其他呼叫者）；env 改讀 `entry_datetime`
  - 破產判斷抽成 `modules/broker.py` 的 `is_bankrupt_state()`，`is_bankrupt` 與 `account_state` 共用
  - `is_settlement_bar` 只接 `AttributeError`／`TypeError`／`ValueError` 並記 warning；reward–return spearman 只接 `ValueError`／`FloatingPointError` 並記 warning。其餘例外不再被吞成預設值——正常輸入下讀數不變，只有原本會被默默吞掉的程式錯誤現在會往外拋
- 覆蓋率門檻 `fail_under` 34 → 48（CI 指令實測 48.6 %，295 passed／4 skipped）
- 受影響儀器：無（不改變任何訓練、評估或研究讀數）；不影響任何 lesson。`modules/` 的 `code_hash` 會改變

## 1.14.3 — 2026-11-18

相依宣告、lint 與版本號（不改任何計算）。

- `pyproject.toml`：
  - 直接 import 卻只靠間接相依帶進來的套件補進 `dependencies`：`sqlalchemy`、`matplotlib`、`joblib`、`pyarrow`。
    `pyarrow` 判為必要相依：`modules/aux_value_head.py`、`modules/maskable_ppo_with_demo.py` 雖是函式內 lazy import，
    但 parquet 是 oracle 訊號／demo 表的交換格式，`modules/` 另有 5 檔與約 90 支 `tools/` 經 `pandas.read_parquet` 使用
  - 研究工具專用套件改為 dependency group：`research`（psutil、seaborn、xgboost）、`fetch`（requests、yfinance）、
    `asr`（openai-whisper、opencc）。`uv.lock` 只新增套件，既有套件版本不變
  - `version` 改為與 `PLATFORM_VERSION` 一致（由 0.1.0 改為 1.14.3）；`PLATFORM_VERSION` 仍是唯一正本，兩者一起 bump
- ruff 只對 `modules/`、`tests/` 加開 `F401`（未使用的 import）、`F841`（未使用的區域變數）、`B023`（迴圈變數被閉包捕捉）。
  `B023` 沒有命中；修掉 37 個未使用的 import 與 3 個未使用的變數（`action_masks.get_forbidden_actions` 的 `same_day`、
  `arg_parser._add_field_arg` 的 `is_optional`、`DataAugmentation._time_shift` 的 `new_index`），都沒有副作用，也沒有其他檔案 re-export 這些名字
- 新增 `tests/test_project_metadata.py`：`version` == `PLATFORM_VERSION`；`modules/`、`tests/`、`main.py` import 的第三方套件
  （含 lazy import）都要在 `dependencies` 或 `dev` group 裡宣告
- `modules/` 的 `code_hash` 會改變，但這是刪掉沒用到的名字造成的，程式行為沒有改變
- 受影響儀器：無（不改變任何訓練、評估或研究讀數）；不影響任何 lesson

## 1.14.2 — 2026-11-17

重構（純搬移，不改行為）：把超過 800 行的 Python 檔拆成同目錄的子模組，原檔 re-export 所有搬出去的名字。

- `modules/params.py` → `params_data.py`（DataConfig）、`params_trade.py`（Trade／Network／PPOConfig）、`params_run.py`（Feedback／RunConfig）；
  `params.py` 保留 `SECTION_MAP`、`Hyperparameters`、`__main__`。六個 Config 的 `__module__` 改變；舊 pickle 透過 re-export 仍可載入
- `tools/feature_diagnostics/gbdt_{extremum,3class,exitoracle}_probe.py` 拆出 `*_core.py`（以及 `gbdt_extremum_s1.py`、`gbdt_extremum_ortho.py`）；既有 import 路徑與 CLI 不變
- 涵蓋這些檔案的 `code_hash` 會改變，但這是搬檔造成的，不代表程式行為不同
- 受影響儀器：無（不改變任何訓練、評估或研究讀數）；不影響任何 lesson

## 1.14.1 — 2026-11-17

修正：`main.py --help` 因說明文字含字面 `%` 而丟 `ValueError`。

- `modules/arg_parser.py`：自動產生的 help 字串把字面 `%` 跳脫為 `%%`（argparse 會把 help 當 `%` 樣板展開）；
  只影響說明文字顯示，不影響參數解析或預設值。新增 `tests/test_arg_parser_help.py`
- 受影響儀器：無（不改變任何訓練、評估或研究讀數）；不影響任何 lesson

## 1.14.0 — 2026-10-29

研究紀錄契約：研究結果標明消費者與「建議參數」（HH-1637；研究 → 參數接線第 1 步，起因 FX1H-EVT-001 結論沒有路徑送進 交易端）。

- `schemas/campaign.schema.yaml`：新增 `consumers:`（agent 名清單，沒有下游寫 `[]`）
- `tools/research_index/common.py`：新增 `check_consumers`；`opened` ≥ 2026-10-30 的 campaign 缺欄即錯，之前開的不追溯。
  `build_index.py --check` 一併驗證，`index.md` 多一欄 consumers
- `_common.md` §12.5：研究 issue metadata `consumer`、`campaign.yaml` `consumers:`、T1 結尾固定「建議參數」表
  （exploratory 的建議標「不得直接凍結」）；`program.md` Step 9 與四個 role 檔指向此節
- 回填 FX1H-EVT-001：`consumers: [交易端]`，T1 補「建議參數」。不影響任何 lesson

## 1.13.0 — 2026-10-18

儀器：台股池預設改為修正池，舊讀數以 `LEGACY_POOL` 明寫釘住（HH-947；TWD-DAT-002 C-5，TWD-DAT-005 D2 觸發）。

- **行為變更（預設翻轉）**：`tools/tw_xsec/common.py` 的 `pool_mask(fixes=None)`＝`DEFAULT_FIXES[pool_def]`：
  `aprime` 三項 `POOL_FIXES`、`legacy` 兩項 `HYGIENE_FIXES`（`turnover_raw`＋`floor_raw_prev`）。
  `locked_at_1300` 與 strong_move `signals` 預設 `same_track=True`；`board_regular_prev` 新增 `fixes=`（傳給 `pool_mask`）；
  g3 `am_pool(fixes=None)`＝兩項（TWD-DAT-005 `s1_census.am_pool` 的建法）。修正池需要 `ex['px_last']`
  （`attach_px_last`），缺了會 `KeyError`，不會退回舊池
- **`Panels.hygiene_mask(fixes, px_last=None)` 不再有預設**：Panels 沒有 `px_last`，裸呼叫只能默默給舊池，
  所以 `fixes` 必填（舊池＝`LEGACY_POOL`）；有修正卻沒給 `px_last` → `ValueError`。原本的 `px_turn=`／`px_floor=` 移除
- **舊讀數 pin**：新增常數 `LEGACY_POOL = ()`。42 支產生已發表讀數的腳本（`tools/tw_xsec`、`tw_strong_move`、
  `tw_board_pool`、`tw_tristate`、`autoresearch/*/tools`）原本靠預設的呼叫一律機械改寫為明寫
  `fixes=LEGACY_POOL`／`same_track=False`，不改任何其他參數
- **`pin_kw(fn, **kw)`**：關鍵字蓋過呼叫端的 `functools.partial`。TWD-DAT-002／005／007、HH-775 的 wrapper 以
  `partial(pool_mask, fixes=F)` 注入池；被包的腳本改成明寫 `fixes=LEGACY_POOL` 之後，partial 會被呼叫端的關鍵字蓋掉、
  修正臂默默變回舊池，所以這些 wrapper 一律改用 `pin_kw`（`lambda` 注入點改收 `**_`）
- 回歸：`tools/tw_xsec/test_pool_legacy_pin.py` 以 pin 住的真實輸入（`tw_daily.bars` `end=2026-09-04` content
  `a1248da7…`、`tw_xsec_exec.pkl` `9b6f5b19…`、`tw_strong_move_panels.pkl` `47848904…`）比對翻轉前（8ffdab5）算出的
  `pool_legacy_golden.json`：舊池各呼叫逐位相等，且新預設＝翻轉前明寫的修正池逐位相等。`test_pool_fixes.py` 同步改寫
- 研究讀數與 lesson 不受影響（全部明寫舊池）。之後**沒寫 `fixes` 的新呼叫拿到的是修正池**；
  已知無法 pin 的條目照舊：L-TWX01（`tw_daily` 沒有 `ingested_at`）、L-TWX03（沒有產生腳本）
- 不在範圍：hygiene floor 的 `raw_return.notna()`（TWD-DAT-002 C-3）、`board_change_intraday` 的 `prev_close` 預設

## 1.12.0 — 2026-10-14

儀器：`reconcile.py` apply 前核對正本是否在 staging（HH-925；`data_contracts.md` §4.5 的工具化）。

- **新增結束碼 4**：某 path 的 sha 會變、實體檔會被改寫，且現行 MANIFEST 的舊 sha 不在任何 `_incoming/<host>/` →
  dry-run 與 `--apply` 皆回 exit 4、**不寫入**，報告頂端「⚠ 會覆蓋一個不在任何 staging 的正本」列 path 與新舊 sha。
  歸檔舊版後以 `--allow-overwrite-unstaged <path>`（可重複）逐檔放行。HH-878 的 `f733ebf0…` 就是這樣被無聲蓋掉的
- 打包成員一併檢查：打包檔被改寫時，沒進新包也不在 staging 的舊成員會消失，同樣擋下
- 報告新增「正本變動」：`swap`／`repack`／`delist` 逐條附完整 sha，對應 `data_revisions.yaml` 的 `kind`
- 新模組 `tools/data_manifest/revisions.py`（純函式）；`model.Revision`
- `sync_mirror.py` glob 另排除 `.rev-<sha8>` 段（§4.4 歸檔舊版的命名）。`.<host>` 後綴不另立判準：
  衝突產物已由 `superseded_by`／`conflict` 欄位涵蓋（host-mac-a 鏡像 MANIFEST 4439 條實測）
- 行為變更：以往會無聲覆蓋的 apply 現在拒跑。研究讀數與 lesson 不受影響（不改任何資料或 MANIFEST）

## 1.11.0 — 2026-10-14

資料契約：研究用資料**逐檔**釘選、正本換版留紀錄（HH-923；起因 HH-878 的 `reconcile.py --apply`）。

- **正本換版**：`BTCUSDT_1min_OHLCV.npy` `f733ebf0…` → `27036bba…`（2026-10-14，使用者裁決；
  `data_revisions.yaml` R-2026-10-14-01）。同名檔三個月內第三種內容：`4e9d41e7…`（host-mac-a，至 2026-09-30）→
  `f733ebf0…`（HH-108，R-2026-09-30-01）→ `27036bba…`。1.4.0 條目寫的「正本 `4e9d41e7…`」是 2026-09-29 當時的狀態。
  `f733ebf0…` 目前只剩單機暫存（host-cuda `~/jobs/hh-878/`、host-mac-a 鏡像），尚未歸檔
- 同次 apply：4 個打包檔重寫、成員不變（R-2026-10-14-02 `repack`）；6 個舊切片條目自 MANIFEST 拿掉、檔仍在 share
  （R-2026-10-14-03 `delist`）；share `data_manifest_hash` 現為 `17ea9337…`
- 新增 `autoresearch/data_revisions.yaml`：換版／repack／delist 的追加式紀錄（舊 sha → 新 sha、裁決者、原因、舊版取回方式、已知讀者）
- `principles/data_contracts.md`：§4 gate 改為逐檔；新增 §4.3（`data_artifacts`／`data_artifacts_hash`，整體 hash 不再當 gate）、
  §4.4（換版三件事：紀錄、耐久的舊版取回、CHANGELOG）、§4.5（`reconcile --apply` 前核對正本是否在 staging）
- `schemas/campaign.schema.yaml`、`schemas/t0_record.schema.yaml`：新增 `data_artifacts`、`data_artifacts_hash`；
  `report_example.md` 加「資料版本」列
- 向後相容（MINOR）：舊 campaign 的資料定義不變，沒有逐檔紀錄的一律「未記錄」、不回填猜測值。
  讀過 `BTCUSDT_1min_OHLCV.npy` 的 campaign 全部未記錄版本（清單見 `data_revisions.yaml` 各條 `readers`），
  其 lesson **不改 verdict**；但「兩個讀數用的是同一份 OHLCV」從此不能預設成立
- §4.5 的工具檢查（`reconcile.py` dry-run 告警）尚未實作，另開 A 級 stage

## 1.10.1 — 2026-10-14

- `tools/forward_freeze/snapshot.py`：快照副本去掉執行位（含冪等分支沿用的舊副本）。分享上的檔帶 `-rwxrw-r--`，
  原本 `copystat` 照抄，`dvc add` 會在 `.dvc` 多寫 `isexec: true`、與 snapshot 產生的 `.dvc` 出現 diff（md5 不變）。
  快照內容與 sha 不變，受影響儀器只有 `snapshot`；無 lesson 受影響（HH-919）
- 根 `.gitignore`：放行 `.dvc/.gitignore` 與 `data/forward_freeze/*/.gitignore`（第 1 行忽略所有 `.gitignore`，PR #83 只能 `-f`）
- `tools/forward_freeze/README.md` 第 4、5 步：`mlops.env` 只有 `MLOPS_S3_ENDPOINT`，`MLFLOW_S3_ENDPOINT_URL` 要自行導出；
  `dvc add` 前 `chmod a-x`；remote 已由 `.dvc/config` 版控

## 1.10.0 — 2026-10-14

- `tools/forward_freeze`：config 新增選填 `reconcile.reference`（`median`／`q1`），研究讀數是種子分布時，
  中位／Q1 對帳的中心改用分布統計量，逐折研究讀數只用於 `per_fold_abs`。reference 與容差一樣寫進 `freeze.json`、
  `reconcile.json` 與 MLflow tag `reference`，訓練後改動 `reconcile`／`register` 皆拒絕。沒有 reference 的 config 行為不變；
  HH-890 之前訓練的 `freeze.json` 沒有這欄，視同空（HH-890）
- `configs/forward_freeze/e1_xsec_n100k5_fixpool.yaml`＋`autoresearch/tw_stock_xsec_daily/tools/forward_freeze_e1_fixpool.py`：
  E1 修正池重凍結（TWD-DAT-004 D3，錨點 +52.6）。舊池 `e1_xsec_n100k5` 不註冊、不改

## 1.9.0 — 2026-10-14

HH-872（使用者 2026-10-14 裁決 HH-774 Q2）：前向凍結的訓練窗吃進 campaign frozen test 期改成**機械檢查**，不靠記得。
研究讀數與既有 lesson 不受影響；`code_hash` 不受影響（`tools/forward_freeze/`、`configs/` 不在任何模型的 `code_paths`），
`params.json` 內容不變（`params_sha256` 不變）。

- `tools/forward_freeze/config.py`：config 新增必填 `frozen_test: {start, end|null, source}` 與選填
  `frozen_test_overlap: {approved_by, date, reason, train_start, train_end[, ref]}`；訓練窗與日期欄位一律驗 `YYYY-MM-DD`
- `tools/forward_freeze/registry.py`：`check_frozen_test`——訓練窗與 frozen test（含兩端）重疊且沒有綁定**同一個訓練窗**的例外 → 拒；
  沒有重疊卻宣告例外 → 拒。`package` 把兩者寫進 `freeze.json`；`register_model` 以 config 重查，且 `freeze.json` 的紀錄要等於 config
  （沒有紀錄＝本版之前訓練 → 拒，須重跑 train＋reconcile）；MLflow 必填 tag 加 `frozen_test`、`frozen_test_overlap`（無例外為 `none`），
  `load_alias` 缺這兩個 tag 即拒
- `tools/forward_freeze/pipeline.py`：`train` 擬合前先查；對帳表多一行 frozen test 與例外
- `configs/forward_freeze/*.yaml`：五份 config 補 `frozen_test`（出處行號）；`d1_w2_tilt` 補例外（使用者，2026-10-14，HH-774 Q2，只綁 2023-10-22 → 2026-05-19）

## 1.8.1 — 2026-10-14

HH-797（2026-10-13 每日清掃，PR #71／#74 殘餘 finding）。讀數與既有 lesson 不受影響。

- `tools/forward_freeze/registry.py`：`register_model` 先比 checks 與凍結容差的鍵集合（多出鍵 → `FreezeRejected`，不再 `KeyError`）；
  新增 `check_dvc_rev`：`dvc_rev` 必須解析成 repo 內的 commit，且該 commit 的 `data/forward_freeze/<model>/snapshot.json`
  的 `data_manifest_hash` 等於訓練時；tag 記解析後的完整 sha
- `tools/forward_freeze/snapshot.py`：`source` 改記 `share:<資料根之下的路徑>`／`rebuilt:<repo 相對路徑或檔名>`；
  `d1_w2_tilt`、`e5a_w004_over` 兩份 snapshot.json 同步改寫（`source` 不進任何雜湊，`data_manifest_hash` 不變）
- `tools/tw_xsec/derive_min_close_panel.py`：`--out` 落在 `Datas/` 鏡像時拒絕
- `modules/input_pin.py`：`frame_sha256` docstring 註明 content pin 綁定 pandas 版本（行為不變）

## 1.8.0 — 2026-10-13

HH-775（H1～H5 復現審查 finding #2 #5 #6 #12）：TWD-DAT-002 與 TWD-LBL-005 的修正池／同軌分母**以旗標落地共用碼**。
**預設行為逐位不變**（`tools/tw_xsec/test_pool_fixes.py` 對 fa658da 公式逐位比對），所以既有凍結讀數與 lesson 不受影響；
修正版只在呼叫端明寫旗標時生效。是否改預設、是否重開任何 campaign 由 ResearchReviewer 另案裁決。

- `tools/tw_xsec/common.py`：`pool_mask(..., fixes=)`，`POOL_FIXES` 三項各換一項到 1min 軌 `px_last`（口徑確定為 raw）：
  `turnover_raw`（成交額＝volume × px_last(t)，TWD-DAT-002 fixT／C-5）、`floor_raw_prev`（`≥5` 讀 px_last(t-1)，fixB／L-OP07）、
  `lock_same_track`（`locked_at_1300` 分母 px_last(t-1)，TWD-LBL-005 §9(b)）。兩個 t-1 都取 **tw_daily 交易日網格**
  （先 reindex 到 `raw_close` 再 shift，與 s3／s5 同）；`lock_same_track` 因此**不與 s1 逐位相等**：s1 在 1min 網格 shift，
  在 6 個 exec-only 日（有 1min bar、tw_daily 無列）的次日不同，2019-01～2026-09 共 97 個 locked 格（HH-789）。`Panels.hygiene_mask(px_turn=, px_floor=)`、
  `locked_at_1300(same_track=)`、`board_change_intraday(prev_close=)`；新 helper `px_last_aligned`／`same_track_prev_close`／`attach_px_last`。
  未涵蓋：hygiene 的 `raw_return.notna()`（TWD-DAT-002 C-3）、`g2_aprime_axes.py:109` `unbuyable_flag`
- `tools/tw_strong_move/common.py`：`signals(..., same_track=True)` 只改 `gain1300` 分母為 px_last(t-1)（finding #6）；
  `load_panels(..., cache_sha256=)` 快取 pin，pin 了卻找不到快取時 raise，不再默默從 live DB 重建
- `tools/tw_xsec/build_exec.py`：`to_panels(exec_df, extra=())`，預設鍵不變
- **新增模組** `modules/input_pin.py`（finding #12）：`verify_file`（全長／≥12 hex 前綴／`"frozen"`）、`frame_sha256`、
  `FROZEN_E_GROUP_SHA256`（E 組 20 個快取，hub 草稿 §11.3）。`load_daily_panels` 多記 `meta['content_sha256']`
  （symbol/date/OHLCV 排序後雜湊），`expect_content_sha256=` 不符即 `InputPinError`——`rebuild_tw_daily_raw.py` 改寫歷史列時凍結讀數會大聲失敗
- **新增** `tools/tw_xsec/derive_min_close_panel.py`（finding #5）：由 `tw_xsec_exec.pkl` 的 `px_last`／`px_first` 重導出
  `tw_min_close_panel.pkl`；2026-10-13 對分享上的檔案實測 **sha256 逐位相同**（a0f70b2e…，pickle protocol 5），值與 NaN 樣式全等

## 1.7.1 — 2026-10-12

HH-705（2026-10-12 每日清掃：PR #65／#66 殘餘 LOW）。不改任何讀數，無 lesson 受影響。

- **模組搬移**：`get_engine` 從 `tools/tw_xsec/common.py` 移到 `modules/db.py`，`modules/us_daily.py` 不再反向依賴 `tools/`；
  `tools.tw_xsec.common.get_engine` 保留為 re-export，既有呼叫端不用改
- `tools/universal_probe/equity_fetch.py`：`--out-dir` 改必填、拿掉 `Datas/universal` 預設（鏡像只由 `sync_mirror.py` 寫）
- `tests/test_us_daily_compare.py`：`us_daily_compare.compare_one` 的 fixture 測試
- `autoresearch/well_frozen1/tools/wf1_p2_w1v2_criteria.py`：`dev_fail_rate` 改對交付值 `T1(n)` 算（`T1 ≤ qv`，
  舊值是上界；兩者皆 0%，TSV 不變）；C1 null 的 NaN keep 落點偏差實測後記入報告 §3.1（0.078% 格、keep 率 +0.015pp）
- `CLAUDE.md`：已結案的 `g2_*`／`d004_theme.py` 以 `end=None` 讀美股列為例外（台股端同樣不帶 `end`）

## 1.7.0 — 2026-10-12

HH-670：美股日線改讀 NetGetStocks `us_daily.bars`，停止自抓 yfinance／Alpaca（架構硬規則：
NetGetStocks 是唯一呼叫資料源的程序）。**資料契約變更**：美股日線的來源從「下游自抓」改為「讀庫＋下游還原」。

- **新增模組**：`modules/us_daily.py`——`read_bars`（`close IS NOT NULL` 排除種子列）、
  `adjust_ohlc`（`adj_close / close` 乘 OHLC，volume 原樣）、`check_asof_continuity`
  （擷取批次交界的還原日報酬 |log| > ln 1.5 即 raise）、`close_panel`
- **受影響儀器**：
  - `tools/universal_probe/equity_fetch.py`：yfinance → `load_adjusted`；新增必填 `--end`、`--out-dir`
  - `tools/tw_xsec/us_probe.py`：`fetch_alpaca_daily`（Alpaca `adjustment="all"`＋`Datas/us_daily.pkl` 快取）
    → `fetch_us_daily`（無快取，同寬表形狀）；新增 `--us-end`。不再讀 `alpaca_key`／`alpaca_secret`
  - 呼叫端跟著改名：`tools/tw_xsec/g2_probe.py`、`g2_feat_arms.py`、`g2_aprime_axes.py`、`g2_5_gate.py`；
    `tools/tw_tristate/d004_theme.py` 不再讀 `Datas/us_daily.pkl`
- **對照（yfinance npy 路徑，2000-01-03～2026-06-15，25 檔）**：日期集合完全相同；日報酬 max |Δ| ≤ 2.3e-6；
  level 差為 as-of 錨點的常數倍（≤ 0.96%）；volume 中位比 1.0000。Alpaca pkl 路徑見 HH-670
- **新增**：`tools/universal_probe/us_daily_compare.py`、`tests/test_us_daily.py`
- **對照（Alpaca pkl 路徑，2018-12-03～2026-09-01，6 檔，HH-701）**：日期集合完全相同；日報酬**超出 1e-4 容差（6/6 檔）**，
  每日 |Δ| 中位數 8e-6～2.5e-5，最大 SPY 2020-03-13 2.7e-2。三類：舊路徑單日收盤不同（成對反號，集中於 2020-03；
  SPY／SMH／AAPL）、TSM ADR 配息還原逐年累積差（水位 −3.7e-2 → −3e-3）、QQQ 個別除息日還原量不同
- **可能失效的 lesson**：yfinance 路徑（`cae_*`）無——重疊區間日報酬差在 float 捨入等級；
  Alpaca 路徑（`tools/tw_xsec/g2_*`、`tools/tw_tristate/d004_theme.py`）**基準已變**（見上），`lessons.yaml` 目前無條目引用這些儀器；
  以新路徑重跑的 g2／d004 讀數不得覆寫既有結論，是否重跑由使用者／ResearchReviewer 裁決（HH-670）
- **已知限制**：`check_asof_continuity` 只擋 ≥ 約 1.5 倍的跨批次公司行動；3:2／5:4 split 與跨批次股利不擋（測試釘住），由上游重寫歷史負責

## 1.6.2 — 2026-10-04

PR #53（HH-302）殘餘 4 項 LOW 的追補（HH-308）。沒有新讀數，改的是**文件與程式的敘述
是否真的成立**，以及一條測試過了但驗不到東西的假保證。

- **受影響儀器**：`modules/tw_price_basis.py`
  - `_announce_probe_failure` 的訊息**真的壓成一行**：改取 `str(exc).splitlines()[0]`。
    原本只是內插 `{exc}`，而真實 DBAPI 例外是多行的（psycopg2 `OperationalError`
    連 hint 與 sqlalche.me 連結共四行），所以 1.6.1 的 docstring／CHANGELOG 寫的「印一行」
    在正式路徑並不成立。第一行就帶原因，截斷不損診斷價值
  - 同處敘述更正：本模組不內插 `engine.url`，但**例外自己的第一行可能帶 host／port**
    （認證失敗還會帶 user 名）。psycopg2 不回顯密碼，所以不是機密外洩，但與
    「訊息不含連線字串」不是同一件事
  - `enforce_basis` 的 docstring 補上**不對稱是刻意的**：只有 `'adjusted'` raise，
    NULL 與拼錯的值仍然逐列丟掉。界線在於 `'adjusted'` 是另一個單位（拼接必然跨過口徑
    斷點），而 NULL 是「不知道」、逐列丟掉正是 `ACCEPT_RAW_ONLY` 的設計用途。**行為未變**
- **受影響儀器**：`tools/feature_diagnostics/dist_stable/build_universe.py`
  - `--skip-existing` 的 `--help` 文字拿掉已不成立的 `(mmap)`（1.6.1 已改走一般
    `np.load`，但 argparse 那份沒跟上，而那是使用者唯一看得到的一份）
  - `main()` 從 100 行拆到 30 行（repo 慣例 < 50）：抽出 `parse_args()`、
    `scan_symbols()`、`build_summary()`，以及純函式
    `split_basis_counts(read_basis) -> (kept, dropped)`。**彙總語意未變**
- **測試修正**：`tests/test_tw_price_basis.py::test_probe_failure_is_announced_not_silent`
  原本的 `len(lines) == 1` 與 `"5432" not in lines[0]` 只跑過一個本來就單行、本來就沒有
  連線資訊的合成 `RuntimeError`——**通過不代表正式路徑有這個性質**。改丟一個真實形狀的
  多行例外，斷言正規化真的發生（保留第一行、截掉 hint）、且 `engine.url` 不被內插。
  另補 `test_select_list_degrades_when_columns_absent` 的 `_probe_failures` 還原
  （缺它，上面那條的「印幾行」依賴測試執行順序）
- **新增測試**：`...dist_stable/test_build_universe.py::test_split_basis_counts_buckets_by_accept`
  ——分桶是純函式，不必連 DB 跑 1443 檔就能釘住「哪些列進了 npy」
- **可能失效的 lesson**：無

## 1.6.1 — 2026-10-04

價格口徑模組的三條靜默路徑（HH-302，PR #52 殘餘 4 項 LOW）。1.6.0 把「讀到的是什麼價」
變成明寫的讀數，但它自己留了三個地方會**安靜地退回猜測**：探測失敗與「欄位還沒加」
在 run log 上一模一樣、`'adjusted'` 的列被逐列丟掉、彙總欄把兩種單位混在一起。

- **受影響儀器**：`modules/tw_price_basis.py`
  - `columns_available()` 的探測失敗不再完全靜默：第一次（每個 engine × 錯誤型別）在 stderr
    印一行「探測不到口徑欄位，本輪一律當 unknown」。原本連線池耗盡／`information_schema`
    權限不足／暫時性錯誤都會讓整批列被讀成 `unknown`，`ACCEPT_RAW_OR_UNKNOWN` 一列不丟，
    `'adjusted'` 因此通關——正是本模組要消滅的那種靜默。訊息不內插 `engine.url`
    （原文寫「不含連線字串」，但例外自己可能帶 host／port；1.6.2 更正敘述並把訊息真的壓成一行）
  - **`enforce_basis` 遇到 `'adjusted'` 而 `accept` 不收它時改為 raise `PriceBasisError`，
    不再逐列丟掉**（行為變更）。已還原的列不能用「丟掉」處理：剩下的序列不是一條完整的
    raw 序列，而是中間被挖洞（口徑混用的標的會被截頭）的混口徑序列，而
    `get_tw_daily_kline` 的結果接著被寫成 canonical npy，之後 `--skip-existing` 與
    `load_stocks` 的 npy-first 永遠沿用那份殘缺 cache。與「全被擋下就 raise」同一個理由。
    明寫 `accept=(RAW, ADJUSTED, UNKNOWN)` 的呼叫點不受影響
  - `enforce_basis` 的 else 分支刪掉死賦值 `keep = None`
- **受影響儀器**：`tools/feature_diagnostics/dist_stable/build_universe.py`
  - `price_basis_rows` 改成**只計進了 npy 的列**（過濾後），被擋下的列移到新的
    `price_basis_rows_dropped`；原本 `summarize()` 算在過濾之前，所以不在 npy 裡的列也會
    出現在 `price_basis_rows`，而這一欄的用途正是「把 artifact 定位在使用者重建前／後」
  - `reused_npy`（每檔 1，是**檔數**）從列數 dict 裡拆出來，改成獨立的 `symbols_reused_npy`
  - **順帶修掉 `--skip-existing` 從來沒跑成功過的 bug**（HH-302 新測試發現、非 PR #52 引入）：
    `Date` 是 datetime，所以 `to_numpy()` 寫出的一定是 object 陣列，而 object dtype
    **無法** memory-map，`np.load(..., mmap_mode="r")` 直接 `ValueError`。改為一般 `np.load`。
    也就是說 `symbols_reused_npy` 這條分支在修掉之前是不可達的
- **新增測試**：`tools/feature_diagnostics/dist_stable/test_build_universe.py`——釘住
  `transfer_one` → `main()` 的口徑紀錄靠 pandas `__finalize__` 活過
  `drop` → `copy` → `back_adjust_ohlcv` → `Date` 賦值四步。在釘住的 pandas 2.2.3 上成立，
  但先前沒有測試釘住：將來 bump pandas 時 `price_basis_rows` 會默默變成每檔都算進
  `symbols_reused_npy`，而且不會有人發現
- **可能失效的 lesson**：無。正式 DB 目前連這兩個欄位都還沒有（擷取端下一次跑
  `init_schema()` 才出現），上游也只寫 `'raw'`／NULL，所以 `'adjusted'` 的 raise 在今天
  不可達；`build_universe` 的彙總欄只進 manifest summary json，不進任何讀數

## 1.6.0 — 2026-10-04

`tw_daily.bars` 的價格口徑從**未宣告的假設**變成**明寫的讀數**（HH-290；上游 HH-132／
NetGetStocks PR #6 已 merge 進 main）。上游加了 `price_basis`
（`'raw'` ／ `'adjusted'` ／ `NULL` ＝不知道）與 `adj_close`（as-of 值）。

本版**不改任何既有讀數**，改的是「讀到的是什麼價」有沒有被記下來。此前 repo 內對同一欄
有兩個互相矛盾的斷言，而兩個都是猜的：`tools/tw_xsec/common.py` 的 `Panels.raw_close`
把它當原始價、`tools/tw_tristate/common.py` 與 L-OP07 把它當還原價
（「back-adjusted quotes」）、`build_universe.transfer_one` 的 docstring 又寫
「TW daily prices are unadjusted」。正確答案是**逐列不同、而且舊列分辨不出來**。

- **新增儀器**：`modules/tw_price_basis.py`（測試 `tests/test_tw_price_basis.py`）
  - `select_list(engine)`：拼進 SELECT 的欄位片段。**正式 DB 目前還沒有這兩個欄位**
    （2026-10-04 查 `information_schema`：只有 symbol/date/open/high/low/close/volume），
    PR merge 後要等下一次擷取跑 `init_schema()` 才會出現。所以欄位不存在時代換成
    `NULL::text AS price_basis`——欄名在加欄位前後一致，而「欄位不存在」與「舊列沒有口徑」
    本來就是同一件事。直接 `SELECT price_basis` 會 `UndefinedColumn`、整條台股線即刻斷掉
  - `enforce_basis(df, accept=…, site=…)`：`accept` **沒有預設值**，三種值各自收不收由
    呼叫點明寫，`UNKNOWN`（NULL）算獨立的第三種。整個查詢都被擋下時 raise
    `PriceBasisError`（訊息含補救路徑）**而不是回空表**——空表在下游會變成「這段期間沒有
    資料」，正是這兩個欄位要消滅的那種靜默錯誤。口徑分布記進 `df.attrs['price_basis']`
  - 拼錯的值（例 `'RAW'`）刻意**不正規化**：上游 CHECK 只收小寫兩值，拼錯的值必須被當成
    「不是我接受的口徑」擋下，不是被我們洗乾淨
- **受影響儀器**（三個價格 SQL 讀取點，全部改成明寫 `accept`，預設
  `ACCEPT_RAW_OR_UNKNOWN` ＝收 `'raw'` 與 `NULL`、擋 `'adjusted'`）：
  - `modules/load_data.py::get_tw_daily_kline` 多一個 `accept_basis` 參數；**回傳欄位不變**
    （`price_basis` 只用來過濾、不往下傳），所以 `load_stocks()` 的 `keep_cols` 與既有 npy
    cache 的欄位清單都不受影響
  - `tools/tw_xsec/common.py::load_daily_panels` 多一個 `accept_basis`；`meta` 多一欄
    `price_basis`（site／accept／counts／rows_dropped）。**`adj_close` 刻意不選**：它是
    as-of 值（去重走 `ON CONFLICT DO NOTHING`、舊列永不更新，而每次除權息都會改寫該標的
    整段歷史的還原價），所以 adj 軌仍由 `back_adjust_ohlcv` 從 `Close` 重算，與上游
    `docs/DATABASE.md` §2 的建議一致
  - `tools/tw_xsec/v5_daily.py::build` 同上；口徑分布寫進 `Datas/tw_xsec_v5_daily.pkl`
    的 `attrs['price_basis']`
  - `tools/feature_diagnostics/dist_stable/build_universe.py`：`list_daily_symbols` 只選
    `symbol`、不是價格讀取點，不動；`main()` 的 summary json 多一欄 `price_basis_rows`
    （`--skip-existing` 重用 npy 的計入 `reused_npy`，因為那一輪沒有重讀 DB）
- **為什麼預設擋 `'adjusted'`**：`back_adjust_ohlcv` 以 `Close` 的跳空反推還原係數，餵它一條
  已經還原過的序列就是靜默的雙重還原。上游擷取端不會寫出 `'adjusted'`，所以今天擋它零成本、
  重建之後才有意義
- **刻意不改**：`hygiene_mask()` 的 `raw_close >= 5` 與 `turnover = volume × close` 兩軸
  （HH-101 裁決 Partial：價格門檻軸位移 ≤ 0.02 bps 已關閉，turnover 軸等建議卡 C-1 的外部
  成交額來源）；`Panels.raw_*` 的欄名（17 處呼叫點與 31 條已結案 lesson 索引在上面，改名的
  風險大於它誤導的程度，改以 docstring／`meta` 宣告）；`autoresearch/*/tools/` 的 campaign
  一次性腳本（已結案紀錄，改了就不是當時跑的東西）；`tw_min.klines` 的讀取點（券商 API，
  一直都是原始價，本來就安全）
- **既有 artifact 是否需重產**：不需要。`Datas/tw_xsec_exec.pkl`、
  `Datas/tw_strong_move_panels.pkl`、`Datas/tw_xsec_v5_daily.pkl`、
  `Datas/{SYMBOL}_1day_OHLCV.npy` 的**數值逐位元不變**（正式 DB 還沒有這兩個欄位 → 全部列
  都是 NULL → 預設 `accept` 一列不丟）。新增的只有口徑紀錄；重產只會多拿到那筆紀錄、不會改
  讀數。使用者跑完上游 `scripts/rebuild_tw_daily_raw.py` 之後重產才會換到確認過的原始價，
  那是另一件事（需要時由 HypothesisLead 排）
- **可能失效的 lesson**：無。預設路徑的讀數不變，HH-101 已量測的池層曝險維持原裁決

## 1.5.1 — 2026-10-02

`load_daily_panels` 取得 `end` 右界（HH-245，PR #37 殘餘 LOW-A）。HH-232 只把 `--end` 補到
campaign 腳本的 `raw_close_panel` 與對齊索引上，`tw_daily.bars` 那一軌仍是 `WHERE date >= :s`
讀到「now」。落到 CSV 的量都經 `idx` / `pool_all` 截過，不受影響；但**只印到 stdout 的稽核計數
沒有**——`meta['n_symbols']`、`meta['corp_action_events']`（s1）與 alignment audit 的
tw_daily symbols / common / daily-only（s2）是整個 live DB 的計數，會隨執行日變動。
所以在 1.5.0 之下「`code_hash` 盯住全部輸入右界」只對 artifact 成立，對 run log 不成立。

- **受影響儀器**：`tools/tw_xsec/common.py::load_daily_panels` 新增 `end`（inclusive，
  預設 `None` ＝維持 1.5.0 的無右界 SQL，現有 17 處呼叫點／16 個模組行為逐位元不變）；
  `meta` 多一欄 `end` 作為紀錄。`autoresearch/tw_pool_exposure_calib/tools/`
  的 `s1_pool_intersection.py` / `s2_reconcile_claim.py` 把自己的 `--end` 往下傳。
  **`end` 加在 SQL 上＝加在 `back_adjust_ohlcv` 之前，而它的 factor 錨在所見的最後一根 bar**，
  所以 `end` 不只濾列、同時決定 back-adjust 錨點：`end` 之後還有 corp action 的 symbol，
  其 `adj_close` / `adj_open` 的**水準**會整段乘上一個常數。以下三件事各自成立，但**不能合成
  一句全域放行**：(1) adj 軌內的比值不受 `end` 影響；(2) 建在本 loader 之上的
  `adj_close / raw_close` 因子（`build_exec.attach_adjust_factor`、`g1_baselines` 的 `facd`）
  既不接受也不傳 `end`——`build_exec.py:91` 只給 `start`，**這才是「artifact 不需重產」的理由**，
  與其下游怎麼用無關；(3) 把 exec cache 的 adj 欄位與另一次即時載入的 `Panels` 軌相除，
  本來就帶一個 per-symbol 常數——兩者錨點日期不同、`g0_census.align` 只 reindex 不重新縮放，
  這是既有紅線（見 `tools/tw_strong_move/common.py`），不是 `end` 造成的。
  全 repo 無對 adj 軌取絕對門檻之處；但傳 `--end` 重現凍結窗、又在 adj 軌上取絕對水準的人
  會拿到不同數字（HH-253 LOW-1；此段敘述 HH-257 補正，審核 HH-259 HIGH/LOW）
- **可能失效的 lesson**：無。預設路徑未變，且 L-DAT01 的讀數出自已截過右界的 artifact；
  本次只是讓稽核行與 artifact 共用同一個右界，artifact 不需重產

## 1.5.0 — 2026-09-30

`sync_mirror.py` 改為**以 share 為準**（HH-115；起因 HH-105 驗收 + HH-108 換正本）。1.4.0 的
`--check` 只拿鏡像跟「鏡像裡那份 MANIFEST」比，而**過期的鏡像自己是自洽的**——HH-108 於
2026-09-30 01:16 把 share 的 `data_manifest_hash` 從 `2eead3de…` 換成 `f507be23…` 之後，
兩台鏡像的舊檔仍對得上舊 MANIFEST，`--check` 照樣 exit 0，agent 無聲讀到舊資料。
唯一能擋的 `campaign.yaml` `data_manifest_hash` 90 份全是 `null`，實際上沒有東西擋。

- **過期偵測**：`--check` 讀得到 share 時多比一次「鏡像 MANIFEST 的 `data_manifest_hash`
  vs share 的」，不同 → 新增 **exit 4**（`3` 優先於 `4`：檔壞了比版本舊了更不該預期）。
  讀不到 share 照舊只驗鏡像，但報表與 stderr **明講「未能與 share 比對」**，不假裝通過
- **`--ensure`（新）＝開工自檢的標準動作**：`--check --only <核心集合>` + 不一致或過期就補齊、
  再從位元組覆驗一次；已相符則一個字都不寫。核心集合在 `tools/data_manifest/core_set.txt`
  （一行一個精確檔名，現況＝BTCUSDT 1min 研究最小集 **4,924,909,080 B／4.92 GB**），`--only` 可覆寫。
  讀得到 share 時**以 share 的 MANIFEST 當索引**，否則連「share 新增了什麼」都不知道。
  保證是「**離開時鏡像裡每一個檔都對得上鏡像裡那份 MANIFEST**」，所以同步的集合是
  「核心集合 ∪ 鏡像現有但已對不上新 MANIFEST 的檔」：只補核心集合卻把新 MANIFEST 整份寫進鏡像
  等於發一張兌現不了的保證——集合外的舊檔會被 `--check` 判成 exit 3（檔壞了）而不是 exit 4
  （過期），而且再跑幾次 `--ensure` 都修不掉（HH-121 MEDIUM #1）。代價是驗的範圍是整個鏡像，
  被 `--all` 養到 44 GB 的鏡像第一次要付約 15 s 的 sha256，之後由快取吸收
- **並發鎖**（新 `locking.py`）：`--ensure` 與同步整段握 `fcntl.flock` 獨佔鎖、`--check` 握共享鎖。
  同一台機器兩個 agent 同時開工時，後到的等到 `--lock-timeout`（預設 1800 s）為止，
  然後自己的 pre-flight 就發現全部相符、0 寫入——不會兩邊各下載一次 4.66 GB。逾時回 exit 2
- **glob 只選正本**（`mirror.non_canonical()`）：`fnmatch` 的 `*` 吃中綴，`BTCUSDT_1min_OHLCV.*`
  原本會連衝突敗方 `.host-mac-b.npy`、舊切片 `.to20260611.npy`、備份 `.pre-hh108.npy` 一起撈進來。
  含萬用字元的 pattern 改為排除三類：`superseded_by` 有值、`conflict: true` 且無人指它為勝方
  （**沒有勝方就沒有正本**）、檔名含 `.pre-*`／`.to<日期>` 段。判準只看欄位本身、**不假設兩個
  欄位一起出現**——`reconcile.py` 現行輸出給勝方 `conflict: true` + `superseded_by: null`，
  而 share 上的真 MANIFEST 給勝方 `conflict: null`（HH-121 以 4443 條實測，5 個勝方皆未被誤排除）；
  所以不能只看 `conflict`，前一種形態下那會把唯一的正本排除掉。勝方的定義是「被某個敗方的
  `superseded_by` 指到」，與它自己 `conflict` 是什麼無關。
  **精確檔名不受影響**：`crypto_universal` 要讀 `…to20260611.npy` 仍可直接指名
- **share 掛載點**（新 `hostmounts.py`）：預設值改由 hub `hosts.yaml` 的 `mounts.research_datas`
  候選中取第一個實際存在的目錄（host-mac-b 掛在 `/Volumes/research-datas` 而非寫死的 `/mnt`），
  讀不到 hub 才退回 `/mnt/research-datas`，`--share` 仍可覆寫。**路徑探測一律走 `os.path.isdir`／
  `os.path.isfile`，不是 `Path.is_dir()`／`is_file()`**——後者在 Python 3.13 會把 `PermissionError`
  往外拋，而「路徑在、stat 不到」有兩個實例：host-mac-a 的 `/mnt/research-datas`（掛著但 stat 不到）、
  以及 macOS TCC 保護的 `~/Documents`（hub clone 就在裡面，且 `hosts_yaml()` 的呼叫點在
  `mount_candidates()` 的 try 之外）。任一處拋出就把「找掛載點」這個純探測動作變成 exit 2
- **成本**（host-mac-a 實測，鏡像已相符）：**0.42 s**（sha 快取命中）／**2.3 s**（快取冷）。
  新 `shacache.py` 以 `size`+`mtime_ns` 為 key 吸收核心集合的 sha256（4.92 GB 約 1.6 s）；
  `manifest.read_manifest()` 改用 libyaml 的 `CSafeLoader`（1.8 MB／4437 條：1196 ms → 176 ms，
  缺 libyaml 自動退回純 Python 版）。**快取只給 `--ensure` 的 pre-flight**——`--check` 與同步後的
  覆驗一律從位元組重算，「大小與 mtime 都沒變、內容卻壞了」只有真的重算抓得到
- `test_sync_mirror.py` 78 → **149 項斷言**（過期偵測／share 讀不到的降級／glob 只選正本含未解衝突／
  `--ensure` 相符不寫、過期補齊、集合外一併補齊／並發鎖擋住第二個行程且它一個位元組都沒下載／
  掛載點與 hosts.yaml 探測不拋例外／sha 快取取捨）
- 受影響儀器：`sync_mirror.py`、`mirror.py`、`manifest.py`。**lesson 不受影響**（讀數未變）；
  但 1.4.0 以下跑過的鏡像 gate 只驗了鏡像本身，「當時鏡像是否為 share 正本」無從追認

## 1.4.0 — 2026-09-29

本機 `Datas/` 改為**真正的 share 鏡像**（HH-105；起因 HH-92／HH-96 實測）。原本兩台的
`$HOME/.cache/rlhf/Datas` 都是指向**使用者個人 clone** 的 symlink，後果：`MANIFEST.yaml` 不在鏡像裡
（照 `data_contracts.md` §4 字面比對 `data_manifest_hash` 會找不到檔）、agent 讀寫人的工作區
（違反單一寫入者）、host-cuda 拿到**同名不同內容**的 `BTCUSDT_1min_OHLCV.npy`（host-mac-b 版 `27036bba…`
而非正本 `4e9d41e7…`）且全程無聲、正式訓練要的 `BTCUSDT_1min_v5.npy` 根本不在。
share 直讀慢約 30×（SMB 約 40 MB/s vs 本機 1287 MB/s），所以方向是建真鏡像而不是改成直讀。

- 新增 `tools/data_manifest/sync_mirror.py`（CLI）與 `mirror.py`（邏輯）：share 正本 → 本機鏡像。
  按需為預設（`--only <路徑或 glob>`，鏡像跟著需求長大）、`--all` 前先檢查磁碟空間、
  每檔先寫暫名並**驗過 MANIFEST 的 sha256 才 rename**、已相符則跳過（冪等）、
  打包檔可整檔鏡像或按需攤開成員逐一驗 sha、**dest 是 symlink 一律拒絕執行**。
  `--check [--only …]` 只比對不寫入、列 missing／mismatch／extra、印鏡像的 `data_manifest_hash`，
  有 missing 或 mismatch 回 exit 3——**只讀鏡像，不需要掛載 share**
- `manifest.py` 新增 `read_manifest()`：讀進來就重算 `data_manifest_hash` 與記載值比對，不符拋錯。
  被手改過的 MANIFEST 比沒有 MANIFEST 更危險——照它比對會通過，但比對的不是正本的內容
- `model.py` 新增 `MirrorFile` / `MirrorReport`。`MirrorFile.sha256` 一律是「檔案自己的位元組該有的值」：
  打包檔取 `file_sha256`（條目的 `sha256` 是成員身分），成員取 `members[].sha256`。
  **副檔名不足以判斷是不是打包檔**——`tw_hd_seq_1300.npz` 是 producer 自產的一般檔，只有 `packed: true` 才是
- `autoresearch/principles/data_contracts.md` 新增 §4.1：鏡像只由 `sync_mirror.py` 寫入、jobs 唯讀、
  不得是 symlink；比對基準是**鏡像的** `MANIFEST.yaml`；job 開跑前跑 `--check` gate
- 新增 `tools/data_manifest/test_sync_mirror.py`（78 項斷言）：合成 share（單檔／打包檔／同名衝突後綴檔），
  涵蓋按需同步、冪等、sha 不符拒收且不留半成品、dest 是 symlink 會拒且個人 clone 一字未寫、
  `--check` 三種分類與結束碼、`--all` 空間拒絕、MANIFEST 自我驗證、MANIFEST 內惡意路徑
- 新增 `tools/data_manifest/paths.py`：`contained_path()` 把「寫入目標不得逸出根目錄」抽成單一事實，
  `apply.py` 原本的私有 `_target_path` 改為委派——這是安全檢查，兩份副本只會各自漂移

HH-107 審查後補上（**symlink 保護原本只做在鏡像根目錄**）：

- `mirror.ensure_real_dir` → `ensure_real_tree`：掃**整棵樹**。根是真目錄、但子目錄是指向個人 clone 的
  symlink 時，`--only 'sub/a.npy'` 原本回 exit 0 並把檔案寫進被指向的目錄——與 HH-92 同一個無聲穿透。
  寫入與讀取層另經 `contained_path()` 再擋一次（pre-flight 掃過之後才被建出來的 symlink）
- `manifest.read_manifest()` 把 `yaml.YAMLError` / `KeyError` / `TypeError` 收斂成 `ValueError`，
  `sync_mirror.main()` 也把它們納入攔截：壞掉的 MANIFEST 原本是 traceback + **exit 1**，
  不在宣告的 0／2／3 契約內，job gate 依 2／3 分流會落到未定義分支
- `_write_verified()` 取代 `_stage()` + `_commit()`：**任何**一步失敗都清掉暫名檔（原本只在 sha 不符時清，
  中途 OSError 會留下半成品佔空間）
- `present_files()` 不再排除 dotfile：上一輪中斷留下的 `.<名>.tmp` 會出現在 `--check` 的 extra，
  否則它佔著空間卻沒人知道該清

HH-109 審查後補上（結束碼契約仍有一個漏口）：

- `model.validate_relpath()` 開頭加**非字串即拋 `ValueError`**。MANIFEST 的 `path` 寫成 `5`
  這種 truthy 非字串時（且 `data_manifest_hash` 一致、過得了自我驗證），`startswith` 會拋
  `AttributeError` → exit 1，仍在宣告的 0／2／3 之外。修在 `validate_relpath` 而不是各呼叫端的
  except 元組：它是路徑合法性的單一關卡，型別不對就是不合法的相對路徑，一次修完 `planner` /
  `apply` / `scan` / `mirror` 所有呼叫端。`sync_mirror.main()` 的元組也補上 `AttributeError` 作為後衛

受影響 lesson：無（新儀器、既有讀取路徑不變）。資料契約本身未改（§4 規則不動，§4.1 是把原本
「rsync 鏡像」的語意寫成可執行的儀器），故為 MINOR 而非 MAJOR。

## 1.3.0 — 2026-09-24

補回 2026-09-21 整併漏掉的 `autoresearch` 尾端 15 個 commit（`archive/autoresearch-20260921` 停在 `48b9042`，
well_bcretest1 同日結案的 commit 沒進 main）。平台面的變更（向後相容，預設行為逐 bit 不變）：

- `modules/env/base_trading_env.py`、`modules/params.py`：flag-gated `run.random_episode_start` /
  `run.min_episode_len`——train env 的 episode 起點於 `[slide_window, N − min_episode_len]` 均勻抽樣
  （env `np_random`），obs buffer 以 `[t0 − slide_window, t0)` 填充；另支援診斷用
  `reset(options={"episode_start": t0})`。預設 False，eval / valid env 不受影響（smoke sha256 old == new）。
  起因：L-S6B-03「固定起點 → 起點記憶」的儀器缺口
- `tools/mcts_oracle/s6b_transition_timing.py`：`--train-windows / --window-len / --exclude-front / --shift-null`
  （K 個隨機 train 窗、Poisson chance 基準、circular-shift recall null）；預設參數重現原模式
- 新增 `tools/well_gen/wbr1_p1_sep.py`（raw-vs-feature 可分性 probe）與 `tools/mcts_oracle/test_wbr1_random_start_smoke.py`

HH-37 審查後補上的兩道 fail-fast（旗標開啟才會到達的路徑，預設關時逐 bit 不變）：

- `min_episode_len` 大到抽樣區間為空（`n − min_episode_len <= slide_window`）時 `raise ValueError`，
  不再靜默退回固定起點——靜默降級正是 L-S6B-03 要修掉的狀態，訓練會照跑而報告照寫「已開隨機起點」
- `MultiTargetEnv.reset()` 不走 base reset，旗標在 `multi_*` env_mode 下無實作；開啟時
  `raise NotImplementedError` 而非靜默無效。`run.random_episode_start` 僅 `single_*` env_mode 生效
- `test_wbr1_random_start_smoke.py` 新增 `--expect-train / --expect-valid`：摘要比對由腳本判定並以非 0 退出，不靠人眼比 hex
- 新增 `tests/test_random_episode_start.py`（HH-44 HIGH）：合成資料、不讀 `Datas/`、不連 DB，涵蓋兩道 raise、
  旗標關閉時的固定起點（single / multi 皆測）、起點區間與 seed 可重現性、obs buffer 對齊 `[t0 − sw, t0)`

受影響 lesson：無（新儀器）。L-WBR1-01 的讀數產生於上述 commit（`9ed6411` / `170e331`），
`platform_version` 記 `"<1.0.0 (9ed6411)"`。`feat/random-episode-start` 為同一組程式碼的 rebase 版，本版 merge 後即被取代。

## 1.2.0 — 2026-09-23

`data_manifest_hash` 改為**在合併實際執行前就算得出來**：打包檔條目改用「成員身分」
（`sha256("<成員路徑>|<成員 sha256>" 逐行)`）參與 hash，不再用打包檔自己的 sha256。
打包檔自身的 sha 移到 `file_sha256`（apply 後才有值），`size_bytes` 未實體化時為 `null`
（改由 `members_bytes` 記成員總和）。

起因：HH-16 正式合併時發現 dry-run 與 apply 的 hash 不同——dry-run 階段 `.npz` 還不存在，
4 個 pack 條目的 sha 是空字串。這違反 `data_manifest_hash` 的用途（`campaign.yaml` 要在**開跑前**比對），
而且 `.npz` 的壓縮位元組會隨 numpy／zlib 版本漂移，換台機器重打包就對不上。

版號取 MINOR 而非 MAJOR：`principles/data_contracts.md` §4 的欄位與用途不變，只是把「算不出來的定義」
換成「算得出來的定義」；目前沒有任何 lesson 引用過舊的 hash 值（正本 2026-09-23 才首次產生）。
既有正本不需重產，重跑一次冪等 `--apply` 即可刷新 `MANIFEST.yaml`。

## 1.1.0 — 2026-09-23

新增儀器 `tools/data_manifest/`（向後相容，無既有 lesson 受影響）：跨機 `Datas` 合併器。
把 research-datas 分享的 `_incoming/<host>/Datas/` 併成正本 `Datas/` + `MANIFEST.yaml`，
實作 `principles/data_contracts.md` §4：sha256 去重、同路徑異內容加 `.<host>` 後綴並標 conflict、
同**子目錄**小檔（< 1 MB 且 ≥ 100 個）打包成 `.npz`（根目錄預設不打包，避免既有程式碼直接引用的
`Datas/<symbol>…` 消失；`--pack-root` 可明示打開）、寫入冪等（暫名 rename）。
`data_manifest_hash` 只由「路徑 + sha256」決定，供 `campaign.yaml` 開跑前比對。

## 1.0.0 — 2026-09-21

基準版。三條長分支（`autoresearch` / `tw-daily` / `tooling/device-bench`）整併進 `main`（`a6078c6`），
舊 tip 封存為 `archive/*-20260921` tag。此前的 lesson 一律視為 `platform_version: "<1.0.0 (<commit>)"`。

已知歷史儀器修正（影響 lesson 標記，供 Librarian Pass 2 起點）：
- `0b5aac7` dh_ce_probe close_time 錯位（15 天特徵 lookahead）→ Stage 1/2/2b corrigendum
- `176a88a` s6 sr_breakout level 以前收為參考（原 cur-close 使突破不可滿足）
- Stage 6b post-hoc（`2bbcc83`）：BC 克隆率 0.99 為 episode 固定起點記憶 → 克隆率宣稱一律改轉換層 + chance baseline

> Pass 2 已完成（2026-09-29，HH-84）：上面三條連同其餘 15 筆已梳理進
> [`autoresearch/instrument_fixes.yaml`](autoresearch/instrument_fixes.yaml)（2026-05-07 ～ 2026-09-18，共 18 筆），
> 18 條 lesson 的 `invalidated_by` 已回填。該檔是儀器 bug 時間線的正本，本節僅留歷史入口。
> 註：`2bbcc83` 是**發現**件，對應的儀器修正記為 `9ed6411`（flag-gated 隨機 episode 起點）。
