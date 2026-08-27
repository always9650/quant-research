"""Device Bench 凍結規格 —— 跨機器 / 跨時間可比的唯一來源。

設計原則
--------
1. 本檔所有常數皆為**凍結值**，刻意不從 ``configs/*.yaml`` 讀取。
   Profile 會隨研究演進而變動，但量尺一旦浮動，跨時間的機器比較就失去意義。
   初始值抄自 ``configs/btcusdt_1min.yaml`` 的真實訓練 profile（2026-08-26 快照）。
2. 任何欄位變動都**必須**同步提升 ``SPEC_VERSION``。不同 SPEC_VERSION 的 L2/L3/L4
   數字禁止互相比較；L1 微基準與專案程式碼解耦，可跨 SPEC_VERSION 比較。
3. ``build_bench_hp()`` 每次呼叫都建構全新的 Hyperparameters，不修改任何共享物件。
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from modules.params import (
    DataConfig,
    FeedbackConfig,
    Hyperparameters,
    NetworkConfig,
    PPOConfig,
    RunConfig,
    TradeConfig,
)

# ══════════════════════════════════════════════════════════════════════════════
# 規格版本
# ══════════════════════════════════════════════════════════════════════════════

SPEC_VERSION = "DB-1"

# ══════════════════════════════════════════════════════════════════════════════
# 合成資料集規格（決定論；跨機器逐位相同）
# ══════════════════════════════════════════════════════════════════════════════

SYNTH_SEED = 20260826
SYMBOL = "BTCUSDT"
KLINE_FREQ = "1MIN"
PROCESSOR_VERSION = "v5"

N_BARS = 300_000                 # ≈ 208 天的 1 分 K
BAR_SECONDS = 60
START_UNIX = 1_609_459_200       # 2021-01-01T00:00:00Z
TRAIN_END_DATE = "2021-05-01"    # → train_full ≈ 172K bars
TEST_START_DATE = "2021-05-01"
TRAIN_VALID_SPLIT_RATE = 0.7     # → train ≈ 120K / valid ≈ 52K

SYNTH_INIT_PRICE = 30_000.0
SYNTH_LOG_VOL = 0.0006           # 每 bar 對數報酬標準差，貼近 BTC 1MIN 實測量級

# ══════════════════════════════════════════════════════════════════════════════
# 環境 / 網路 / PPO 規格（抄自 btcusdt_1min.yaml 真實 profile）
# ══════════════════════════════════════════════════════════════════════════════

SLIDE_WINDOW = 20
WINDOW_SIZES: Sequence[int] = (20, 50, 100)
ENV_MODE = "single_longShort"
NN_MODEL_TYPE = "Transformer"

TRANSFORMER_HIDDEN_DIM = 128
TRANSFORMER_NUM_HEADS = 4
TRANSFORMER_NUM_LAYERS = 2
TRANSFORMER_DIM_FEEDFORWARD = 512

PPO_N_STEPS = 16_384
PPO_BATCH_SIZE = 2_048
PPO_N_EPOCHS = 6
PPO_ENT_COEF = 0.05
PPO_LEARNING_RATE = 3e-4

FEEDBACK_TYPE = "risk_adjusted_sortino"
LEVERAGE = 50.0
ALLOW_DAY_TRADING = True

FIT_MODEL = "Tw_Daily"
"""刻意使用 Tw_Daily（drop_column=[]）而非 BTCUSDT。

合成資料的欄位由 processor 的 feature 定義動態產生，不保證包含 BTCUSDT profile
要 drop 的 ``BB_Width_*``。若 drop_column 指向不存在的欄位，``make_env.py`` 會多扣
feature_dim 而觸發 ``_initialize_obs_buffer`` 的寬度檢查。空 drop_column 可完全迴避。
"""

# ══════════════════════════════════════════════════════════════════════════════
# 量測規格
# ══════════════════════════════════════════════════════════════════════════════

REFERENCE_TIMESTEPS = 3_000_000
"""折算 trials/day 用的參考 trial 長度（一條完整訓練）。"""

MICRO_BATCH_SIZES: Sequence[int] = (1, 8, 32, 128, 512, 2048)
"""L1 policy forward 延遲掃描。1 = rollout 實況；2048 = PPO update 實況。"""

MICRO_MATMUL_SIZES: Sequence[int] = (512, 1024, 2048)
L2_STEPS = 20_000
"""L2 env.step 量測步數。"""

L3_TIMESTEPS_LO = PPO_N_STEPS          # 1 次 rollout + update
L3_TIMESTEPS_HI = PPO_N_STEPS * 4      # 4 次 → 兩點斜率可消去啟動成本
L3_TIMESTEPS_LO_QUICK = PPO_N_STEPS
L3_TIMESTEPS_HI_QUICK = PPO_N_STEPS * 2

L4_TIMESTEPS = PPO_N_STEPS * 2
L4_TIMESTEPS_QUICK = PPO_N_STEPS
L4_CONCURRENCY: Sequence[int] = (1, 2, 4, 6, 8, 12, 16)
L4_SCALING_FLOOR = 0.60
"""knee point 的判定門檻：per-process fps 掉到單條的此比例以下即視為過了拐點。

注意這**不是**停止掃描的條件——效率下降時總吞吐往往仍在上升，過早停手會找不到
真正的產能上限。停止條件見 ``L4_HARD_FLOOR`` 與 ``L4_REGRESSION_TOLERANCE``。"""

L4_HARD_FLOOR = 0.20
"""安全閥：per-process 效率低於此值代表機器已嚴重超載，不必再往上掃。"""

L4_REGRESSION_TOLERANCE = 0.97
"""真正的停止條件：aggregate fps 跌到前一點的此比例以下，代表已越過吞吐峰值。"""


def spec_summary() -> Dict[str, object]:
    """回傳可寫入報告的規格快照（純資料，供人工核對兩份結果是否同尺）。"""
    return {
        "spec_version": SPEC_VERSION,
        "synth_seed": SYNTH_SEED,
        "symbol": SYMBOL,
        "kline_freq": KLINE_FREQ,
        "processor_version": PROCESSOR_VERSION,
        "n_bars": N_BARS,
        "slide_window": SLIDE_WINDOW,
        "env_mode": ENV_MODE,
        "nn_model_type": NN_MODEL_TYPE,
        "transformer_hidden_dim": TRANSFORMER_HIDDEN_DIM,
        "transformer_num_layers": TRANSFORMER_NUM_LAYERS,
        "ppo_n_steps": PPO_N_STEPS,
        "ppo_batch_size": PPO_BATCH_SIZE,
        "ppo_n_epochs": PPO_N_EPOCHS,
        "feedback_type": FEEDBACK_TYPE,
        "reference_timesteps": REFERENCE_TIMESTEPS,
    }


def build_bench_hp(
    *,
    datapath: str,
    out_dir: str,
    project_name: str = "device_bench",
    total_timesteps: int = L3_TIMESTEPS_HI,
    processor_version: str = PROCESSOR_VERSION,
) -> Hyperparameters:
    """建構 benchmark 專用的 Hyperparameters（全新物件，不改動任何既有狀態）。

    所有輸出目錄都被導向 ``out_dir`` 之下，因此本函式產生的訓練**不會**寫入
    ``logs/`` / ``runs/`` / ``saved_models/``，也不會污染任何 campaign 進度。

    Parameters
    ----------
    datapath:
        合成 npy 所在目錄（絕不指向 ``Datas/``）。
    out_dir:
        benchmark 專屬輸出根目錄。
    total_timesteps:
        本次量測的訓練步數。
    processor_version:
        cache suffix 決定依據，須與 ``synth_data`` 產出的檔名一致。
    """
    if not datapath:
        raise ValueError("datapath 不可為空——benchmark 必須明確指向自有資料目錄。")
    if not out_dir:
        raise ValueError("out_dir 不可為空——benchmark 輸出必須與專案目錄隔離。")
    if total_timesteps < PPO_N_STEPS:
        raise ValueError(
            f"total_timesteps ({total_timesteps}) < n_steps ({PPO_N_STEPS})，"
            "至少要完成一次 rollout + update 才有意義。"
        )

    data = DataConfig(
        symbols=[SYMBOL],
        datapath=datapath,
        kline_freq=KLINE_FREQ,
        processor_version=processor_version,
        enable_data_process=False,       # 讀 processed cache，不在 runtime 重算特徵
        enable_data_augmentation=False,  # 決定論：關閉隨機增生
        enable_data_volume=False,
        enable_hour_minute_features=True,
        slide_window=SLIDE_WINDOW,
        window_sizes=list(WINDOW_SIZES),
        train_end_date=TRAIN_END_DATE,
        test_start_date=TEST_START_DATE,
        train_valid_split_rate=TRAIN_VALID_SPLIT_RATE,
    )
    trade = TradeConfig(
        leverage=LEVERAGE,
        allow_day_trading=ALLOW_DAY_TRADING,
    )
    network = NetworkConfig(
        env_mode=ENV_MODE,
        nn_model_type=NN_MODEL_TYPE,
        transformer_hidden_dim=TRANSFORMER_HIDDEN_DIM,
        transformer_num_heads=TRANSFORMER_NUM_HEADS,
        transformer_num_layers=TRANSFORMER_NUM_LAYERS,
        transformer_dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
    )
    ppo = PPOConfig(
        learning_rate=PPO_LEARNING_RATE,
        n_steps=PPO_N_STEPS,
        batch_size=PPO_BATCH_SIZE,
        n_epochs=PPO_N_EPOCHS,
        ent_coef=PPO_ENT_COEF,
        total_timesteps=float(total_timesteps),
    )
    feedback = FeedbackConfig(feedback_type=FEEDBACK_TYPE)
    run = RunConfig(
        mode="train",
        seed=42,
        fit_model=FIT_MODEL,
        project_name=project_name,
        log_dir=f"{out_dir}/logs/{project_name}",
        tensorboard_log_dir=f"{out_dir}/runs/{project_name}",
        model_dir=f"{out_dir}/models/{project_name}",
        checkpoint_dir=f"{out_dir}/models/{project_name}/checkpoints",
        enable_checkpoint=False,
        enable_earlystop=False,
        enable_eval_on_train_set=False,
        enable_tqdm=False,
        evaluation_interval=10_000_000,  # 短跑期間不觸發 eval，避免污染 fps
        verbose=0,
    )
    return Hyperparameters(
        data=data, trade=trade, network=network,
        ppo=ppo, feedback=feedback, run=run,
    )


def bench_cli_overrides(
    *,
    datapath: str,
    out_dir: str,
    project_name: str,
    total_timesteps: int,
    processor_version: str = PROCESSOR_VERSION,
) -> List[str]:
    """把 benchmark 規格攤平成 ``main.py`` 的 CLI 參數。

    L3/L4 以 subprocess 呼叫 ``main.py``，是為了量到**與真實 trial 完全相同的路徑**
    （含資料載入、callback、logger），而不是一條為 benchmark 特製的近似迴圈。
    """
    hp = build_bench_hp(
        datapath=datapath,
        out_dir=out_dir,
        project_name=project_name,
        total_timesteps=total_timesteps,
        processor_version=processor_version,
    )
    return [
        "--run.mode", "train",
        "--run.metric_for_best_model", "sortino_ratio",  # 與 feedback_type 配對
        "--data.symbols", SYMBOL,
        "--data.datapath", datapath,
        "--data.kline_freq", KLINE_FREQ,
        "--data.processor_version", processor_version,
        "--data.enable_data_process", "false",
        "--data.enable_data_augmentation", "false",
        "--data.enable_hour_minute_features", "true",
        "--data.slide_window", str(SLIDE_WINDOW),
        "--data.window_sizes", *[str(w) for w in WINDOW_SIZES],
        "--data.train_end_date", TRAIN_END_DATE,
        "--data.test_start_date", TEST_START_DATE,
        "--data.train_valid_split_rate", str(TRAIN_VALID_SPLIT_RATE),
        "--trade.leverage", str(LEVERAGE),
        "--trade.allow_day_trading", "true",
        "--network.env_mode", ENV_MODE,
        "--network.nn_model_type", NN_MODEL_TYPE,
        "--network.transformer_hidden_dim", str(TRANSFORMER_HIDDEN_DIM),
        "--network.transformer_num_heads", str(TRANSFORMER_NUM_HEADS),
        "--network.transformer_num_layers", str(TRANSFORMER_NUM_LAYERS),
        "--network.transformer_dim_feedforward", str(TRANSFORMER_DIM_FEEDFORWARD),
        "--ppo.n_steps", str(PPO_N_STEPS),
        "--ppo.batch_size", str(PPO_BATCH_SIZE),
        "--ppo.n_epochs", str(PPO_N_EPOCHS),
        "--ppo.ent_coef", str(PPO_ENT_COEF),
        "--ppo.learning_rate", str(PPO_LEARNING_RATE),
        "--ppo.total_timesteps", str(total_timesteps),
        "--feedback.feedback_type", FEEDBACK_TYPE,
        "--run.fit_model", FIT_MODEL,
        "--run.project_name", project_name,
        "--run.log_dir", hp.run.log_dir,
        "--run.tensorboard_log_dir", hp.run.tensorboard_log_dir,
        "--run.model_dir", hp.run.model_dir,
        "--run.checkpoint_dir", hp.run.checkpoint_dir,
        "--run.enable_checkpoint", "false",
        "--run.enable_earlystop", "false",
        "--run.enable_eval_on_train_set", "false",
        "--run.enable_tqdm", "false",
        "--run.evaluation_interval", "10000000",
        "--run.verbose", "0",
    ]
