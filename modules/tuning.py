import gc
import math
import traceback
from contextlib import contextmanager

import optuna
import torch

from modules.params import Hyperparameters
from modules.params_run import TUNE_LEARNING_RATE_RANGE
from modules.callback import build_callbacks, EvalContext
from modules.feedback import KLINE_WEIGHT_FEEDBACK_TYPES
from modules.performance_metrics import PerformanceMetrics
from modules.train import _build_model

# learning_rate 搜尋範圍的預設值與 RunConfig 欄位共用同一組常數（modules/params_run.py）。
DEFAULT_TUNE_LR_MIN, DEFAULT_TUNE_LR_MAX = TUNE_LEARNING_RATE_RANGE

# 每個 trial 只訓練 total_timesteps 的 1/TUNE_TRIAL_DIVISOR（舊版寫死 `/ 20`）。
TUNE_TRIAL_DIVISOR = 20

# 只有 kline 規則（含包住 kline 的 combined 系列）會讀的六個權重。
_KLINE_WEIGHT_SPACE = (
    ("expert_reward_weight_profit_factor", 0.1, 5.0),
    ("expert_reward_weight_rsi_signal", 0.1, 1.0),
    ("expert_reward_weight_macd_cross_signal", 0.1, 1.0),
    ("expert_reward_weight_candlestick_pattern", 0.1, 1.0),
    ("expert_reward_weight_complete_trade", 0.1, 1.0),
    ("expert_reward_weight_hold_incentive", 0.1, 1.0),
)


def trial_timesteps(hp) -> int:
    """一個 tune trial 實際交給 ``model.learn`` 的步數。"""
    return int(hp.total_timesteps // TUNE_TRIAL_DIVISOR)


def eval_timesteps(hp, n_envs: int = 1) -> int:
    """第一次評估觸發時的 timesteps。

    ``EvalCallback._on_step`` 在 ``n_calls % (evaluation_interval × n_steps) == 0`` 時評估；
    ``n_calls`` 每次 vec step 加 1，一次 vec step 推進 ``n_envs`` 個 timesteps。
    """
    return int(hp.evaluation_interval) * int(hp.n_steps) * int(n_envs)


def learned_timesteps(hp, n_envs: int = 1) -> int:
    """``model.learn(trial_timesteps)`` 實際跑到的 timesteps：PPO 以整個 rollout 為單位推進，
    直到 num_timesteps ≥ 要求值，所以會無條件進位到 ``n_steps × n_envs`` 的倍數。"""
    per_rollout = int(hp.n_steps) * int(n_envs)
    return -(-trial_timesteps(hp) // per_rollout) * per_rollout


def check_trial_reaches_eval(hp, n_envs: int = 1) -> None:
    """trial 的步數若到不了第一次評估，立刻 raise（否則每個 trial 都 FAIL、跑完 50 個才報錯）。"""
    needed = eval_timesteps(hp, n_envs)
    learned = learned_timesteps(hp, n_envs)
    if learned >= needed:
        return
    per_rollout = int(hp.n_steps) * int(n_envs)
    rollouts = learned // per_rollout
    # 進位後至少要 evaluation_interval 個 rollout ⇔ trial 步數 > (evaluation_interval − 1) × per_rollout
    min_total = ((int(hp.evaluation_interval) - 1) * per_rollout + 1) * TUNE_TRIAL_DIVISOR
    hint = (f"把 --ppo.total_timesteps 提高到 ≥ {min_total}"
            + (f"，或把 --run.evaluation_interval 降到 ≤ {rollouts}" if rollouts >= 1 else ""))
    raise ValueError(
        f"tune 的每個 trial 只訓練 {trial_timesteps(hp)} 步（total_timesteps {hp.total_timesteps} / "
        f"{TUNE_TRIAL_DIVISOR}，進位到整個 rollout 是 {learned} 步），但第一次評估要到 {needed} 步"
        f"（evaluation_interval {hp.evaluation_interval} × n_steps {hp.n_steps} × n_envs {n_envs}）："
        f"每個 trial 都不會有分數。{hint}。"
    )


def pruner_warmup(hp) -> tuple:
    """MedianPruner 的 (n_warmup_steps, interval_steps)，以 trial 實際步數為基準。"""
    steps = trial_timesteps(hp)
    warmup = int(steps * 0.3)
    return warmup, max(1, int(warmup * 0.1))


def check_tune_search(hp) -> None:
    """tune 的搜尋設定（`run.tune_*`）在載入資料前檢查：試驗數 ≥ 1、learning_rate 範圍 0 < min < max。"""
    n_trials = int(hp.tune_n_trials)
    lr_min, lr_max = float(hp.tune_learning_rate_min), float(hp.tune_learning_rate_max)
    if n_trials < 1:
        raise ValueError(f"--run.tune_n_trials 必須 ≥ 1，收到 {n_trials}")
    if not (0.0 < lr_min < lr_max and math.isfinite(lr_max)):
        raise ValueError(
            "--run.tune_learning_rate_min／max 必須滿足 0 < min < max（log 尺度搜尋），"
            f"收到 min={lr_min!r} max={lr_max!r}")


def suggest_params(trial: optuna.Trial, feedback_type: str,
                   lr_range: tuple = (DEFAULT_TUNE_LR_MIN, DEFAULT_TUNE_LR_MAX)) -> dict:
    """本 trial 的搜尋值；kline 權重只在會讀它們的 feedback_type 下搜尋。"""
    lr_min, lr_max = lr_range
    params = {
        "learning_rate": trial.suggest_float("learning_rate", lr_min, lr_max, log=True),
        "gamma": trial.suggest_float("gamma", 0.9, 0.9999),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.9, 0.99),
        "ent_coef": trial.suggest_float("ent_coef", 0.01, 0.1),
        "clip_range": trial.suggest_float("clip_range", 0.1, 0.2),
    }
    if feedback_type in KLINE_WEIGHT_FEEDBACK_TYPES:
        for name, low, high in _KLINE_WEIGHT_SPACE:
            params[name] = trial.suggest_float(name, low, high)
    return params


@contextmanager
def applied_params(hp, params: dict):
    """trial 期間把搜尋值寫進共用的 hp，結束時（含例外）還原。

    不用副本：環境的 reward 模組（例如 ``modules/feedback/kline.py``）在每一步讀它建立時拿到的
    那個 hp 物件，副本上的權重永遠到不了環境。
    """
    saved = {name: getattr(hp, name) for name in params}
    try:
        for name, value in params.items():
            setattr(hp, name, value)
        yield hp
    finally:
        for name, value in saved.items():
            setattr(hp, name, value)


def objective(
    trial: optuna.Trial,
    hp: Hyperparameters,
    train_env,
    eval_env,
    performance_metrics: PerformanceMetrics,
) -> float:
    """Optuna 的 objective：在預先建好的環境上跑一個短訓練 trial，回傳最佳驗證指標。"""
    params = suggest_params(trial, getattr(hp, "feedback_type", "kline"),
                            lr_range=(hp.tune_learning_rate_min, hp.tune_learning_rate_max))
    with applied_params(hp, params):
        return _run_trial(trial, hp, train_env, eval_env, performance_metrics)


def _run_trial(trial, hp, train_env, eval_env, performance_metrics) -> float:
    model = _build_model(hp, train_env, tensorboard_log=None, verbose=0)
    eval_ctx = EvalContext()
    callback_list = build_callbacks(
        hp=hp,
        eval_env=eval_env,
        train_env=train_env,
        performance_metrics=performance_metrics,
        trial=trial,
        eval_ctx=eval_ctx,
        verbose=0,
    )

    try:
        model.learn(total_timesteps=trial_timesteps(hp), callback=callback_list)
    except optuna.exceptions.TrialPruned as e:
        print(f"Trial {trial.number} pruned: {e}")
        raise
    except Exception:
        # 崩潰的 trial 不給分數：記下 traceback 後重新拋出，由 study.optimize(catch=...)
        # 標成 FAIL。回傳哨兵分數（舊版 -1.0）會讓崩潰 trial 排在負分的正常 trial 前面。
        tb = traceback.format_exc()
        print(f"Trial {trial.number} failed:\n{tb}")
        trial.set_user_attr("error", tb)
        raise
    finally:
        # 資源清理（環境的清理在 study 結束後進行）
        del model
        del callback_list
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    best_score = eval_ctx.best_metric
    if not math.isfinite(best_score):
        # 沒有任何一次評估完成：沒有可比較的分數，同樣標成 FAIL 而不是給哨兵值。
        trial.set_user_attr("error", "no finite best_metric (no evaluation completed)")
        raise RuntimeError(f"Trial {trial.number}: no evaluation produced a finite metric")
    return best_score
