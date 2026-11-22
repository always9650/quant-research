import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import gymnasium as gym
import numpy as np
import optuna
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EventCallback
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, sync_envs_normalization
from stable_baselines3.common.logger import TensorBoardOutputFormat
from stable_baselines3.common.callbacks import CheckpointCallback

from modules.performance_metrics import METRIC_DISPLAY_NAMES
from modules.metric_direction import MINIMIZE_METRICS as _MINIMIZE_METRICS


# 這些 expert_rewards 分量的 scalar 對分析無幫助，不累積也不記錄（節省記憶體）
SKIP_EXPERT_REWARD_KEYS = {'bankruptcy_penalty', 'liquidation_penalty'}

# C3: best-model 選擇方向 —— `_MINIMIZE_METRICS`（越小越好）定義在 modules/metric_direction.py，
# 與 tools/compare_runs.py 共用同一份。


# ── EvalContext ───────────────────────────────────────────────────────────────

@dataclass
class EvalContext:
    """
    Callbacks 之間共享的評估狀態。
    由 build_callbacks() 建立一個實例並注入所有相關 callback。
    優於 self.locals dict：型別安全、IDE autocomplete、不依賴 SB3 內部實作。
    """
    latest_metric: float = float('-inf')
    best_metric: float = float('-inf')
    early_stop_timesteps: float = float('inf')
    aggregated_metrics: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)
    expert_rewards: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)

class PerformanceMetricCollector(BaseCallback):
    """
    一個在 evaluate_policy 期間收集績效指標和專家獎勵的回呼。
    """
    def __init__(self, performance_metrics: Any, log_expert_rewards: bool, verbose: int = 0):
        super().__init__(verbose)
        self.performance_metrics = performance_metrics
        self.log_expert_rewards = log_expert_rewards
        self.episode_results = []
        self.accumulated_expert_rewards = {}

    def on_eval_step(self, locals_: Dict[str, Any], globals_: Dict[str, Any]) -> None:
        """
        This method will be called by the eval_callback function
        """
        self.locals = locals_
        self.globals = globals_
        self._on_step()

    def _on_step(self) -> bool:
        info = self.locals['infos'][0]
        if self.log_expert_rewards:
            current_expert_rewards = info.get("expert_rewards", {})
            for key, val in current_expert_rewards.items():
                if key in SKIP_EXPERT_REWARD_KEYS:
                    continue
                if key not in self.accumulated_expert_rewards:
                    self.accumulated_expert_rewards[key] = []
                self.accumulated_expert_rewards[key].append(val)
        if self.locals['dones']:
            trade_log = info.get('final_trade_log', [])
            portfolio_value_history = info.get('final_portfolio_value_history', [])
            dates = info.get('final_dates', None)
            if trade_log and portfolio_value_history and dates is not None:
                metrics = self.performance_metrics.calculate_metrics(
                    trade_log=trade_log,
                    portfolio_value_history=portfolio_value_history
                )
                result_package = {
                    "metrics": metrics,
                    "trade_log": trade_log,
                    "portfolio_value_history": portfolio_value_history,
                    "dates": dates,
                    "expert_rewards": self.accumulated_expert_rewards
                }
                self.episode_results.append(result_package)
        return True

    def get_results(self) -> List[Dict[str, Any]]:
        return self.episode_results

    def reset(self):
        self.episode_results = []
        self.accumulated_expert_rewards = {}

class MaskableEvalCallback(EventCallback):
    """
    Callback for evaluating an agent on multiple environments, with maskable actions.
    Writes aggregated metrics to EvalContext (and self.locals for SB3 compatibility).
    """
    def __init__(
        self,
        eval_env: Union[gym.Env, VecEnv],
        train_env: Union[gym.Env, VecEnv],
        hp: Any,
        performance_metrics: Any,
        eval_ctx: Optional["EvalContext"] = None,
        n_eval_episodes: int = 1,
        deterministic: bool = True,
        render: bool = False,
        verbose: int = 0,
        warn: bool = True,
        use_masking: bool = True,
    ):
        super().__init__(None, verbose=verbose)
        self.n_eval_episodes = n_eval_episodes
        self.hp = hp
        self.eval_ctx = eval_ctx
        self.eval_freq = self.hp.evaluation_interval * self.hp.n_steps
        self.deterministic = deterministic
        self.render = render
        self.warn = warn
        self.performance_metrics = performance_metrics
        self.enable_log_expert_rewards = self.hp.enable_log_expert_rewards
        self.use_masking = use_masking

        if not isinstance(eval_env, VecEnv):
            eval_env = DummyVecEnv([lambda: eval_env])

        self.eval_env = eval_env
        self.train_env = train_env

    def _init_callback(self) -> None:
        if self.train_env is not None and not isinstance(self.training_env, type(self.eval_env)):
            warnings.warn("Training and evaluation environments are not of the same type" f"{self.training_env} != {self.eval_env}")

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if self.model.get_vec_normalize_env() is not None:
                sync_envs_normalization(self.training_env, self.eval_env)

            if self.hp.enable_eval_on_train_set:
                if self.verbose > 0:
                    print("Evaluating on a random training episode...")
                self._evaluate_on_env(self.train_env, 'eval_on_train_set', n_episodes=1)

            if self.verbose > 0:
                print("Evaluating on all validation episodes...")
            self._evaluate_on_env(self.eval_env, 'eval_on_valid_set', n_episodes='all')

        return True

    def _evaluate_on_env(self, env: VecEnv, tag: str, n_episodes: Union[int, str]):
        try:
            data_keys = list(env.get_attr("datas")[0].keys())
        except (AttributeError, IndexError):
            data_keys = [None]

        if n_episodes == 'all':
            eval_keys = data_keys
            symbol_names = data_keys
        else:
            eval_keys = [None] * n_episodes
            symbol_names = [None] * n_episodes

        all_results = []
        metric_collector = PerformanceMetricCollector(
            performance_metrics=self.performance_metrics,
            log_expert_rewards=self.enable_log_expert_rewards
        )

        def eval_callback(locals_: Dict[str, Any], globals_: Dict[str, Any]) -> None:
            metric_collector.on_eval_step(locals_, globals_)

        # reward_dist v3: run.eval_hysteresis_n > 0 → 遲滯門檻執行器取代 argmax rollout
        # （metric 計算在執行後軌跡上；train env 不動；預設 0.0 = 既有行為）
        hyst_n = float(getattr(self.hp, 'eval_hysteresis_n', 0.0) or 0.0)

        for key in eval_keys:
            if key:
                env.env_method("set_active_data", key)

            metric_collector.reset()

            if hyst_n > 0.0:
                self._hysteresis_rollout(env, hyst_n, eval_callback)
            else:
                evaluate_policy(
                    self.model,
                    env,
                    n_eval_episodes=self.n_eval_episodes,
                    render=self.render,
                    deterministic=self.deterministic,
                    callback=eval_callback,
                    warn=self.warn,
                    use_masking=self.use_masking,
                )

            all_results.extend(metric_collector.get_results())

        if all_results:
            all_metrics = [res["metrics"] for res in all_results]
            aggregated: Dict[str, List[float]] = {}
            for metric_key in all_metrics[0].keys():
                if isinstance(all_metrics[0][metric_key], (int, float)):
                    aggregated[metric_key] = [m[metric_key] for m in all_metrics]

            # Write to EvalContext (primary) and self.locals (backward compat)
            if self.eval_ctx is not None:
                self.eval_ctx.aggregated_metrics[tag] = aggregated
            self.locals[f'aggregated_metrics_{tag}'] = aggregated
            self.locals[f'symbol_names_{tag}'] = symbol_names

            # expert_rewards 跨 episode 合併（key → 全 step list）
            if self.enable_log_expert_rewards:
                merged_er: Dict[str, List[float]] = {}
                for res in all_results:
                    for key, vals in res.get("expert_rewards", {}).items():
                        merged_er.setdefault(key, []).extend(vals)
                if merged_er:
                    if self.eval_ctx is not None:
                        self.eval_ctx.expert_rewards[tag] = merged_er
                    self.locals[f'expert_rewards_{tag}'] = merged_er

    def _hysteresis_rollout(self, env: VecEnv, n: float, eval_callback) -> None:
        """遲滯門檻執行器 rollout（run.eval_hysteresis_n > 0 時取代 evaluate_policy）。

        狀態機語義 = modules/hysteresis.py（與 threshold_hysteresis_rollout.py 同源）：
        機率 = masked 3-class；desired 被 mask 禁止時當前 target 合法則續持否則 FLAT。
        每 step 以 evaluate_policy 相容的 locals dict 呼叫 eval_callback（餵
        PerformanceMetricCollector）。僅支援 MultiDiscrete([3]) target-state 三態。
        """
        import torch
        from modules.hysteresis import desired_action, resolve_mask_fallback

        for _ in range(self.n_eval_episodes):
            obs = env.reset()
            dones = np.array([False])
            pos_sign = 0
            with torch.no_grad():
                while not dones[0]:
                    mask = np.asarray(env.env_method("action_masks")[0], dtype=bool)
                    obs_t, _ = self.model.policy.obs_to_tensor(obs)
                    dist = self.model.policy.get_distribution(obs_t)
                    dist.apply_masking(torch.as_tensor(mask[None, :]))
                    p = dist.distributions[0].probs.detach().cpu().numpy()[0]

                    a = resolve_mask_fallback(desired_action(p, pos_sign, n), mask, pos_sign)

                    obs, rewards, dones, infos = env.step(np.array([[a]]))
                    pos_sign = int(np.sign(infos[0].get("current_position", 0)))
                    eval_callback({"infos": infos, "dones": dones}, {})


class LogResultsCallback(BaseCallback):
    """
    A callback to log the evaluation results to TensorBoard.
    Reads aggregated metrics from EvalContext (primary) or self.locals (fallback).
    Writes latest_metric back to EvalContext.
    """
    def __init__(self, hp: Any, eval_ctx: Optional["EvalContext"] = None,
                 interval_steps: int = 0, verbose: int = 0):
        super().__init__(verbose)
        self.hp = hp
        self.eval_ctx = eval_ctx
        self.interval_steps = interval_steps if interval_steps > 0 else self.hp.evaluation_interval * self.hp.n_steps
        self._primary_key = METRIC_DISPLAY_NAMES.get(
            self.hp.metric_for_best_model,
            METRIC_DISPLAY_NAMES["sharpe_ratio"],
        )

    def _on_step(self) -> bool:
        if self.hp.mode not in ["train", "tune", "retrain"]:
            return True

        if self.num_timesteps > 0 and self.num_timesteps % self.interval_steps == 0:
            for tag in ['eval_on_train_set', 'eval_on_valid_set']:
                if tag == 'eval_on_train_set' and not self.hp.enable_tb_log_trainset:
                    continue
                aggregated = (
                    self.eval_ctx.aggregated_metrics.get(tag)
                    if self.eval_ctx is not None
                    else self.locals.get(f'aggregated_metrics_{tag}')
                )
                if not aggregated:
                    continue

                if self.verbose > 0:
                    print(f"--- Metrics for {tag} ---")

                for key, values in aggregated.items():
                    mean_val = float(np.mean(values))
                    std_val = float(np.std(values)) if len(values) > 1 else 0.0
                    self.logger.record(f"{tag}/{key}_mean", mean_val)
                    self.logger.record(f"{tag}/{key}_std", std_val)
                    if self.verbose > 0:
                        print(f"{key}: Mean={mean_val:.3f}, Std={std_val:.3f}")

                if 'valid' in tag:
                    latest = float(np.mean(aggregated.get(self._primary_key, [-np.inf])))
                    if self.eval_ctx is not None:
                        self.eval_ctx.latest_metric = latest
                    self.locals['latest_eval_metric'] = latest

                self._log_expert_rewards(tag)

            self.logger.dump(self.num_timesteps)
        return True

    def _log_expert_rewards(self, tag: str) -> None:
        """寫 expert_rewards 分量 scalar（mean/nonzero_mean/nonzero_ratio/max/final）+ histogram。"""
        if not getattr(self.hp, 'enable_log_expert_rewards', False):
            return
        er = (
            self.eval_ctx.expert_rewards.get(tag)
            if self.eval_ctx is not None
            else self.locals.get(f'expert_rewards_{tag}')
        )
        if not er:
            return

        # 取得 SB3 TB writer 供 histogram 寫入（scalar 走 self.logger）
        tb_writer = None
        for fmt in self.logger.output_formats:
            if isinstance(fmt, TensorBoardOutputFormat):
                tb_writer = fmt.writer
                break

        for key, values in er.items():
            if not values or key in SKIP_EXPERT_REWARD_KEYS:
                continue
            arr = np.asarray(values, dtype=np.float32)
            is_counter = key.endswith('_count')
            if is_counter:
                # 累積計數器：取最終值（episode 末端 = max）
                self.logger.record(f"{tag}/feedback/{key}_final", float(arr.max()))
            else:
                # Keep only signal-bearing aggregates: sparsity × intensity.
                # Removed: _mean (derivable as nz_mean × nz_ratio), _max (single-point spike).
                nonzero = arr[arr != 0.0]
                nz_ratio = float(len(nonzero)) / float(len(arr))
                nz_mean = float(nonzero.mean()) if len(nonzero) > 0 else 0.0
                self.logger.record(f"{tag}/feedback/{key}_nonzero_mean", nz_mean)
                self.logger.record(f"{tag}/feedback/{key}_nonzero_ratio", nz_ratio)
                if tb_writer is not None and len(nonzero) > 0:
                    tb_writer.add_histogram(
                        f"{tag}/feedback/{key}_hist", nonzero, self.num_timesteps
                    )


class SaveBestModelCallback(BaseCallback):
    """
    A callback to save the best model based on a validation metric.
    Reads from EvalContext (primary) or self.locals (fallback).
    Writes early_stop_timesteps back to EvalContext.
    """
    def __init__(self, hp: Any, eval_ctx: Optional["EvalContext"] = None,
                 interval_steps: int = 0, verbose: int = 0):
        super().__init__(verbose)
        self.hp = hp
        self.eval_ctx = eval_ctx
        self.best_model_save_path = self.hp.model_dir
        self.best_model_timesteps = 0
        self.interval_steps = interval_steps if interval_steps > 0 else self.hp.evaluation_interval * self.hp.n_steps
        self._primary_key = METRIC_DISPLAY_NAMES.get(
            self.hp.metric_for_best_model,
            METRIC_DISPLAY_NAMES["sharpe_ratio"],
        )
        # C3: 方向感知 —— 部分指標「越小越好」（回撤類），不能用 current > best 選 best。
        self._higher_is_better = self._primary_key not in _MINIMIZE_METRICS

    def _init_callback(self) -> None:
        if self.best_model_save_path is not None:
            os.makedirs(self.best_model_save_path, exist_ok=True)

    def _on_step(self) -> bool:
        tag = 'eval_on_valid_set'
        aggregated = (
            self.eval_ctx.aggregated_metrics.get(tag)
            if self.eval_ctx is not None
            else self.locals.get(f'aggregated_metrics_{tag}')
        )
        if not aggregated:
            return True

        if self.num_timesteps > 0 and self.num_timesteps % self.interval_steps == 0:
            current_mean = float(np.mean(aggregated.get(self._primary_key, [-np.inf])))
            best = self.eval_ctx.best_metric if self.eval_ctx is not None else -np.inf

            if self.verbose > 0:
                print(f"Current mean {self._primary_key}: {current_mean:.3f}  Best: {best:.3f}")

            # L-V01-extended gate：要求 Total Trades_mean ≥ min_trades 才參與比較。
            # 預設 min_trades=0（停用），bug_001 C 啟用。
            min_trades = int(getattr(self.hp, 'best_model_min_trades', 0))
            if min_trades > 0:
                trades_mean = float(np.mean(aggregated.get('Total Trades', [0.0])))
                if trades_mean < min_trades:
                    if self.verbose > 0:
                        print(f"  → gated out: Total Trades_mean={trades_mean:.1f} < {min_trades}")
                    return True

            # C3: 依方向判斷是否改善；首次（best 仍為 -inf sentinel）一律視為改善。
            if best == float('-inf'):
                improved = True
            elif self._higher_is_better:
                improved = current_mean > best
            else:
                improved = current_mean < best

            if improved:
                if self.verbose > 0:
                    print("New best model found!")

                if self.eval_ctx is not None:
                    self.eval_ctx.best_metric = current_mean
                    self.eval_ctx.early_stop_timesteps = int(self.num_timesteps * 1.05)
                self.locals['early_stop_timesteps'] = int(self.num_timesteps * 1.05)
                self.best_model_timesteps = self.num_timesteps

                tensorboard_log_dir = self.logger.get_dir()
                tensorboard_name = os.path.basename(tensorboard_log_dir) if tensorboard_log_dir else "model"
                metric_filename_key = self._primary_key.replace(' ', '_')
                model_filename = f"Best{tensorboard_name}_{metric_filename_key}_{current_mean:.3f}_timesteps_{self.num_timesteps}"
                run_save_dir = os.path.join(self.best_model_save_path, tensorboard_name)
                os.makedirs(run_save_dir, exist_ok=True)
                save_path = os.path.join(run_save_dir, model_filename)
                self.model.save(save_path)

                if self.verbose > 0:
                    print(f"Saving new best model to {save_path}.zip")

        return True


class EarlyStoppingCallback(BaseCallback):
    """
    A callback to stop training early if the model performance does not improve.
    Reads early_stop_timesteps from EvalContext (primary) or self.locals (fallback).
    """
    def __init__(self, hp: Any, eval_ctx: Optional["EvalContext"] = None,
                 warmup_rate: float = 0.3, interval_steps: int = 0, verbose: int = 0):
        super().__init__(verbose)
        self.hp = hp
        self.eval_ctx = eval_ctx
        self.warmup_rate = warmup_rate
        self.interval_steps = interval_steps if interval_steps > 0 else self.hp.evaluation_interval * self.hp.n_steps

    def _on_step(self) -> bool:
        if not self.hp.enable_earlystop:
            return True

        if self.num_timesteps > 0 and self.num_timesteps % self.interval_steps == 0:
            if self.num_timesteps < self.hp.total_timesteps * self.warmup_rate:
                return True

            threshold = (
                self.eval_ctx.early_stop_timesteps
                if self.eval_ctx is not None
                else self.locals.get('early_stop_timesteps', float('inf'))
            )

            if self.num_timesteps > threshold:
                if self.verbose > 0:
                    print(f"Early stopping at timestep {self.num_timesteps} (threshold={threshold}).")
                return False

        return True


class OptunaPruningCallback(BaseCallback):
    """
    Callback for pruning unpromising trials in Optuna.
    Reads latest_metric from EvalContext (primary) or self.locals (fallback).
    """
    def __init__(self, trial: "optuna.Trial", eval_ctx: Optional["EvalContext"] = None,
                 verbose: int = 0):
        super().__init__(verbose=verbose)
        self.trial = trial
        self.eval_ctx = eval_ctx

    def _on_step(self) -> bool:
        latest = (
            self.eval_ctx.latest_metric
            if self.eval_ctx is not None
            else self.locals.get('latest_eval_metric', float('-inf'))
        )

        if latest == float('-inf'):
            return True

        self.trial.report(latest, self.num_timesteps)

        if self.trial.should_prune():
            message = f"Trial {self.trial.number} pruned at step {self.num_timesteps} with metric {latest:.4f}."
            if self.verbose > 0:
                print(message)
            raise optuna.exceptions.TrialPruned(message)

        return True


# ── RecorderSyncCallback ──────────────────────────────────────────────────────

class RecorderSyncCallback(BaseCallback):
    """
    在 model.logger 初始化完成後（learn() 內部的 _init_callback 階段），
    將 RecorderOutputFormat 注入 model.logger.output_formats。
    此後所有透過 SB3 logger 記錄的指標（PPO loss/lr、eval 績效等）
    都會同步寫入 recoder 的 TensorBoard。
    """

    def __init__(self, recorder: Any, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.recorder = recorder

    def _init_callback(self) -> None:
        for fmt in self.model.logger.output_formats:
            if isinstance(fmt, TensorBoardOutputFormat):
                # 共用 SB3 的 writer，讓 log_histogram() 也寫入 Training_{N}/
                self.recorder.writer = fmt.writer
                self.recorder.is_exist_tbpath = True
                break
        # 不注入 RecorderOutputFormat，避免 scalar 指標重複記錄至第二個目錄

    def _on_step(self) -> bool:
        return True


# ── Factory ───────────────────────────────────────────────────────────────────

def build_callbacks(
    hp: Any,
    eval_env: VecEnv,
    train_env: VecEnv,
    performance_metrics: Any,
    trial: Optional[Any] = None,
    eval_ctx: Optional[EvalContext] = None,
    recorder: Optional[Any] = None,
    verbose: int = 1,
) -> CallbackList:
    """
    建立 CallbackList，所有 callback 共享同一個 EvalContext 實例。
    如果傳入 eval_ctx，使用它（方便 tuning.py 讀取結果）；否則內部建立。
    如果傳入 recorder，注入 RecorderSyncCallback 將所有 SB3 logger 指標
    同步寫入 recoder 的 TensorBoard。
    """
    if eval_ctx is None:
        eval_ctx = EvalContext()
    # eval 為 deterministic（下方 MaskableEvalCallback deterministic=True）：
    # valid_segment_ratio=1.0 時同一 valid 窗跑兩次結果完全相同 → 維持預設 1；
    # valid_segment_ratio<1.0 時每 episode reset 抽不同隨機 valid 片段，
    # >1 的 mean 是真實方差縮減 → 由 hp.run.n_eval_episodes 控制（預設 1，行為不變）。
    n_eval_episodes = getattr(hp, 'n_eval_episodes', 1)

    cbs = []
    if recorder is not None:
        cbs.append(RecorderSyncCallback(recorder=recorder, verbose=verbose))
    cbs += [
        EarlyStoppingCallback(
            hp=hp, eval_ctx=eval_ctx,
            warmup_rate=getattr(hp, 'earlystop_warmup_rate', 0.3),
            verbose=verbose,
        ),
        MaskableEvalCallback(
            eval_env=eval_env, train_env=train_env, hp=hp,
            performance_metrics=performance_metrics,
            eval_ctx=eval_ctx,
            n_eval_episodes=n_eval_episodes,
            deterministic=True, render=False, verbose=verbose,
        ),
        LogResultsCallback(hp=hp, eval_ctx=eval_ctx, verbose=verbose),
        SaveBestModelCallback(hp=hp, eval_ctx=eval_ctx, verbose=verbose),
    ]

    if hp.enable_checkpoint:
        cbs.append(CheckpointCallback(
            save_freq=hp.checkpoint_interval,
            save_path=hp.checkpoint_dir,
            name_prefix='rl_model',
            save_replay_buffer=True,
            save_vecnormalize=True,
        ))

    if trial is not None:
        cbs.append(OptunaPruningCallback(trial=trial, eval_ctx=eval_ctx, verbose=verbose))

    return CallbackList(cbs)