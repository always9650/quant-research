import os
import warnings

from typing import Any, Dict, List, Optional, Union

import gymnasium as gym
import numpy as np
import pandas as pd
import optuna

from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, EventCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecEnv

class PerformanceMetricCollector(BaseCallback):
    """
    一個在 evaluate_policy 期間收集績效指標和專家獎勵的回呼。
    """
    def __init__(self, performance_metrics: Any, log_expert_rewards: bool, verbose: int = 0):
        super().__init__(verbose)
        self.performance_metrics = performance_metrics
        self.log_expert_rewards = log_expert_rewards
        # 用於儲存每個 episode 的結果
        self.episode_results = []
        self.accumulated_expert_rewards = {}

    def _on_step(self) -> bool:
        # VecEnv 會將 info 字典包裝在一個列表中
        info = self.locals['infos'][0]

        # 在每一步收集專家獎勵
        if self.log_expert_rewards:
            current_expert_rewards = info.get("expert_rewards", {})
            for key, val in current_expert_rewards.items():
                if key not in self.accumulated_expert_rewards:
                    self.accumulated_expert_rewards[key] = []
                self.accumulated_expert_rewards[key].append(val)

        # 在 episode 結束時收集最終指標
        if self.locals['dones']:
            trade_log = info.get('final_trade_log', [])
            portfolio_value_history = info.get('final_portfolio_value_history', [])
            dates = info.get('final_dates', None)

            if trade_log and portfolio_value_history and dates is not None:
                # 計算核心指標
                metrics = self.performance_metrics.calculate_metrics(
                    trade_log=trade_log,
                    portfolio_value_history=portfolio_value_history
                )
                # 將所有需要的原始數據和計算結果打包在一起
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
        """回傳收集到的所有 episode 的結果包。"""
        return self.episode_results

    def reset(self):
        """重置內部狀態以便重複使用。"""
        self.episode_results = []
        self.accumulated_expert_rewards = {}


class MultiEnvEvalCallback(EventCallback):
    """
    Callback for evaluating an agent on multiple environments (train and eval).
    """

    def __init__(
        self,
        eval_env: Union[gym.Env, VecEnv],
        train_env: Union[gym.Env, VecEnv],
        hp: Any = None,
        callback_on_new_best: Optional[BaseCallback] = None,
        callback_after_eval: Optional[BaseCallback] = None,
        n_eval_episodes: int = 5,
        deterministic: bool = True,
        render: bool = False,
        verbose: int = 1,
        warn: bool = True,
        performance_metrics: Any = None,
    ):
        super().__init__(callback_after_eval, verbose=verbose)

        self.callback_on_new_best = callback_on_new_best
        self.n_eval_episodes = n_eval_episodes
        self.hp = hp
        self.eval_freq = self.hp.evaluation_interval * self.hp.rollout_length
        self.best_metric_value = -np.inf
        self.last_mean_reward = -np.inf
        self.deterministic = deterministic
        self.render = render
        self.warn = warn
        self.enable_log_expert_rewards = self.hp.enable_log_expert_rewards

        # Convert to VecEnv for consistency
        if not isinstance(eval_env, VecEnv):
            eval_env = DummyVecEnv([lambda: eval_env])
        
        self.performance_metrics = performance_metrics if performance_metrics is not None else None

        self.eval_env = eval_env
        self.train_env = train_env # Store train_env as well
        self.best_model_save_path = self.hp.model_dir
        self.log_path = self.hp.log_dir
        
        self.latest_eval_metric = -np.inf

        self.best_model_timesteps = 0
        self.early_stop_timesteps = float('inf')
        self.n_warmup_steps = int(self.hp.total_timesteps * 0.3) if self.hp and hasattr(self.hp, 'total_timesteps') else 0

    def _init_callback(self) -> None:
        if self.train_env is not None and not isinstance(self.training_env, type(self.eval_env)):
            warnings.warn("Training and evaluation environments are not of the same type" f"{self.training_env} != {self.eval_env}")

        if self.best_model_save_path is not None:
            os.makedirs(self.best_model_save_path, exist_ok=True)
        if self.log_path is not None:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def _on_step(self) -> bool:
        if self.hp.enable_earlystop and self.num_timesteps > self.early_stop_timesteps:
            if self.verbose > 0:
                print(f"Early stopping at timestep {self.num_timesteps} as it exceeds the threshold of {self.early_stop_timesteps}.")
            return False

        continue_training = True

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if self.hp.enable_eval_on_train_set:
                if self.verbose > 0:
                    print("Evaluating on a random training episode...")
                self._evaluate_on_env(self.train_env, 'eval_on_train_set', n_episodes=1)

            if self.verbose > 0:
                print("Evaluating on all validation episodes...")
            self._evaluate_on_env(self.eval_env, 'eval_on_valid_set', n_episodes='all')

            if self.callback is not None:
                continue_training = self.callback.on_step()

        return continue_training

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

        for key in eval_keys:
            if key:
                env.env_method("set_active_data", key)
            
            metric_collector.reset()

            evaluate_policy(
                self.model,
                env,
                n_eval_episodes=1,
                render=self.render,
                deterministic=self.deterministic,
                callback=metric_collector,
                warn=self.warn,
            )
            
            all_results.extend(metric_collector.get_results())

        if all_results:
            self._process_and_log_results(all_results, tag, symbol_names=symbol_names)

    def _process_and_log_results(self, all_results: List[Dict], tag: str, symbol_names: Optional[List[str]] = None):
        if not all_results:
            if self.verbose > 0:
                print(f"No results collected during evaluation for tag '{tag}'.")
            return

        all_metrics = [res["metrics"] for res in all_results]

        aggregated_metrics = {}
        for key in all_metrics[0].keys():
            if isinstance(all_metrics[0][key], (int, float)):
                aggregated_metrics[key] = [m[key] for m in all_metrics]

        if self.verbose > 0:
            print(f"--- Metrics for {tag} ---")

        for key, values in aggregated_metrics.items():
            mean_val = np.mean(values)
            max_val = np.max(values)
            
            if self.hp.mode in ["train", "tune", "retrain"]:
                self.logger.record(f"{tag}/{key}_mean", mean_val)
                self.logger.record(f"{tag}/{key}_max", max_val)

            if self.verbose > 0:
                print(f"{key}: Mean={mean_val:.3f}, Max={max_val:.3f}")
        
        if self.hp.mode in ["train", "tune", "retrain"]:
            self._save_best_model(aggregated_metrics, tag)
            self.logger.dump(self.n_calls)

    def _save_best_model(self, aggregated_metrics: Dict[str, List[float]], tag: str):
        """
        Saves the best model based on a primary validation metric.
        """
        metric_mapping = {
            "sharpe_ratio": "Sharpe Ratio",
            "total_assets": "total_assets",
            "profit_factor": "profit_factor"
        }

        primary_metric_name_hp = self.hp.metric_for_best_model if self.hp else 'sharpe_ratio'
        primary_metric_key = metric_mapping.get(primary_metric_name_hp, 'Sharpe Ratio')
        
        primary_metric_mean = np.mean(aggregated_metrics.get(primary_metric_key, [-np.inf]))

        if self.num_timesteps < self.n_warmup_steps:
            if self.verbose > 0:
                print(f"Skipping best model check during warmup period ({self.num_timesteps} < {self.n_warmup_steps} timesteps).")
            return
        
        if 'valid' in tag:
            self.latest_eval_metric = primary_metric_mean
            
            if self.verbose > 0:
                print(f"Current mean {primary_metric_key}: {primary_metric_mean:.3f}")
                print(f"Best mean {primary_metric_key}: {self.best_metric_value:.3f}")

            if primary_metric_mean > self.best_metric_value:
                if self.verbose > 0:
                    print(f"New best model found for tag '{tag}'!")
                self.best_metric_value = primary_metric_mean
                
                self.best_model_timesteps = self.num_timesteps
                self.early_stop_timesteps = int(self.num_timesteps * 1.05)
                if self.verbose > 0:
                    print(f"Updating early stop timestep to: {self.early_stop_timesteps}")

                if self.best_model_save_path is not None:
                    tensorboard_log_dir = self.logger.get_dir()
                    tensorboard_name = os.path.basename(tensorboard_log_dir) if tensorboard_log_dir else "model"
                    
                    metric_filename_key = primary_metric_key.replace(' ', '_')
                    model_filename = (
                        f"Best_model_{tensorboard_name}_{metric_filename_key}_"
                        f"{primary_metric_mean:.3f}_timesteps_{self.num_timesteps}"
                    )
                    save_path = os.path.join(self.best_model_save_path, model_filename)

                    self.model.save(save_path)
                    if self.verbose > 0:
                        print(f"Saving new best model to {save_path}.zip")


class OptunaPruningCallback(BaseCallback):
    """
    Callback for pruning unpromising trials in Optuna.
    """

    def __init__(self, trial: "optuna.Trial", eval_callback: MultiEnvEvalCallback, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.trial = trial
        self.eval_callback = eval_callback

    def _on_step(self) -> bool:
        latest_metric = self.eval_callback.latest_eval_metric

        self.trial.report(latest_metric, self.n_calls)

        if self.trial.should_prune():
            message = f"Trial {self.trial.number} pruned at step {self.n_calls} with metric {latest_metric:.4f}."
            if self.verbose > 0:
                print(message)
            raise optuna.exceptions.TrialPruned(message)

        return True