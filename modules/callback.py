import os
import warnings
from typing import Any, Dict, List, Union

import gymnasium as gym
import numpy as np
import optuna
from stable_baselines3.common.callbacks import BaseCallback, EventCallback
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, sync_envs_normalization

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
    This callback is responsible for the core evaluation loop and passing results
    to other callbacks via the `self.locals` dictionary.
    """
    def __init__(
        self,
        eval_env: Union[gym.Env, VecEnv],
        train_env: Union[gym.Env, VecEnv],
        hp: Any,
        performance_metrics: Any,
        n_eval_episodes: int = 5,
        deterministic: bool = True,
        render: bool = False,
        verbose: int = 0,
        warn: bool = True,
        use_masking: bool = True,
    ):
        super().__init__(None, verbose=verbose)
        self.n_eval_episodes = n_eval_episodes
        self.hp = hp
        self.eval_freq = self.hp.evaluation_interval * self.hp.rollout_length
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
            # Sync training and eval env if there is VecNormalize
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
                callback=eval_callback,
                warn=self.warn,
                use_masking=self.use_masking,
            )
            
            all_results.extend(metric_collector.get_results())

        if all_results:
            all_metrics = [res["metrics"] for res in all_results]
            aggregated_metrics = {}
            for metric_key in all_metrics[0].keys():
                if isinstance(all_metrics[0][metric_key], (int, float)):
                    aggregated_metrics[metric_key] = [m[metric_key] for m in all_metrics]
            
            # Pass results to other callbacks via self.locals
            self.locals[f'aggregated_metrics_{tag}'] = aggregated_metrics
            self.locals[f'symbol_names_{tag}'] = symbol_names

class LogResultsCallback(BaseCallback):
    """
    A callback to log the evaluation results.
    """
    def __init__(self, hp: Any, interval_steps: int = 0, verbose: int = 0):
        super().__init__(verbose)
        self.hp = hp
        self.interval_steps = interval_steps if interval_steps > 0 else self.hp.evaluation_interval * self.hp.rollout_length

    def _on_step(self) -> bool:
        if self.hp.mode not in ["train", "tune", "retrain"]:
            return True

        # Check only at interval steps
        if self.num_timesteps > 0 and self.num_timesteps % self.interval_steps == 0:

            for tag in ['eval_on_train_set', 'eval_on_valid_set']:
                
                aggregated_metrics = self.locals.get(f'aggregated_metrics_{tag}')
                if aggregated_metrics:
                    if self.verbose > 0:
                        print(f"--- Metrics for {tag} ---")
                    
                    for key, values in aggregated_metrics.items():
                        mean_val = np.mean(values)
                        max_val = np.max(values)
                        self.logger.record(f"{tag}/{key}_mean", mean_val)
                        self.logger.record(f"{tag}/{key}_max", max_val)
                        if self.verbose > 0:
                            print(f"{key}: Mean={mean_val:.3f}, Max={max_val:.3f}")

                    # Store the primary metric for other callbacks
                    if 'valid' in tag:
                        metric_mapping = {"sharpe_ratio": "Sharpe Ratio", "total_assets": "total_assets", "profit_factor": "profit_factor"}
                        primary_metric_name_hp = self.hp.metric_for_best_model
                        primary_metric_key = metric_mapping.get(primary_metric_name_hp, 'Sharpe Ratio')
                        primary_metric_mean = np.mean(aggregated_metrics.get(primary_metric_key, [-np.inf]))
                        self.locals['latest_eval_metric'] = primary_metric_mean

            self.logger.dump(self.num_timesteps)
        return True

class SaveBestModelCallback(BaseCallback):
    """
    A callback to save the best model based on a validation metric.
    """
    def __init__(self, hp: Any, interval_steps: int = 0, verbose: int = 0):
        super().__init__(verbose)
        self.hp = hp
        self.best_metric_value = -np.inf
        self.best_model_save_path = self.hp.model_dir
        self.n_warmup_steps = int(self.hp.total_timesteps * 0.3)
        self.best_model_timesteps = 0
        self.interval_steps = interval_steps if interval_steps > 0 else self.hp.evaluation_interval * self.hp.rollout_length

    def _init_callback(self) -> None:
        if self.best_model_save_path is not None:
            os.makedirs(self.best_model_save_path, exist_ok=True)
            
    def _on_step(self) -> bool:
        tag = 'eval_on_valid_set'
        aggregated_metrics = self.locals.get(f'aggregated_metrics_{tag}')
        
        if not aggregated_metrics:
            return True

        # Check only at interval steps
        if self.num_timesteps > 0 and self.num_timesteps % self.interval_steps == 0:

            if self.num_timesteps < self.n_warmup_steps:
                if self.verbose > 0:
                    print(f"Skipping best model check during warmup period ({self.num_timesteps} < {self.n_warmup_steps} timesteps).")
                return True
                
            metric_mapping = {"sharpe_ratio": "Sharpe Ratio", "total_assets": "total_assets", "profit_factor": "profit_factor"}
            primary_metric_name_hp = self.hp.metric_for_best_model
            primary_metric_key = metric_mapping.get(primary_metric_name_hp, 'Sharpe Ratio')
            
            primary_metric_mean = np.mean(aggregated_metrics.get(primary_metric_key, [-np.inf]))
            
            if self.verbose > 0:
                print(f"Current mean {primary_metric_key}: {primary_metric_mean:.3f}")
                print(f"Best mean {primary_metric_key}: {self.best_metric_value:.3f}")

            if primary_metric_mean > self.best_metric_value:
                if self.verbose > 0:
                    print("New best model found!")
                self.best_metric_value = primary_metric_mean
                self.best_model_timesteps = self.num_timesteps
                
                # Pass early stop timestep to EarlyStoppingCallback
                self.locals['early_stop_timesteps'] = int(self.num_timesteps * 1.05)

                tensorboard_log_dir = self.logger.get_dir()
                tensorboard_name = os.path.basename(tensorboard_log_dir) if tensorboard_log_dir else "model"
                metric_filename_key = primary_metric_key.replace(' ', '_')
                model_filename = f"Best_model_{tensorboard_name}_{metric_filename_key}_{primary_metric_mean:.3f}_timesteps_{self.num_timesteps}"
                save_path = os.path.join(self.best_model_save_path, model_filename)

                self.model.save(save_path)
                if self.verbose > 0:
                    print(f"Saving new best model to {save_path}.zip")
            
        return True

class EarlyStoppingCallback(BaseCallback):
    """
    A callback to stop training early if the model performance does not improve.
    """
    def __init__(self, hp: Any, warmup_rate: float = 0.3, interval_steps: int = 0, verbose: int = 0):
        super().__init__(verbose)
        self.hp = hp
        self.early_stop_timesteps = float('inf')
        self.warmup_rate = warmup_rate
        self.interval_steps = interval_steps if interval_steps > 0 else self.hp.evaluation_interval * self.hp.rollout_length

    def _on_step(self) -> bool:
        if not self.hp.enable_earlystop:
            return True

        # Check only at interval steps
        if self.num_timesteps > 0 and self.num_timesteps % self.interval_steps == 0:
            if self.num_timesteps < self.hp.total_timesteps * self.warmup_rate:
                return True

            # Update threshold from SaveBestModelCallback if available
            if 'early_stop_timesteps' in self.locals:
                new_threshold = self.locals['early_stop_timesteps']
                if new_threshold != self.early_stop_timesteps:
                    self.early_stop_timesteps = new_threshold
                    if self.verbose > 0:
                        print(f"Updating early stop timestep to: {self.early_stop_timesteps}")

            if self.num_timesteps > self.early_stop_timesteps:
                if self.verbose > 0:
                    print(f"Early stopping at timestep {self.num_timesteps} as it exceeds the threshold of {self.early_stop_timesteps}.")
                return False

        return True

class OptunaPruningCallback(BaseCallback):
    """
    Callback for pruning unpromising trials in Optuna.
    """
    def __init__(self, trial: "optuna.Trial", verbose: int = 0):
        super().__init__(verbose=verbose)
        self.trial = trial

    def _on_step(self) -> bool:
        # The latest evaluation metric is now in self.locals,
        # placed there by LogResultsCallback.
        latest_metric = self.locals.get('latest_eval_metric', -np.inf)

        if latest_metric == -np.inf:
            return True

        self.trial.report(latest_metric, self.num_timesteps)

        if self.trial.should_prune():
            message = f"Trial {self.trial.number} pruned at step {self.num_timesteps} with metric {latest_metric:.4f}."
            if self.verbose > 0:
                print(message)
            raise optuna.exceptions.TrialPruned(message)

        return True