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

class MultiEnvEvalCallback(EventCallback):
    """
    Callback for evaluating an agent on multiple environments (train and eval).

    .. warning::

      When using multiple environments, each call to ``env.step()``
      will effectively correspond to ``n_envs`` steps.

    :param eval_env: The environment used for initialization
    :param callback_on_new_best: Callback to trigger
        when there is a new best model according to the ``mean_reward``
    :param callback_after_eval: Callback to trigger after every evaluation
    :param n_eval_episodes: The number of episodes to test the agent
    :param deterministic: Whether the evaluation should
        use a stochastic or deterministic policy.
    :param render: Whether to render the environment during evaluation
    :param verbose: Verbosity level: 0 for no output, 1 for indicating information about evaluation results
    :param warn: Passed to ``evaluate_policy`` (warns if ``eval_env`` has not been
        wrapped with a Monitor wrapper)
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
        # Logs will be written in ``evaluations.npz``
        self.log_path = self.hp.log_dir
        self.evaluations_results = []
        self.evaluations_timesteps = []
        self.evaluations_length = []
        # For computing success rate
        self._is_success_buffer = []
        self.evaluations_successes = []

        # Add a variable to store the latest evaluation metric
        self.latest_eval_metric = -np.inf

        # For early stopping
        self.best_model_timesteps = 0
        self.early_stop_timesteps = float('inf')
        self.n_warmup_steps = int(self.hp.total_timesteps * 0.3) if self.hp and hasattr(self.hp, 'total_timesteps') else 0

    def _init_callback(self) -> None:
        # Does not work in some corner cases, where the wrapper is not the same
        if not isinstance(self.training_env, type(self.eval_env)):
            warnings.warn("Training and evaluation environments are not of the same type" f"{self.training_env} != {self.eval_env}")

        # Create folders if needed
        if self.best_model_save_path is not None:
            os.makedirs(self.best_model_save_path, exist_ok=True)
        if self.log_path is not None:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def _log_success_callback(self, locals_: Dict[str, Any], globals_: Dict[str, Any]) -> None:
        """
        Callback passed to the  ``evaluate_policy`` function
        in order to log the success rate (when applicable),
        for instance when using HER.

        :param locals_:
        :param globals_:
        """
        info = locals_["info"]

        if locals_["done"]:
            maybe_is_success = info.get("is_success")
            if maybe_is_success is not None:
                self._is_success_buffer.append(maybe_is_success)

    def _on_step(self) -> bool:
        """
        This method will be called by the model after each call to ``env.step()``.

        :return: If the callback returns False, training is aborted early.
        """
        # Early stopping check
        if self.hp.enable_earlystop and self.num_timesteps > self.early_stop_timesteps:
            if self.verbose > 0:
                print(f"Early stopping at timestep {self.num_timesteps} as it exceeds the threshold of {self.early_stop_timesteps}.")
            return False

        continue_training = True

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # --- Evaluate on a random episode from the training set if enabled ---
            if self.hp.enable_eval_on_train_set:
                if self.verbose > 0:
                    print("Evaluating on a random training episode...")
                self._evaluate_on_env(self.train_env, 'eval_on_train_set', n_episodes=1)

            # --- Evaluate on all episodes from the validation set ---
            if self.verbose > 0:
                print("Evaluating on all validation episodes...")
            self._evaluate_on_env(self.eval_env, 'eval_on_valid_set', n_episodes='all')

            # Trigger callback after every evaluation, if needed
            if self.callback is not None:
                continue_training = self.callback.on_step()

        return continue_training

    def _evaluate_on_env(self, env: VecEnv, tag: str, n_episodes: Union[int, str]):
        """
        Runs evaluation on a given environment and logs the results.
        """
        # Get the keys of the datasets in the environment
        try:
            # Access the 'datas' attribute of the underlying environment
            data_keys = list(env.get_attr("datas")[0].keys())
        except (AttributeError, IndexError):
            print(f"Warning: Could not get data keys from env for tag '{tag}'. Assuming single dataset.")
            data_keys = [None] # No specific keys, run n_episodes randomly

        # Determine the number of episodes and the keys to iterate over
        if n_episodes == 'all':
            eval_keys = data_keys
        else:
            # For random evaluation, we don't pre-select keys
            eval_keys = [None] * n_episodes
        
        all_metrics = []
        
        for key in eval_keys:
            if key: # If a specific key is given, set the env to use it
                env.env_method("set_active_data", key)

            # --- Actual evaluation ---
            # We use a temporary list to store metrics for each episode
            episode_metrics = []
            
            def metric_collection_callback(local_vars, global_vars):
                # This callback will be called after each episode in evaluate_policy
                if local_vars['done']:
                    # 當 episode 結束時，從 info 字典中獲取最終數據
                    # VecEnv 會將 info 字典包裝在一個列表中
                    info = local_vars['info']
                    trade_log = info.get('final_trade_log', [])
                    portfolio_value_history = info.get('final_portfolio_value_history', [])
                    dates = info.get('final_dates', None)

                    if trade_log and portfolio_value_history and dates is not None:
                        metrics = self.performance_metrics.calculate_metrics(
                            trade_log=trade_log,
                            portfolio_value_history=portfolio_value_history
                        )
                        episode_metrics.append(metrics)

            evaluate_policy(
                self.model,
                env,
                n_eval_episodes=1, # Evaluate one episode at a time
                render=self.render,
                deterministic=self.deterministic,
                callback=metric_collection_callback, # Custom callback to collect metrics
                warn=self.warn,
            )
            
            if episode_metrics:
                all_metrics.extend(episode_metrics)

        if not all_metrics:
            if self.verbose > 0:
                print(f"No metrics collected during evaluation for tag '{tag}'.")
            return

        # --- Log aggregated metrics ---
        if self.enable_log_expert_rewards:
            self._log_aggregated_metrics(all_metrics, tag)

    def _log_aggregated_metrics(self, all_metrics: List[Dict[str, float]], tag: str):
        """
        Logs mean and max of collected metrics to tensorboard.
        """
        if not all_metrics:
            return

        aggregated_metrics = {}
        for key in all_metrics[0].keys():
            if isinstance(all_metrics[0][key], (int, float)):
                aggregated_metrics[key] = [m[key] for m in all_metrics]
        
        if self.verbose > 0:
            print(f"--- Metrics for {tag} ---")

        for key, values in aggregated_metrics.items():
            mean_val = np.mean(values)
            max_val = np.max(values)
            
            self.logger.record(f"{tag}/{key}_mean", mean_val)
            self.logger.record(f"{tag}/{key}_max", max_val)

            if self.verbose > 0:
                print(f"{key}: Mean={mean_val:.3f}, Max={max_val:.3f}")
        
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
                
                # Update timesteps for early stopping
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

    :param trial: Optuna trial object
    :param eval_callback: The evaluation callback instance (MultiEnvEvalCallback)
        that stores the latest evaluation metric.
    """

    def __init__(self, trial: "optuna.Trial", eval_callback: MultiEnvEvalCallback, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.trial = trial
        self.eval_callback = eval_callback

    def _on_step(self) -> bool:
        """
        This method will be called by the model after each call to ``env.step()``.
        It is intended to be called after the MultiEnvEvalCallback has run.
        """
        # The MultiEnvEvalCallback runs its evaluation logic first and updates its metric.
        # We retrieve the latest metric from it.
        latest_metric = self.eval_callback.latest_eval_metric

        # Report the latest metric to Optuna.
        self.trial.report(latest_metric, self.n_calls)

        # Prune the trial if needed
        if self.trial.should_prune():
            message = f"Trial {self.trial.number} pruned at step {self.n_calls} with metric {latest_metric:.4f}."
            if self.verbose > 0:
                print(message)
            # Raising TrialPruned will stop the training process.
            raise optuna.exceptions.TrialPruned(message)

        return True
