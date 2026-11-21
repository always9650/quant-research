"""tune 的 trial 評估觸發、剪枝暖機、搜尋空間與 feedback_type（不讀 `Datas/`、不連 DB、不真的訓練）。

評估觸發與剪枝都用**真的** `MaskableEvalCallback._on_step` 與 optuna `MedianPruner` 判定，
不 mock eval_freq 的計算——舊測試 mock 了 `learn()`，所以「每個 trial 都評估不到」沒被抓到。
規則見 `docs/hyperparameters.md`「分數與失敗的規則」第 7～10 條。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import optuna
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from modules import tuning
from modules.arg_parser import parse_args
from modules.callback import MaskableEvalCallback
from modules.feedback import KLINE_WEIGHT_FEEDBACK_TYPES, _FEEDBACK_REGISTRY, make_expert_feedback
from modules.params import Hyperparameters

optuna.logging.set_verbosity(optuna.logging.WARNING)

REPO = Path(__file__).resolve().parents[1]
CONFIGS = sorted(p.relative_to(REPO).as_posix() for p in (REPO / "configs").glob("*.yaml"))
README_TUNE_ARGS = ["--config", "configs/btcusdt_1day.yaml", "--run.evaluation_interval", "1"]


def _hp_from_cli(monkeypatch, argv) -> Hyperparameters:
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(sys, "argv", ["main.py", *argv])
    return Hyperparameters.from_args(parse_args())


class _TinyEnv(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(1, dtype=np.float32), 0.0, True, False, {}


def _evaluations_within_trial(hp) -> int:
    """用真的 MaskableEvalCallback 判定：一個 trial 的 rollout 步數內評估觸發幾次（n_envs = 1）。"""
    env = DummyVecEnv([_TinyEnv])
    hp.enable_eval_on_train_set = False
    cb = MaskableEvalCallback(eval_env=env, train_env=env, hp=hp, performance_metrics=None)
    cb.model = SimpleNamespace(get_vec_normalize_env=lambda: None)
    fired = []
    cb._evaluate_on_env = lambda env, tag, n_episodes: fired.append(cb.n_calls)
    # PPO.learn 以整個 rollout（n_steps）為單位推進，直到 num_timesteps ≥ total_timesteps（獨立計算，不用 tuning 的函式）
    n_rollouts = -(-int(hp.total_timesteps // 20) // int(hp.n_steps))
    for n in range(1, n_rollouts * int(hp.n_steps) + 1):
        cb.n_calls = n
        cb._on_step()
    env.close()
    return len(fired)


@pytest.mark.parametrize("config", CONFIGS)
def test_reach_check_agrees_with_real_callback(monkeypatch, config):
    """規則 7：check_trial_reaches_eval 通過 ⇒ 真的 callback 在 trial 內至少評估一次；不通過 ⇒ 一次也沒有。"""
    hp = _hp_from_cli(monkeypatch, ["--config", config])
    evaluations = _evaluations_within_trial(hp)
    try:
        tuning.check_trial_reaches_eval(hp)
    except ValueError:
        assert evaluations == 0
    else:
        assert evaluations >= 1


def test_min_total_hint_is_the_exact_boundary(monkeypatch):
    """規則 7：錯誤訊息建議的 total_timesteps 剛好評估得到，少 TUNE_TRIAL_DIVISOR 步就評估不到。"""
    hp = _hp_from_cli(monkeypatch, ["--config", "configs/btcusdt_1day.yaml"])
    hp.total_timesteps = 2949140
    tuning.check_trial_reaches_eval(hp)
    assert _evaluations_within_trial(hp) == 1
    hp.total_timesteps = 2949140 - tuning.TUNE_TRIAL_DIVISOR
    with pytest.raises(ValueError):
        tuning.check_trial_reaches_eval(hp)
    assert _evaluations_within_trial(hp) == 0


def test_readme_tune_example_reaches_evaluation(monkeypatch):
    """規則 7：README 的 tune 範例（btcusdt_1day ＋ --run.evaluation_interval 1）每個 trial 都評估得到。"""
    hp = _hp_from_cli(monkeypatch, README_TUNE_ARGS)
    tuning.check_trial_reaches_eval(hp)
    assert _evaluations_within_trial(hp) >= 1


def test_unreachable_config_fails_fast_with_hint(monkeypatch):
    """規則 7：btcusdt_1day 原值（25,000 步進位成 32,768 < 163,840）在 run_tune 開頭就 raise，訊息附兩個建議值。"""
    hp = _hp_from_cli(monkeypatch, ["--config", "configs/btcusdt_1day.yaml"])
    with pytest.raises(ValueError, match=r"total_timesteps 提高到 ≥ 2949140.*evaluation_interval 降到 ≤ 2"):
        tuning.check_trial_reaches_eval(hp)


def _second_trial_pruned(n_warmup_steps, interval_steps, report_step) -> bool:
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=1, n_warmup_steps=n_warmup_steps, interval_steps=interval_steps)
    study = optuna.create_study(direction="maximize", pruner=pruner)
    first = study.ask()
    first.report(1.0, report_step)
    study.tell(first, 1.0)
    second = study.ask()
    second.report(0.0, report_step)
    return second.should_prune()


def test_pruner_can_prune_within_trial(monkeypatch):
    """規則 8：暖機以 trial 實際步數為基準，trial 內的評估點可以被剪枝；舊的 0.3 × total_timesteps 永遠剪不到。"""
    hp = _hp_from_cli(monkeypatch, README_TUNE_ARGS)
    first_eval = tuning.eval_timesteps(hp)
    assert _second_trial_pruned(*tuning.pruner_warmup(hp), report_step=first_eval)
    old_warmup = int(hp.total_timesteps * 0.3)
    assert old_warmup > tuning.trial_timesteps(hp)
    assert not _second_trial_pruned(old_warmup, int(old_warmup * 0.1), report_step=first_eval)


def test_pruner_interval_is_at_least_one():
    """規則 8：極小的 trial 也給出合法的 interval_steps（optuna 要求 ≥ 1）。"""
    assert tuning.pruner_warmup(SimpleNamespace(total_timesteps=20)) == (0, 1)


def test_unknown_feedback_type_raises():
    """規則 9：未知 feedback_type 是錯誤（列出支援名稱），不靜默退回 kline。"""
    with pytest.raises(ValueError, match="未知的 feedback_type 'klin'.*risk_adjusted_sortino"):
        make_expert_feedback(SimpleNamespace(feedback_type="klin"))


@pytest.mark.parametrize("config", CONFIGS)
def test_configs_use_registered_feedback_types(monkeypatch, config):
    """規則 9：configs/ 的 feedback_type 全部在註冊表內（沒有任何設定依賴舊的 fallback）。"""
    hp = _hp_from_cli(monkeypatch, ["--config", config])
    assert hp.feedback_type in _FEEDBACK_REGISTRY


def _suggested(feedback_type) -> set:
    study = optuna.create_study()
    return set(tuning.suggest_params(study.ask(), feedback_type))


def test_kline_weights_only_searched_when_read():
    """規則 10：六個 expert_reward_weight_* 只在會讀它們的 feedback_type 下搜尋。"""
    weights = {name for name, _, _ in tuning._KLINE_WEIGHT_SPACE}
    assert KLINE_WEIGHT_FEEDBACK_TYPES <= set(_FEEDBACK_REGISTRY)
    for feedback_type in _FEEDBACK_REGISTRY:
        params = _suggested(feedback_type)
        assert (weights <= params) == (feedback_type in KLINE_WEIGHT_FEEDBACK_TYPES)
        assert len(params) == (11 if feedback_type in KLINE_WEIGHT_FEEDBACK_TYPES else 5)


def test_trial_values_visible_during_trial_and_restored_after(monkeypatch):
    """規則 10：trial 期間共用 hp 帶搜尋值（環境的 reward 模組讀得到），trial 結束（含崩潰）後還原。"""
    hp = Hyperparameters()
    hp.total_timesteps, hp.feedback_type = 100, "kline"
    before = {"learning_rate": hp.learning_rate,
              "expert_reward_weight_rsi_signal": hp.expert_reward_weight_rsi_signal}
    seen = {}

    class _Model:
        def learn(self, total_timesteps, callback):
            seen.update({name: getattr(hp, name) for name in before})
            raise RuntimeError("simulated crash")

    monkeypatch.setattr(tuning, "build_callbacks", lambda **kw: [])
    monkeypatch.setattr(tuning, "_build_model", lambda *a, **k: _Model())
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: tuning.objective(t, hp=hp, train_env=None, eval_env=None,
                                              performance_metrics=None),
                   n_trials=1, catch=(Exception,))
    params = study.trials[0].params
    assert seen == pytest.approx({name: params[name] for name in before})
    assert {name: getattr(hp, name) for name in before} == before


def test_readme_tune_command_matches_checked_args():
    """README 的 tune 範例就是上面驗過的那組參數（改 README 卻沒改這裡，測試就紅）。"""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    tune_lines = [line for line in readme.splitlines()
                  if line.startswith("uv run python main.py") and "--run.mode tune" in line]
    assert len(tune_lines) == 1, tune_lines
    tokens = tune_lines[0].split("#")[0].split()
    tokens.remove("--run.mode")
    tokens.remove("tune")
    assert tokens[tokens.index("--config"):] == README_TUNE_ARGS


def test_main_rejects_unreachable_tune_before_loading_data(monkeypatch):
    """規則 7：main.py 在建立 DataLoader 之前就以 check 的 ValueError 擋下評估不到的 tune。"""
    import main
    import modules.load_data

    class _NoLoad:
        def __init__(self, *a, **k):
            raise AssertionError("DataLoader was built before the tune reachability check")

    monkeypatch.setattr(modules.load_data, "DataLoader", _NoLoad)
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(sys, "argv", ["main.py", "--config", "configs/btcusdt_1day.yaml", "--run.mode", "tune"])
    with pytest.raises(ValueError, match="每個 trial 都不會有分數"):
        main.main()
