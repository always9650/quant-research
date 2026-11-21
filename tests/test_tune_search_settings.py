"""tune 的搜尋設定是 config 欄位（`run.tune_n_trials`、`run.tune_learning_rate_min／max`），不是寫死的常數。

鎖住：預設值對齊 `autoresearch/baseline.md` A-1（冠軍 3e-4 在範圍內、5e-5 癱瘓點在範圍外）；CLI 覆寫會走到
Optuna 的搜尋範圍與試驗數；不合法的設定在載入資料前就報錯。不讀 `Datas/`、不連 DB、不真的訓練。
"""
import sys
from pathlib import Path

import optuna
import pytest

from modules import train, tuning
from modules.arg_parser import parse_args
from modules.params import Hyperparameters

optuna.logging.set_verbosity(optuna.logging.WARNING)

REPO = Path(__file__).resolve().parents[1]
BASE_ARGS = ["--config", "configs/btcusdt_1day.yaml", "--run.mode", "tune", "--run.evaluation_interval", "1"]


def _hp(monkeypatch, *extra) -> Hyperparameters:
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(sys, "argv", ["main.py", *BASE_ARGS, *extra])
    return Hyperparameters.from_args(parse_args())


def test_defaults_bracket_the_baseline_learning_rate(monkeypatch):
    hp = _hp(monkeypatch)
    assert hp.tune_n_trials == 50
    assert (hp.tune_learning_rate_min, hp.tune_learning_rate_max) == (1e-4, 1e-3)
    assert hp.tune_learning_rate_min < 3e-4 < hp.tune_learning_rate_max   # baseline.md A-1 champion
    assert not hp.tune_learning_rate_min <= 5e-5                           # Network3 T012 collapse
    assert (tuning.DEFAULT_TUNE_LR_MIN, tuning.DEFAULT_TUNE_LR_MAX) == (1e-4, 1e-3)


def test_cli_overrides_reach_the_search_space(monkeypatch):
    hp = _hp(monkeypatch, "--run.tune_learning_rate_min", "2e-5", "--run.tune_learning_rate_max", "4e-5")
    study = optuna.create_study()
    seen = []
    for _ in range(20):
        trial = study.ask()
        seen.append(tuning.suggest_params(
            trial, hp.feedback_type,
            lr_range=(hp.tune_learning_rate_min, hp.tune_learning_rate_max))["learning_rate"])
        study.tell(trial, 0.0)
    assert all(2e-5 <= lr <= 4e-5 for lr in seen)
    assert study.trials[0].distributions["learning_rate"].log


def test_objective_reads_the_range_from_hp(monkeypatch):
    hp = Hyperparameters()
    hp.tune_learning_rate_min, hp.tune_learning_rate_max = 7e-6, 8e-6
    monkeypatch.setattr(tuning, "_run_trial", lambda *a, **k: 1.0)
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: tuning.objective(t, hp=hp, train_env=None, eval_env=None,
                                              performance_metrics=None), n_trials=3)
    assert all(7e-6 <= t.params["learning_rate"] <= 8e-6 for t in study.trials)


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (["--run.tune_n_trials", "0"], "tune_n_trials"),
        (["--run.tune_learning_rate_min", "0"], "tune_learning_rate_min"),
        (["--run.tune_learning_rate_min", "1e-3", "--run.tune_learning_rate_max", "1e-4"],
         "tune_learning_rate_min"),
        (["--run.tune_learning_rate_min", "1e-3", "--run.tune_learning_rate_max", "1e-3"],
         "tune_learning_rate_min"),
    ],
)
def test_invalid_settings_rejected(monkeypatch, extra, match):
    with pytest.raises(ValueError, match=match):
        tuning.check_tune_search(_hp(monkeypatch, *extra))


def test_main_rejects_invalid_search_before_loading_data(monkeypatch):
    import main
    import modules.load_data

    class _NoLoad:
        def __init__(self, *a, **k):
            raise AssertionError("DataLoader was built before the tune search check")

    monkeypatch.setattr(modules.load_data, "DataLoader", _NoLoad)
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(sys, "argv", ["main.py", *BASE_ARGS, "--run.tune_n_trials", "0"])
    with pytest.raises(ValueError, match="tune_n_trials"):
        main.main()


def test_run_tune_passes_n_trials_to_optuna(monkeypatch):
    """`run.tune_n_trials` 是 study.optimize 實際收到的試驗數（1.14.9 前寫死 50）。"""
    hp = _hp(monkeypatch, "--run.tune_n_trials", "3")
    seen = {}

    class _Stop(Exception):
        pass

    def fake_optimize(self, func, n_trials, catch):
        seen["n_trials"] = n_trials
        raise _Stop

    class _Trainer:
        env = eval_env = None

        def __init__(self, **kw):
            pass

    monkeypatch.setattr(optuna.study.Study, "optimize", fake_optimize)
    monkeypatch.setattr(train, "Trainer", _Trainer)
    with pytest.raises(_Stop):
        train.run_tune(hp, data=None, config=None)
    assert seen == {"n_trials": 3}
