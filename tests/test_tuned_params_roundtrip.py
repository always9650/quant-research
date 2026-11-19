"""tune 調出的參數要原封不動進 retrain（真的 `Hyperparameters`，假模型，不讀 `Datas/`、不連 DB）。

鎖住 `docs/hyperparameters.md`「tune 與 retrain 讀同一個值」：
1.14.6（含）以前 Optuna 存裸名稱（`learning_rate`），`_params_to_namespace` 把它變成 `from_args`
不會讀的 dest，retrain 的每組候選都靜默用預設值；seed 也寫到不存在的 `ppo__seed`。
"""
import copy
import pickle

import optuna
import pytest

from modules import train, tuning
from modules.params import Hyperparameters, field_section

optuna.logging.set_verbosity(optuna.logging.WARNING)

# 與 modules/tuning.py 的搜尋空間同一組 key；值刻意都不等於預設值
TUNED = {
    "learning_rate": 9.9e-6,
    "gamma": 0.91,
    "gae_lambda": 0.93,
    "ent_coef": 0.05,
    "clip_range": 0.15,
    "expert_reward_weight_profit_factor": 4.2,
    "expert_reward_weight_rsi_signal": 0.33,
    "expert_reward_weight_macd_cross_signal": 0.44,
    "expert_reward_weight_candlestick_pattern": 0.55,
    "expert_reward_weight_complete_trade": 0.66,
    "expert_reward_weight_hold_incentive": 0.77,
}


def _section_value(hp, name):
    return getattr(getattr(hp, field_section(name)), name)


# ── Hyperparameters 讀寫對稱 ─────────────────────────────────────────────────

def test_flat_write_lands_in_owning_section():
    """扁平寫入代理到唯一擁有該欄位的 section，不長影子屬性。"""
    hp = Hyperparameters()
    hp.learning_rate = 1.23e-5
    hp.tensorboard_log_dir = "runs/x/retrain"
    assert hp.ppo.learning_rate == 1.23e-5
    assert hp.run.tensorboard_log_dir == "runs/x/retrain"
    assert "learning_rate" not in vars(hp)
    assert "tensorboard_log_dir" not in vars(hp)


def test_unknown_flat_write_raises():
    """不屬於任何 section 的名稱直接 raise，不靜默新增屬性。"""
    hp = Hyperparameters()
    with pytest.raises(AttributeError, match="no_such_field"):
        hp.no_such_field = 1
    assert "no_such_field" not in vars(hp)


def test_ambiguous_flat_name_raises(monkeypatch):
    """兩個 section 都有同名欄位時，扁平寫入 raise（現在沒有重名，用假的擁有表驗）。"""
    import modules.params as params
    monkeypatch.setitem(params._FIELD_OWNERS, "gamma", ("ppo", "feedback"))
    hp = Hyperparameters()
    with pytest.raises(AttributeError, match="歧義"):
        hp.gamma = 0.5


def test_no_field_name_is_shared_between_sections():
    """目前每個扁平名稱都只屬於一個 section（新增重名欄位時這條會先紅）。"""
    import modules.params as params
    shared = {k: v for k, v in params._FIELD_OWNERS.items() if len(v) > 1}
    assert shared == {}


def test_copy_and_pickle_still_work():
    """__setattr__ 不影響 deepcopy／pickle（SubprocVecEnv 與 retrain 都會複製 hp）。"""
    hp = Hyperparameters()
    hp.gamma = 0.97
    for clone in (copy.deepcopy(hp), pickle.loads(pickle.dumps(hp))):
        assert clone.ppo.gamma == 0.97
        clone.gamma = 0.5
        assert clone.ppo.gamma == 0.5
    assert hp.ppo.gamma == 0.97


# ── _params_to_namespace → from_args ─────────────────────────────────────────

def test_bare_tuned_params_reach_retrain():
    """回歸：Optuna 的裸名稱經 _params_to_namespace → from_args 後等於調出的值，seed 也帶進去。"""
    hp = Hyperparameters()
    hp_seed = Hyperparameters.from_args(train._params_to_namespace(hp, TUNED, seed=7))
    for name, value in TUNED.items():
        assert _section_value(hp_seed, name) == pytest.approx(value), name
    assert hp_seed.ppo.learning_rate == pytest.approx(9.9e-6)
    assert hp_seed.ppo.gamma == pytest.approx(0.91)
    assert hp_seed.feedback.expert_reward_weight_profit_factor == pytest.approx(4.2)
    assert hp_seed.run.seed == 7 and hp_seed.seed == 7
    assert not set(TUNED) & set(vars(hp_seed))  # no shadow attributes


def test_dotted_keys_are_accepted():
    """`section.field` 形式同樣可用。"""
    hp_seed = Hyperparameters.from_args(train._params_to_namespace(
        Hyperparameters(), {"ppo.learning_rate": 2e-6, "feedback.expert_reward_weight_rsi_signal": 0.2}, 0))
    assert hp_seed.ppo.learning_rate == pytest.approx(2e-6)
    assert hp_seed.feedback.expert_reward_weight_rsi_signal == pytest.approx(0.2)


@pytest.mark.parametrize("key", ["no_such_param", "ppo.no_such_field", "nosection.gamma", "trade.gamma"])
def test_unknown_tuned_key_raises(key):
    """對不到欄位的 key 直接 raise，不靜默忽略。"""
    with pytest.raises(ValueError, match="對不到 Hyperparameters 欄位"):
        train._params_to_namespace(Hyperparameters(), {key: 1.0}, 0)


def test_untuned_fields_keep_current_values():
    """沒調的欄位沿用目前 hp 的值（例如 CLI／config 設定的 leverage）。"""
    hp = Hyperparameters()
    hp.trade.leverage = 3.0
    hp_seed = Hyperparameters.from_args(train._params_to_namespace(hp, {"gamma": 0.95}, 1))
    assert hp_seed.trade.leverage == 3.0
    assert hp_seed.ppo.learning_rate == hp.ppo.learning_rate


# ── 端到端：tune 的 trial 參數 = 模型拿到的值 = retrain 拿到的值 ────────────────

def test_tune_trial_params_equal_retrain_params(monkeypatch):
    """objective 建模時看到的 hp、trial.params、retrain 重建的 hp 三者一致。"""
    seen = {}

    class _Model:
        def learn(self, total_timesteps, callback):
            seen["ctx"].best_metric = 1.0

    def fake_build_model(hp, env, tensorboard_log=None, verbose=0):
        seen["at_build"] = {name: _section_value(hp, name) for name in TUNED}
        seen["flat"] = {name: getattr(hp, name) for name in TUNED}
        return _Model()

    def fake_build_callbacks(**kw):
        seen["ctx"] = kw["eval_ctx"]
        return []

    monkeypatch.setattr(tuning, "_build_model", fake_build_model)
    monkeypatch.setattr(tuning, "build_callbacks", fake_build_callbacks)

    hp = Hyperparameters()
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: tuning.objective(t, hp=hp, train_env=None, eval_env=None,
                                              performance_metrics=None, args=None), n_trials=1)
    params = study.trials[0].params
    assert set(params) == set(TUNED)
    assert seen["at_build"] == pytest.approx(params)
    assert seen["flat"] == pytest.approx(params)
    assert not set(TUNED) & set(vars(hp))

    hp_seed = Hyperparameters.from_args(train._params_to_namespace(Hyperparameters(), params, 0))
    assert {name: _section_value(hp_seed, name) for name in TUNED} == pytest.approx(params)


def test_run_retrain_rejects_unknown_key_before_training(monkeypatch, tmp_path):
    """任何一組候選有對不到的 key，retrain 在訓練第一個 seed 之前就失敗。"""
    import json
    (tmp_path / "tuning").mkdir()
    (tmp_path / "tuning" / "best_params.json").write_text(json.dumps([
        {"trial_number": 0, "value": 1.0, "params": {"gamma": 0.95}},
        {"trial_number": 1, "value": 0.5, "params": {"typo_gamma": 0.95}},
    ]))
    trained = []
    monkeypatch.setattr(train, "_run_seed", lambda hp_seed, data, config: trained.append(1) or 0.0)
    hp = Hyperparameters()
    hp.run.log_dir = str(tmp_path)
    with pytest.raises(ValueError, match="typo_gamma"):
        train.run_retrain(hp, data=None, config=None, n_seeds=1)
    assert trained == []
