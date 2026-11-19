"""tune／retrain 的分數與失敗規則（假模型與假 Trainer，不讀 `Datas/`、不連 DB、不真的訓練）。

每個測試的 docstring 寫明它鎖住 `docs/hyperparameters.md`「分數與失敗的規則」的哪一條。
"""
import json
from types import SimpleNamespace

import optuna
import pytest

from modules import train, tuning
from modules.callback import EvalContext

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── 假模型：learn() 依劇本崩潰、不評估，或把 best_metric 設成指定值 ──────────────

class _ScriptedModel:
    def __init__(self, outcome, ctx_box):
        self.outcome = outcome
        self.ctx_box = ctx_box

    def learn(self, total_timesteps, callback):
        if self.outcome == "crash":
            raise RuntimeError("simulated training crash")
        if self.outcome != "no_eval":
            self.ctx_box["ctx"].best_metric = float(self.outcome)


def _patch_objective(monkeypatch, outcome_for_trial):
    """Make tuning.objective train a scripted model; outcome chosen per trial number."""
    ctx_box = {}

    def fake_build_callbacks(**kw):
        ctx_box["ctx"] = kw["eval_ctx"]
        return []

    def fake_build_model(hp, env, tensorboard_log=None, verbose=0):
        return _ScriptedModel(outcome_for_trial(ctx_box["trial"]), ctx_box)

    real_objective = tuning.objective

    def objective(trial, **kw):
        ctx_box["trial"] = trial.number
        return real_objective(trial, **kw)

    monkeypatch.setattr(tuning, "build_callbacks", fake_build_callbacks)
    monkeypatch.setattr(tuning, "_build_model", fake_build_model)
    return objective


def _run_study(objective, n_trials):
    study = optuna.create_study(direction="maximize")
    hp = SimpleNamespace(total_timesteps=100)
    study.optimize(
        lambda t: objective(t, hp=hp, train_env=None, eval_env=None,
                            performance_metrics=None, args=None),
        n_trials=n_trials, catch=(Exception,),
    )
    return study


# ── 規則 1、2：trial 的分數與崩潰 ─────────────────────────────────────────────

def test_completed_trial_scores_best_metric(monkeypatch):
    """規則 1：trial 分數＝EvalContext.best_metric（負的 Sharpe 也照實回傳）。"""
    objective = _patch_objective(monkeypatch, lambda n: -0.7)
    study = _run_study(objective, 1)
    assert study.trials[0].state == optuna.trial.TrialState.COMPLETE
    assert study.trials[0].value == pytest.approx(-0.7)


def test_crashed_trial_is_failed_not_scored(monkeypatch):
    """規則 2：崩潰的 trial 標 FAIL、記 traceback，不會拿哨兵分數排在負分 trial 前面。"""
    script = {0: "crash", 1: -0.5}
    objective = _patch_objective(monkeypatch, lambda n: script[n])
    study = _run_study(objective, 2)

    crashed, ok = study.trials
    assert crashed.state == optuna.trial.TrialState.FAIL
    assert crashed.value is None
    assert "simulated training crash" in crashed.user_attrs["error"]
    assert ok.state == optuna.trial.TrialState.COMPLETE
    assert study.best_trial.number == 1


def test_trial_without_evaluation_is_failed(monkeypatch):
    """規則 1、2：沒有任何評估完成（best_metric 為 -inf）＝沒有分數，標 FAIL。"""
    objective = _patch_objective(monkeypatch, lambda n: "no_eval")
    study = _run_study(objective, 1)
    assert study.trials[0].state == optuna.trial.TrialState.FAIL
    assert "no finite best_metric" in study.trials[0].user_attrs["error"]


def test_pruned_trial_stays_pruned(monkeypatch):
    """規則 2：剪枝不是失敗——TrialPruned 原樣拋出，trial 標 PRUNED。"""
    class _PrunedModel:
        def learn(self, total_timesteps, callback):
            raise optuna.TrialPruned("pruned by median")

    monkeypatch.setattr(tuning, "build_callbacks", lambda **kw: [])
    monkeypatch.setattr(tuning, "_build_model", lambda *a, **k: _PrunedModel())
    study = _run_study(lambda t, **kw: tuning.objective(t, **kw), 1)
    assert study.trials[0].state == optuna.trial.TrialState.PRUNED


# ── 規則 3：前 N 名只從 COMPLETE 取 ──────────────────────────────────────────

def test_top_completed_trials_sorted_and_excludes_failed(monkeypatch):
    """規則 3：前 N 名依分數排序、只含 COMPLETE；study.best_trials 單目標時只有一個。"""
    script = {0: 1.0, 1: "crash", 2: 3.0, 3: 2.0, 4: "no_eval"}
    objective = _patch_objective(monkeypatch, lambda n: script[n])
    study = _run_study(objective, 5)

    top = train._top_completed_trials(study, 5)
    assert [t.value for t in top] == [3.0, 2.0, 1.0]
    assert len(study.best_trials) == 1  # why best_trials cannot supply top-N
    assert [t.value for t in train._top_completed_trials(study, 2)] == [3.0, 2.0]


def test_run_tune_survives_crashes_and_saves_top_completed(monkeypatch, tmp_path):
    """規則 2、3（端到端）：run_tune 遇到崩潰 trial 不中止，best_params.json 只存 COMPLETE 的前 5 名。"""
    objective = _patch_objective(
        monkeypatch, lambda n: "crash" if n % 3 == 0 else float(n))
    monkeypatch.setattr(train, "_tune_objective", lambda trial, trainer: objective(
        trial, hp=trainer.hp, train_env=None, eval_env=None,
        performance_metrics=None, args=None))

    class _FakeTrainer:
        def __init__(self, hp, data, config):
            self.hp, self.env, self.eval_env = hp, None, None

    monkeypatch.setattr(train, "Trainer", _FakeTrainer)
    hp = SimpleNamespace(total_timesteps=100, log_dir=str(tmp_path))
    train.run_tune(hp, data=None, config=None)

    saved = json.loads((tmp_path / "tuning" / "best_params.json").read_text())
    assert [r["value"] for r in saved] == [49.0, 47.0, 46.0, 44.0, 43.0]


# ── 規則 1、4、5：retrain ────────────────────────────────────────────────────

def test_seed_best_metric_reads_eval_context():
    """規則 1：seed 分數讀 trainer.eval_ctx.best_metric；非有限值＝沒有分數（None）。"""
    ctx = EvalContext()
    ctx.best_metric = 0.42
    assert train._seed_best_metric(SimpleNamespace(eval_ctx=ctx)) == pytest.approx(0.42)
    assert train._seed_best_metric(SimpleNamespace(eval_ctx=EvalContext())) is None
    assert train._seed_best_metric(SimpleNamespace()) is None


def test_summary_excludes_failed_seeds():
    """規則 4：失敗 seed 記為 None，不計入 mean／std，n_failed 與 errors 保留。"""
    s = train._summarize_seed_scores(0, {"a": 1}, [1.0, None, 3.0], {"1": "boom"})
    assert s["mean_score"] == pytest.approx(2.0)
    assert s["std_dev"] == pytest.approx(1.0)
    assert (s["n_ok"], s["n_failed"]) == (2, 1)
    assert s["individual_scores"] == [1.0, None, 3.0]
    assert s["errors"] == {"1": "boom"}

    all_failed = train._summarize_seed_scores(1, {}, [None, None], {})
    assert all_failed["mean_score"] is None and all_failed["std_dev"] is None


def test_ranking_puts_complete_sets_before_partial_and_failed():
    """規則 5：完整組合 > 部分失敗 > 全部失敗；同組內 mean 高者在前（部分失敗不靠倖存者偏差插隊）。"""
    full_low = train._summarize_seed_scores(0, {}, [0.1, 0.1], {})
    full_high = train._summarize_seed_scores(1, {}, [0.5, 0.5], {})
    partial_best = train._summarize_seed_scores(2, {}, [9.0, None], {"1": "x"})
    all_failed = train._summarize_seed_scores(3, {}, [None, None], {})

    ranked = train._rank_retrain_results([all_failed, partial_best, full_low, full_high])
    assert [r["params_set"] for r in ranked] == [1, 0, 2, 3]


def _retrain_hp(tmp_path, candidates):
    tuning_dir = tmp_path / "tuning"
    tuning_dir.mkdir()
    (tuning_dir / "best_params.json").write_text(json.dumps(
        [{"trial_number": i, "value": 0.0, "params": {"tag": tag}}
         for i, tag in enumerate(candidates)]))

    def from_args(ns):
        return SimpleNamespace(tag=ns.tag, seed=ns.ppo__seed,
                               tensorboard_log_dir=None, model_dir=None)

    return SimpleNamespace(log_dir=str(tmp_path), tensorboard_log_dir=str(tmp_path / "tb"),
                           model_dir=None, metric_for_best_model="sharpe_ratio",
                           from_args=from_args)


def test_run_retrain_uses_real_metrics_and_records_failures(monkeypatch, tmp_path):
    """規則 1、4、5（端到端）：真實分數進 JSON，崩潰／無評估的 seed 為 null 並排在完整組合之後。"""
    scores = {
        ("steady", 0): 0.2, ("steady", 1): 0.4,
        ("flaky", 0): 5.0, ("flaky", 1): "crash",
        ("silent", 0): None, ("silent", 1): 0.1,
    }

    def fake_run_seed(hp_seed, data, config):
        out = scores[(hp_seed.tag, hp_seed.seed)]
        if out == "crash":
            raise RuntimeError("seed crashed")
        return out

    monkeypatch.setattr(train, "_run_seed", fake_run_seed)
    hp = _retrain_hp(tmp_path, ["flaky", "steady", "silent"])
    train.run_retrain(hp, data=None, config=None, n_seeds=2)

    out = json.loads((tmp_path / "tuning" / "retrain_results.json").read_text())
    assert out["metric"] == "sharpe_ratio" and out["n_seeds"] == 2
    by_tag = {r["params"]["tag"]: r for r in out["results"]}
    assert by_tag["steady"]["individual_scores"] == [0.2, 0.4]
    assert by_tag["steady"]["mean_score"] == pytest.approx(0.3)
    assert by_tag["flaky"]["individual_scores"] == [5.0, None]
    assert "seed crashed" in by_tag["flaky"]["errors"]["1"]
    assert by_tag["silent"]["individual_scores"] == [None, 0.1]
    assert "no finite best_metric" in by_tag["silent"]["errors"]["0"]
    assert [r["params"]["tag"] for r in out["results"]] == ["steady", "flaky", "silent"]
