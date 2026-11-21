"""`tools/compare_runs.py`: the Keep / Noise / Refine decision of autoresearch `_common.md` §4.

The README's "decisions are computed, not argued" rests on this instrument, so its arithmetic and the
decision boundaries are pinned here: standardized Δ̂ (including |base| < EPS), the weighted
improvement (drawdown sign flipped), each branch of `decide` on both sides of the noise floor, and
that the pure functions and `--help` work without tensorboard installed.
"""
from __future__ import annotations

import importlib
import sys

import pytest

from tools import compare_runs as cr

TB_MODULES = (
    "tensorboard",
    "tensorboard.backend",
    "tensorboard.backend.event_processing",
    "tensorboard.backend.event_processing.event_accumulator",
)


@pytest.mark.parametrize(
    ("base", "cand", "expected"),
    [
        (1.0, 1.5, 0.5),        # ordinary: (1.5 - 1.0) / 1.0
        (-2.0, -1.0, 0.5),      # negative base divides by |base|
        (0.0, 0.1, 2.0),        # |base| < EPS: divide by EPS (0.05), not by zero
        (0.01, 0.06, 1.0),      # |base| < EPS but non-zero: still EPS
        (-0.04, 0.01, 1.0),     # negative and below EPS
        (cr.EPS, 2 * cr.EPS, 1.0),  # exactly EPS: either branch gives the same denominator
        (0.5, 0.5, 0.0),
    ],
)
def test_standardized_delta(base, cand, expected):
    assert cr.standardized_delta(base, cand) == pytest.approx(expected)


def test_compute_improvement_weights_and_drawdown_sign():
    base = {"sharpe": 1.0, "sortino": 2.0, "drawdown": 0.2, "winrate": 0.5}
    cand = {"sharpe": 1.2, "sortino": 2.0, "drawdown": 0.1, "winrate": 0.55}
    imp = cr.compute_improvement(base, cand)
    assert imp["deltas"] == pytest.approx(
        {"sharpe": 0.2, "sortino": 0.0, "drawdown": -0.5, "winrate": 0.1})
    # a smaller drawdown is an improvement: its contribution is -w * Δ̂
    assert imp["contrib"] == pytest.approx(
        {"sharpe": 0.08, "sortino": 0.0, "drawdown": 0.10, "winrate": 0.01})
    assert imp["improvement"] == pytest.approx(0.19)


def test_compute_improvement_skips_metrics_missing_on_either_side():
    imp = cr.compute_improvement({"sharpe": 1.0, "sortino": 1.0}, {"sharpe": 2.0, "winrate": 0.5})
    assert set(imp["deltas"]) == {"sharpe"}
    assert imp["improvement"] == pytest.approx(cr.WEIGHTS["sharpe"] * 1.0)


def test_compute_improvement_empty_is_zero():
    assert cr.compute_improvement({}, {}) == {"deltas": {}, "contrib": {}, "improvement": 0.0}


def _imp(score: float, d_sharpe: float) -> dict:
    return {"improvement": score, "deltas": {"sharpe": d_sharpe}, "contrib": {}}


NOISE_FLOOR = 0.10
NUDGE = 1e-9


@pytest.mark.parametrize(
    ("score", "d_sharpe", "expected"),
    [
        (NOISE_FLOOR + NUDGE, 0.01, "Keep"),        # just above the floor, Sharpe up
        (NOISE_FLOOR, 0.01, "Noise"),               # exactly the floor: not strictly above
        (NOISE_FLOOR - NUDGE, 0.01, "Noise"),       # just below the floor
        (0.5, 0.0, "Noise"),                        # large score but Δ̂Sharpe = 0 cannot Keep
        (0.5, -0.1, "Noise"),                       # large score, Sharpe down
        (NUDGE, 0.2, "Noise"),                      # positive but tiny
        (0.0, 0.2, "Refine/Noise"),                 # exactly zero
        (-0.3, 0.2, "Refine/Noise"),
    ],
)
def test_decide_full_formula_boundaries(score, d_sharpe, expected):
    assert cr.decide(_imp(score, d_sharpe), NOISE_FLOOR).startswith(expected + " (")


@pytest.mark.parametrize(
    ("noise_floor", "score", "expected"),
    [
        (0.0, 0.05, "Noise"),           # floor below 0.05 is raised to 0.05
        (0.0, 0.05 + NUDGE, "Keep"),
        (0.03, 0.04, "Noise"),
    ],
)
def test_decide_threshold_never_below_005(noise_floor, score, expected):
    assert cr.decide(_imp(score, 0.1), noise_floor).startswith(expected + " (")


@pytest.mark.parametrize(
    ("d_sharpe", "expected"),
    [
        (NOISE_FLOOR + NUDGE, "Keep"),
        (NOISE_FLOOR, "Noise"),         # exactly the floor
        (NOISE_FLOOR - NUDGE, "Noise"),
        (NUDGE, "Noise"),
        (0.0, "Refine/Noise"),
        (-0.2, "Refine/Noise"),
    ],
)
def test_decide_n_trials_lt_3_uses_sharpe_alone(d_sharpe, expected):
    # the weighted score is ignored on this branch: a huge score cannot rescue a flat Sharpe
    imp = _imp(10.0, d_sharpe)
    assert cr.decide(imp, NOISE_FLOOR, n_trials_lt_3=True).startswith(expected + " (")


def test_decide_without_sharpe_delta_treats_it_as_zero():
    imp = {"improvement": 0.5, "deltas": {}, "contrib": {}}
    assert cr.decide(imp, NOISE_FLOOR).startswith("Noise (")


@pytest.fixture
def no_tensorboard(monkeypatch):
    """Import compare_runs fresh with every tensorboard module made unimportable."""
    for name in TB_MODULES:
        monkeypatch.setitem(sys.modules, name, None)  # None in sys.modules → ImportError
    monkeypatch.delitem(sys.modules, "tools.compare_runs", raising=False)
    module = importlib.import_module("tools.compare_runs")
    yield module
    sys.modules.pop("tools.compare_runs", None)


def test_help_works_without_tensorboard(no_tensorboard, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["compare_runs.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        no_tensorboard.main()
    assert exc.value.code == 0
    assert "--baseline" in capsys.readouterr().out


def test_pure_functions_work_without_tensorboard(no_tensorboard):
    imp = no_tensorboard.compute_improvement({"sharpe": 1.0}, {"sharpe": 1.5})
    assert no_tensorboard.decide(imp, NOISE_FLOOR).startswith("Keep (")


def test_read_run_needs_tensorboard_only_when_called(no_tensorboard, tmp_path):
    with pytest.raises(ImportError):
        no_tensorboard.read_run(str(tmp_path))


def test_read_run_reads_values_at_best_sharpe_step(tmp_path):
    """End to end on a real event file: every metric is read at the step of the best Sharpe."""
    pytest.importorskip("tensorboard")
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(log_dir=str(tmp_path))
    rows = {  # step: (sharpe, sortino, drawdown)
        100: (0.5, 0.7, 0.30),
        200: (1.5, 1.1, 0.20),   # best Sharpe
        300: (1.0, 2.0, 0.10),   # best Sortino
    }
    for step, (sharpe, sortino, dd) in rows.items():
        writer.add_scalar("eval_on_valid_set/Sharpe Ratio_mean", sharpe, step)
        writer.add_scalar("eval_on_valid_set/Sortino Ratio", sortino, step)
        writer.add_scalar("eval_on_valid_set/Max Drawdown_mean", dd, step)
    writer.close()

    run = cr.read_run(str(tmp_path))
    assert run.best_step == 200
    assert run.metrics == pytest.approx({"sharpe": 1.5, "sortino": 1.1, "drawdown": 0.20})

    by_sortino = cr.read_run(str(tmp_path), metric_for_best="sortino")
    assert by_sortino.best_step == 300


def test_read_run_without_event_file_raises(tmp_path):
    pytest.importorskip("tensorboard")
    with pytest.raises(FileNotFoundError):
        cr.read_run(str(tmp_path))
