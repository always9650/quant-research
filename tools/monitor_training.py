"""
Monitor an in-progress training run and decide whether to early-kill.

Reads TensorBoard events on each call and persists per-call state to
``{log_dir}/.monitor_state.json`` (last 3 snapshots, ~90 min memory at
30 min cadence). Designed to be invoked periodically (every 30 min) by
the autoresearch program agents (``program.md`` / ``data_program.md`` /
``debug_program.md``).

Usage:
    uv run python tools/monitor_training.py \\
        --run-dir runs/{PROJECT}/{TRAINING_DIR} \\
        --total-timesteps 3000000

Output (JSON to stdout):
    {
      "should_kill": bool,
      "reasons": [...],            # empty list when should_kill=false
      "diagnosis": str,            # human-readable summary
      "latest_metrics": {...},     # scalar snapshot from this call
      "history_length": int
    }

The four monitored conditions (any triggers should_kill=true):
  a. reward stagnation        — rollout/ep_rew_mean 連續 3 次 < 1% 相對變化
  b. entropy collapse + flat  — |train/entropy_loss| < 0.01 AND condition a 也成立
  c. value loss explosion     — train/value_loss 連續 2 次 ratio > 10x
  d. eval Sharpe regression   — 最近 eval Sharpe < 歷史最高 × 0.5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SCALAR_REWARD = "rollout/ep_rew_mean"
SCALAR_ENTROPY = "train/entropy_loss"
SCALAR_VALUE_LOSS = "train/value_loss"
SCALAR_EVAL_SHARPE_PREFIX = "eval_on_valid_set/Sharpe Ratio"

REWARD_STAGNATION_REL_CHANGE = 0.01
ENTROPY_COLLAPSE_ABS = 0.01
VALUE_LOSS_EXPLOSION_RATIO = 10.0
EVAL_SHARPE_REGRESSION_FRACTION = 0.5

HISTORY_KEEP = 3
STATE_FILENAME = ".monitor_state.json"


def find_tfevents_subdir(run_dir: str) -> Optional[str]:
    """Return directory containing a tfevents file, or None if absent.

    Mirrors the layered lookup in autoresearch/read_metrics.py.
    """
    if not os.path.isdir(run_dir):
        return None
    if any("events.out.tfevents" in f for f in os.listdir(run_dir)):
        return run_dir
    subdirs = sorted(
        [d for d in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, d))],
        key=lambda d: os.path.getmtime(os.path.join(run_dir, d)),
        reverse=True,
    )
    for subdir in subdirs:
        subdir_path = os.path.join(run_dir, subdir)
        try:
            if any("events.out.tfevents" in f for f in os.listdir(subdir_path)):
                return subdir_path
        except OSError:
            continue
    return None


def _read_latest_scalar(acc: EventAccumulator, tag: str) -> Optional[tuple[int, float]]:
    available = set(acc.Tags().get("scalars", []))
    if tag not in available:
        return None
    scalars = acc.Scalars(tag)
    if not scalars:
        return None
    last = scalars[-1]
    return last.step, float(last.value)


def _read_eval_sharpe_series(acc: EventAccumulator) -> list[tuple[int, float]]:
    available = set(acc.Tags().get("scalars", []))
    for suffix in ("_max", "_mean", ""):
        tag = f"{SCALAR_EVAL_SHARPE_PREFIX}{suffix}"
        if tag in available:
            scalars = acc.Scalars(tag)
            return [(s.step, float(s.value)) for s in scalars]
    return []


def _load_state(state_path: Path) -> list[dict]:
    if not state_path.exists():
        return []
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def _save_state(state_path: Path, history: list[dict]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def _collect_snapshot(log_dir: str) -> tuple[dict[str, float], list[tuple[int, float]], int]:
    event_file = next(
        (f for f in os.listdir(log_dir) if "events.out.tfevents" in f), None
    )
    if event_file is None:
        return {}, [], 0

    acc = EventAccumulator(os.path.join(log_dir, event_file), size_guidance={"scalars": 0})
    acc.Reload()

    scalars: dict[str, float] = {}
    latest_step = 0
    for tag in (SCALAR_REWARD, SCALAR_ENTROPY, SCALAR_VALUE_LOSS):
        result = _read_latest_scalar(acc, tag)
        if result is not None:
            step, value = result
            scalars[tag] = value
            latest_step = max(latest_step, step)

    eval_series = _read_eval_sharpe_series(acc)
    if eval_series:
        latest_step = max(latest_step, eval_series[-1][0])
        scalars[f"{SCALAR_EVAL_SHARPE_PREFIX}_max"] = eval_series[-1][1]

    return scalars, eval_series, latest_step


def check_reward_stagnation(history: list[dict]) -> bool:
    if len(history) < HISTORY_KEEP:
        return False
    rewards = [h["scalars"].get(SCALAR_REWARD) for h in history[-HISTORY_KEEP:]]
    if any(r is None for r in rewards):
        return False
    base = max(abs(rewards[0]), 1e-9)
    return all(abs(r - rewards[0]) / base < REWARD_STAGNATION_REL_CHANGE for r in rewards)


def check_entropy_collapse(history: list[dict]) -> bool:
    if not history:
        return False
    latest = history[-1]["scalars"].get(SCALAR_ENTROPY)
    if latest is None:
        return False
    if abs(latest) >= ENTROPY_COLLAPSE_ABS:
        return False
    return check_reward_stagnation(history)


def check_value_loss_explosion(history: list[dict]) -> bool:
    if len(history) < HISTORY_KEEP:
        return False
    series = [h["scalars"].get(SCALAR_VALUE_LOSS) for h in history[-HISTORY_KEEP:]]
    if any(v is None or v <= 0 for v in series):
        return False
    return (
        series[1] / series[0] > VALUE_LOSS_EXPLOSION_RATIO
        and series[2] / series[1] > VALUE_LOSS_EXPLOSION_RATIO
    )


def check_eval_sharpe_regression(eval_series: list[tuple[int, float]]) -> bool:
    if len(eval_series) < 2:
        return False
    values = [v for _, v in eval_series]
    historical_max = max(values)
    if historical_max <= 0:
        return False
    return values[-1] < historical_max * EVAL_SHARPE_REGRESSION_FRACTION


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Periodic training monitor: read tfevents and decide whether to early-kill "
            "based on 4 conditions (reward stagnation / entropy collapse / value loss "
            "explosion / eval Sharpe regression). State is persisted across calls."
        ),
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Path containing tfevents (or one level above; auto-detects subdirectory).",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        required=True,
        help="Expected total timesteps for this training run (used in diagnosis output).",
    )
    parser.add_argument(
        "--state-file",
        type=str,
        default=None,
        help=f"Override state file path (default: <log_dir>/{STATE_FILENAME}).",
    )
    args = parser.parse_args()

    log_dir = find_tfevents_subdir(args.run_dir)
    if log_dir is None:
        result = {
            "should_kill": False,
            "reasons": [],
            "diagnosis": "No tfevents yet (training may not have started writing).",
            "latest_metrics": {},
            "history_length": 0,
        }
        print(json.dumps(result, indent=2))
        return

    state_path = Path(args.state_file) if args.state_file else Path(log_dir) / STATE_FILENAME
    history = _load_state(state_path)

    scalars, eval_series, latest_step = _collect_snapshot(log_dir)
    if not scalars:
        result = {
            "should_kill": False,
            "reasons": [],
            "diagnosis": "tfevents present but no monitored scalars yet.",
            "latest_metrics": {},
            "history_length": len(history),
        }
        print(json.dumps(result, indent=2))
        return

    snapshot = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "num_timesteps": latest_step,
        "scalars": scalars,
    }
    history.append(snapshot)
    history = history[-HISTORY_KEEP:]
    _save_state(state_path, history)

    reasons: list[str] = []
    if check_reward_stagnation(history):
        reasons.append("a_reward_stagnation")
    if check_entropy_collapse(history):
        reasons.append("b_entropy_collapse")
    if check_value_loss_explosion(history):
        reasons.append("c_value_loss_explosion")
    if check_eval_sharpe_regression(eval_series):
        reasons.append("d_eval_sharpe_regression")

    expected = {SCALAR_REWARD, SCALAR_ENTROPY, SCALAR_VALUE_LOSS,
                f"{SCALAR_EVAL_SHARPE_PREFIX}_max"}
    missing = sorted(expected - scalars.keys())

    progress = f"timestep {latest_step:,} / {args.total_timesteps:,}"
    diagnosis = (
        f"EarlyKill triggered ({progress}): {', '.join(reasons)}"
        if reasons
        else f"All checks passed ({progress})"
    )
    if missing:
        diagnosis += f" [missing scalars: {', '.join(missing)}]"

    result = {
        "should_kill": bool(reasons),
        "reasons": reasons,
        "diagnosis": diagnosis,
        "latest_metrics": scalars,
        "missing_scalars": missing,
        "history_length": len(history),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
