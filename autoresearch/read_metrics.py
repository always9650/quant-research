"""
Read final evaluation metrics from a training run's TensorBoard events.
Outputs a JSON object to stdout.

Usage:
    uv run python autoresearch/read_metrics.py --run-dir runs/{CONFIG}_{TRIAL_ID}

Output:
    {"sharpe": 1.23, "max_drawdown": 0.15, "cagr": 0.42, "win_rate": 0.55, "sortino": 1.87}
"""
import argparse
import json
import os
import sys
from typing import Optional

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Maps output key → TensorBoard tag prefix (will try _max, _mean, then bare)
EVAL_METRICS: dict[str, str] = {
    "sharpe": "eval_on_valid_set/Sharpe Ratio",
    "max_drawdown": "eval_on_valid_set/Max Drawdown",
    "cagr": "eval_on_valid_set/CAGR",
    "win_rate": "eval_on_valid_set/Win Rate",
    "sortino": "eval_on_valid_set/Sortino Ratio",
}


def find_tfevents_subdir(project_dir: str) -> str:
    """Return the directory that contains a tfevents file.

    Checks project_dir first; if not found, searches one level of subdirs
    (most-recently-modified first).  Mirrors the logic in plot_training_summary.py.
    """
    if any("events.out.tfevents" in f for f in os.listdir(project_dir)):
        return project_dir

    subdirs = sorted(
        [d for d in os.listdir(project_dir) if os.path.isdir(os.path.join(project_dir, d))],
        key=lambda d: os.path.getmtime(os.path.join(project_dir, d)),
        reverse=True,
    )
    for subdir in subdirs:
        subdir_path = os.path.join(project_dir, subdir)
        if any("events.out.tfevents" in f for f in os.listdir(subdir_path)):
            return subdir_path

    raise FileNotFoundError(
        f"No tfevents file found in '{project_dir}' or its subdirectories"
    )


def read_metrics(run_dir: str) -> dict[str, float]:
    """Extract best-model metrics from TensorBoard events.

    "Best model" is defined as the training step where eval Sharpe Ratio is highest.
    All other metrics (drawdown, cagr, etc.) are read at that same step.
    Falls back to the last recorded step if the step is not found for a given metric.
    """
    log_dir = find_tfevents_subdir(run_dir)

    event_file: Optional[str] = next(
        (f for f in os.listdir(log_dir) if "events.out.tfevents" in f), None
    )
    if event_file is None:
        raise FileNotFoundError(f"No tfevents file found in '{log_dir}'")

    acc = EventAccumulator(os.path.join(log_dir, event_file), size_guidance={"scalars": 0})
    acc.Reload()
    available_tags: set[str] = set(acc.Tags().get("scalars", []))

    # Find the step with the highest eval Sharpe Ratio (best model step)
    best_step: Optional[int] = None
    sharpe_prefix = EVAL_METRICS["sharpe"]
    for suffix in ("_max", "_mean", ""):
        tag = f"{sharpe_prefix}{suffix}"
        if tag in available_tags:
            scalars = acc.Scalars(tag)
            if scalars:
                best_step = max(scalars, key=lambda s: s.value).step
            break

    result: dict[str, float] = {}
    for key, tag_prefix in EVAL_METRICS.items():
        for suffix in ("_max", "_mean", ""):
            tag = f"{tag_prefix}{suffix}"
            if tag in available_tags:
                scalars = acc.Scalars(tag)
                if scalars:
                    if best_step is not None:
                        at_best = next((s for s in scalars if s.step == best_step), None)
                        result[key] = round((at_best or scalars[-1]).value, 6)
                    else:
                        result[key] = round(scalars[-1].value, 6)
                break

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read final evaluation metrics from a TensorBoard run directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Output: JSON to stdout, e.g. {"sharpe": 1.23, "max_drawdown": 0.15, ...}',
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Path to the project run directory (e.g. runs/btcusdt_1min_001).",
    )
    args = parser.parse_args()

    try:
        metrics = read_metrics(args.run_dir)
        print(json.dumps(metrics, indent=2))
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        print("{}")
        sys.exit(1)


if __name__ == "__main__":
    main()
