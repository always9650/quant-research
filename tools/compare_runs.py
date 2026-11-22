"""
Compare two training runs' TensorBoard scalars at their best step (default: best Sharpe).

Outputs side-by-side diff + standardized improvement per _common.md §4.

Usage:
    uv run python tools/compare_runs.py \
        --baseline runs/<config>_<id>/Training_N \
        --candidate runs/<config>_<id>/Training_M \
        [--metric-for-best sharpe|sortino|cagr|drawdown|winrate] \
        [--noise-floor 0.10] \
        [--output md|json|both]

"Best step" = the step with the largest value of --metric-for-best, or the smallest for
lower-is-better metrics (drawdown; see modules/metric_direction.py). The default, sharpe, is
unchanged: largest Sharpe, first such step on ties.

Decision per _common.md §4:
    improvement = 0.40*delta_hat_sharpe + 0.30*delta_hat_sortino
                  + 0.20*(-delta_hat_drawdown) + 0.10*delta_hat_winrate
    where delta_hat = (cand - base) / max(|base|, eps),  eps = 0.05
    Keep if improvement > max(noise_floor, 0.05) AND delta_hat_sharpe > 0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Optional

# `uv run python tools/compare_runs.py` puts tools/ on sys.path, not the repo root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from modules.metric_direction import higher_is_better  # noqa: E402  (dependency-free)

if TYPE_CHECKING:  # tensorboard is imported in read_run(): the pure functions and --help need no training stack
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


EPS = 0.05  # avoid divide-by-zero when baseline near 0


# Tag prefix → friendly name. Tries _mean first, then bare, then _max as last resort.
PRIMARY_METRICS = {
    "sharpe":   "eval_on_valid_set/Sharpe Ratio",
    "sortino":  "eval_on_valid_set/Sortino Ratio",
    "cagr":     "eval_on_valid_set/CAGR",
    "drawdown": "eval_on_valid_set/Max Drawdown",
    "winrate":  "eval_on_valid_set/Win Rate",
}

# Diagnostic-only (reported but not in improvement formula)
DIAGNOSTIC_METRICS = {
    "total_assets":      "eval_on_valid_set/total_assets",
    "total_trades":      "eval_on_valid_set/Total Trades",
    "ep_rew_mean":       "rollout/ep_rew_mean",
    "explained_var":     "train/explained_variance",
    "entropy_loss":      "train/entropy_loss",
}

WEIGHTS = {"sharpe": 0.40, "sortino": 0.30, "drawdown": 0.20, "winrate": 0.10}


@dataclass
class RunRead:
    run_dir: str
    best_step: Optional[int]
    metrics: dict[str, float]


def _find_tfevents_dir(project_dir: str) -> str:
    if any("events.out.tfevents" in f for f in os.listdir(project_dir)):
        return project_dir
    subdirs = sorted(
        [d for d in os.listdir(project_dir) if os.path.isdir(os.path.join(project_dir, d))],
        key=lambda d: os.path.getmtime(os.path.join(project_dir, d)),
        reverse=True,
    )
    for s in subdirs:
        p = os.path.join(project_dir, s)
        if any("events.out.tfevents" in f for f in os.listdir(p)):
            return p
    raise FileNotFoundError(f"No tfevents under {project_dir}")


def _read_scalar_at_step(acc: EventAccumulator, tag_prefix: str,
                         available: set[str], step: Optional[int]) -> Optional[float]:
    """Try suffixes in order. Read value at `step` if given, else last value."""
    for suffix in ("_mean", ""):
        tag = f"{tag_prefix}{suffix}"
        if tag in available:
            scalars = acc.Scalars(tag)
            if not scalars:
                continue
            if step is not None:
                at = next((s for s in scalars if s.step == step), None)
                if at is not None:
                    return float(at.value)
            return float(scalars[-1].value)
    return None


def metric_higher_is_better(metric_key: str) -> bool:
    """Direction of a PRIMARY_METRICS key, from its display name (tag suffix after the '/')."""
    return higher_is_better(PRIMARY_METRICS[metric_key].rsplit("/", 1)[-1])


def pick_best_step(scalars: Iterable, metric_key: str) -> Optional[int]:
    """Step of the best scalar (`.step`, `.value`): max, or min for lower-is-better metrics.

    Ties go to the first such step (built-in max/min). None when there are no scalars.
    """
    scalars = list(scalars)
    if not scalars:
        return None
    choose = max if metric_higher_is_better(metric_key) else min
    return choose(scalars, key=lambda s: s.value).step


def read_run(run_dir: str, metric_for_best: str = "sharpe") -> RunRead:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log_dir = _find_tfevents_dir(run_dir)
    event_file = next((f for f in os.listdir(log_dir) if "events.out.tfevents" in f), None)
    if event_file is None:
        raise FileNotFoundError(f"No tfevents file in {log_dir}")
    acc = EventAccumulator(os.path.join(log_dir, event_file), size_guidance={"scalars": 0})
    acc.Reload()
    available = set(acc.Tags().get("scalars", []))

    # Find best step by metric_for_best
    best_prefix = PRIMARY_METRICS[metric_for_best]
    best_step: Optional[int] = None
    for suffix in ("_mean", ""):
        tag = f"{best_prefix}{suffix}"
        if tag in available:
            best_step = pick_best_step(acc.Scalars(tag), metric_for_best)
            break

    out: dict[str, float] = {}
    for key, prefix in {**PRIMARY_METRICS, **DIAGNOSTIC_METRICS}.items():
        val = _read_scalar_at_step(acc, prefix, available, best_step)
        if val is not None:
            out[key] = val
    return RunRead(run_dir=run_dir, best_step=best_step, metrics=out)


def standardized_delta(base: float, cand: float) -> float:
    """Δ̂ = (cand - base) / max(|base|, EPS) per _common.md §4.1."""
    denom = max(abs(base), EPS)
    return (cand - base) / denom


def compute_improvement(base: dict[str, float], cand: dict[str, float]) -> dict[str, float]:
    """Weighted improvement per _common.md §4.2 (standardized Δ̂)."""
    deltas: dict[str, float] = {}
    contrib: dict[str, float] = {}
    total = 0.0
    for key, w in WEIGHTS.items():
        if key not in base or key not in cand:
            continue
        d_hat = standardized_delta(base[key], cand[key])
        deltas[key] = d_hat
        # drawdown shrinks = improvement, take negative
        signed = (-d_hat) if key == "drawdown" else d_hat
        contrib[key] = w * signed
        total += contrib[key]
    return {"deltas": deltas, "contrib": contrib, "improvement": total}


def decide(imp: dict, noise_floor: float, n_trials_lt_3: bool = False) -> str:
    """Apply _common.md §4.4 decision branches (noise gate first)."""
    delta_sharpe = imp["deltas"].get("sharpe", 0.0)
    score = imp["improvement"]
    threshold = max(noise_floor, 0.05)

    if n_trials_lt_3:
        # Per §4.2: trials < 3 use ΔSharpe alone (still standardized)
        if delta_sharpe > threshold:
            return f"Keep (Δ̂Sharpe={delta_sharpe:+.3f} > {threshold:.3f})"
        if delta_sharpe > 0:
            return f"Noise (Δ̂Sharpe={delta_sharpe:+.3f} ≤ noise_floor {threshold:.3f})"
        return f"Refine/Noise (Δ̂Sharpe={delta_sharpe:+.3f} ≤ 0)"

    if score > threshold and delta_sharpe > 0:
        return f"Keep (improvement={score:+.3f} > {threshold:.3f}, Δ̂Sharpe={delta_sharpe:+.3f})"
    if score > 0:
        return f"Noise (improvement={score:+.3f} > 0 but ≤ noise_floor {threshold:.3f} or Δ̂Sharpe≤0)"
    return f"Refine/Noise (improvement={score:+.3f} ≤ 0)"


def render_markdown(base: RunRead, cand: RunRead, imp: dict, decision: str,
                    noise_floor: float, metric_for_best: str) -> str:
    lines = []
    lines.append(f"# Run Comparison")
    lines.append("")
    lines.append(f"| | baseline | candidate |")
    lines.append(f"|---|---|---|")
    lines.append(f"| run | `{base.run_dir}` | `{cand.run_dir}` |")
    lines.append(f"| best step ({metric_for_best}) | {base.best_step} | {cand.best_step} |")
    lines.append("")
    lines.append("## Primary metrics (enter §4 formula)")
    lines.append("")
    lines.append("| metric | baseline | candidate | Δ raw | Δ̂ standardized | weight × signed Δ̂ |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for k in WEIGHTS:
        if k not in base.metrics or k not in cand.metrics:
            continue
        b = base.metrics[k]
        c = cand.metrics[k]
        d_raw = c - b
        d_hat = imp["deltas"][k]
        contrib = imp["contrib"][k]
        sign_note = " (DD: −Δ̂)" if k == "drawdown" else ""
        lines.append(
            f"| {k} | {b:+.4f} | {c:+.4f} | {d_raw:+.4f} | {d_hat:+.4f} | {contrib:+.4f}{sign_note} |"
        )
    lines.append("")
    lines.append(f"**Weighted improvement** = `{imp['improvement']:+.4f}`")
    lines.append(f"**Noise floor** = `{max(noise_floor, 0.05):+.4f}`")
    lines.append("")
    lines.append("## Decision (per _common.md §4.4)")
    lines.append("")
    lines.append(f"> {decision}")
    lines.append("")
    lines.append("## Diagnostic metrics (reported, not in formula)")
    lines.append("")
    lines.append("| metric | baseline | candidate | Δ raw |")
    lines.append("|---|---:|---:|---:|")
    for k in DIAGNOSTIC_METRICS:
        if k not in base.metrics or k not in cand.metrics:
            continue
        b = base.metrics[k]
        c = cand.metrics[k]
        lines.append(f"| {k} | {b:+.4f} | {c:+.4f} | {c - b:+.4f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Compare two training runs at their best-metric step "
                    "and compute standardized weighted improvement per _common.md §4."
    )
    p.add_argument("--baseline", required=True, help="Baseline run dir (e.g. runs/foo/Training_1)")
    p.add_argument("--candidate", required=True, help="Candidate run dir")
    p.add_argument("--metric-for-best", default="sharpe", choices=list(PRIMARY_METRICS),
                   help="Which metric defines 'best step': largest value, smallest for "
                        "drawdown (default: sharpe)")
    p.add_argument("--noise-floor", type=float, default=0.10,
                   help="σ_seed_baseline estimate; improvement must exceed max(this, 0.05). "
                        "Default 0.10 (conservative when no cross-seed estimate yet).")
    p.add_argument("--n-trials-lt-3", action="store_true",
                   help="Apply trials<3 rule: use Δ̂Sharpe alone (per §4.2)")
    p.add_argument("--output", default="md", choices=["md", "json", "both"])
    args = p.parse_args()

    base = read_run(args.baseline, args.metric_for_best)
    cand = read_run(args.candidate, args.metric_for_best)

    if not base.metrics or not cand.metrics:
        print("Error: failed to read scalars from one of the runs", file=sys.stderr)
        sys.exit(1)

    imp = compute_improvement(base.metrics, cand.metrics)
    decision = decide(imp, args.noise_floor, args.n_trials_lt_3)

    if args.output in ("md", "both"):
        print(render_markdown(base, cand, imp, decision, args.noise_floor, args.metric_for_best))
    if args.output in ("json", "both"):
        out = {
            "baseline": {"run_dir": base.run_dir, "best_step": base.best_step, "metrics": base.metrics},
            "candidate": {"run_dir": cand.run_dir, "best_step": cand.best_step, "metrics": cand.metrics},
            "deltas_standardized": imp["deltas"],
            "weighted_contrib": imp["contrib"],
            "improvement": imp["improvement"],
            "noise_floor": max(args.noise_floor, 0.05),
            "decision": decision,
        }
        if args.output == "both":
            print("\n---\n```json")
        print(json.dumps(out, indent=2))
        if args.output == "both":
            print("```")


if __name__ == "__main__":
    main()
