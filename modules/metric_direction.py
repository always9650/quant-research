"""Which evaluation metrics are "lower is better".

Single definition shared by best-model selection in training (`modules/callback.py`) and by the
best-step selection of `tools/compare_runs.py`, so the two cannot drift. Keys are the display names
of `modules.performance_metrics.METRIC_DISPLAY_NAMES` (the TensorBoard tag suffix after
`eval_on_valid_set/`). Kept dependency-free so instruments can import it without the training stack.
"""
from __future__ import annotations

# Drawdown-type metrics: a smaller value is better. Every other metric: larger is better.
MINIMIZE_METRICS: frozenset[str] = frozenset({"Max Drawdown", "Ulcer Index"})


def higher_is_better(display_name: str) -> bool:
    """True unless `display_name` is one of `MINIMIZE_METRICS`."""
    return display_name not in MINIMIZE_METRICS
