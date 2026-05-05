"""Convenience runner — execute IC + Regime-Split + InfoLoss in one report.

CLI:
  uv run python tools/feature_diagnostics/run_all.py \\
    --config configs/btcusdt_1min.yaml

Optional env: AUTORESEARCH_OUTPUT=/path/to/report.md   (overrides default)
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.arg_parser import parse_args  # noqa: E402
from modules.params import Hyperparameters  # noqa: E402

from tools.feature_diagnostics import ic_analyzer, info_loss, regime_split  # noqa: E402
from tools.feature_diagnostics._lib import auto_report_path  # noqa: E402


def main():
    args = parse_args()
    hp = Hyperparameters.from_args(args)
    if not hp.symbols:
        raise SystemExit("hp.symbols is empty")

    config_name = _config_name_from_argv(hp)
    output_path = os.environ.get("AUTORESEARCH_OUTPUT") or auto_report_path(
        config_name, None, "feature_diag_report.md"
    )
    os.environ["AUTORESEARCH_OUTPUT"] = output_path

    # First call: write fresh; subsequent calls: append
    os.environ["AUTORESEARCH_APPEND"] = "0"
    print(f"\n=== [1/3] IC analysis → {output_path} ===")
    ic_analyzer.main()

    os.environ["AUTORESEARCH_APPEND"] = "1"
    print(f"\n=== [2/3] Regime-split IC → {output_path} ===")
    regime_split.main()

    print(f"\n=== [3/3] Info loss → {output_path} ===")
    info_loss.main()

    print(f"\nDone. Report: {output_path}")


def _config_name_from_argv(hp: Hyperparameters) -> str:
    for i, arg in enumerate(sys.argv):
        if arg == "--config" and i + 1 < len(sys.argv):
            return os.path.splitext(os.path.basename(sys.argv[i + 1]))[0]
    return getattr(hp.run, "fit_model", "default").lower()


if __name__ == "__main__":
    main()
