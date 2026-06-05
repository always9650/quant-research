"""IC dump — full per-feature × horizon × split IC/IR table to CSV.

Unlike ic_analyzer.py (which emits only a Top-20 Markdown section), this dumps
the COMPLETE long-format IC table so named low-IC features can be tracked across
a before/after edit. Built for the B-class IC/MI research (research_audit_todo.md):
run once before a feature edit, once after, then diff the named columns.

Reuses the exact same load/process/IC path as ic_analyzer so numbers are
comparable to the standard Layer 1 gate.

CLI:
  AUTORESEARCH_OUTPUT=path/to/ic_full.csv \\
  uv run python tools/feature_diagnostics/ic_dump.py \\
    --config configs/btcusdt_1min.yaml --data.processor_version v2

If AUTORESEARCH_OUTPUT is unset, writes to
autoresearch/feature_diag/{config}/ic_full.csv.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.arg_parser import parse_args  # noqa: E402
from modules.params import Hyperparameters  # noqa: E402

from tools.feature_diagnostics._lib import (  # noqa: E402
    auto_report_path,
    default_horizons,
    load_and_process_symbol,
)
from tools.feature_diagnostics.ic_analyzer import (  # noqa: E402
    _config_name_from_argv,
    analyze_one,
)


def main() -> None:
    hp = Hyperparameters.from_args(parse_args())
    config_name = _config_name_from_argv(hp)

    output_path = os.environ.get("AUTORESEARCH_OUTPUT") or auto_report_path(
        config_name, None, "ic_full.csv"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if not hp.symbols:
        raise SystemExit("hp.symbols is empty — set --data.symbols first")

    print(
        f"[ic_dump] processor={getattr(hp.data, 'processor_version', 'v1')} "
        f"symbol={hp.symbols[0]} config={config_name} → {output_path}"
    )

    splits = load_and_process_symbol(hp, hp.symbols[0])
    if splits is None:
        raise SystemExit(f"No data loaded for symbol={hp.symbols[0]}")

    horizons = default_horizons()
    long_rows = []
    for split_name, df in splits.items():
        if df.empty:
            continue
        per_split = analyze_one(df, horizons)
        per_split["split"] = split_name
        long_rows.append(per_split)

    if not long_rows:
        raise SystemExit("All splits are empty after processing")

    merged = pd.concat(long_rows, ignore_index=True)
    merged = merged.sort_values(["feature", "horizon", "split"]).reset_index(drop=True)
    merged.to_csv(output_path, index=False)
    print(f"[ic_dump] wrote {len(merged)} rows ({merged['feature'].nunique()} features) → {output_path}")


if __name__ == "__main__":
    main()
