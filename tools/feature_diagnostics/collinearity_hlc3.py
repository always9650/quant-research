"""B5 — HLC3 vs Close-counterpart collinearity (feature-feature correlation).

For each HLC3 mirror feature, computes Pearson + Spearman correlation against its
Close-based counterpart over the processed Train split. High |corr| => the HLC3
feature is a redundant duplicate (prune candidate). Reuses the same load/process
path as ic_dump (force_raw + live processor).

CLI:
  AUTORESEARCH_OUTPUT=path/to/collinearity.csv \\
  uv run python tools/feature_diagnostics/collinearity_hlc3.py \\
    --config configs/btcusdt_1min.yaml --data.processor_version v3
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
    load_and_process_symbol,
)
from tools.feature_diagnostics.ic_analyzer import _config_name_from_argv  # noqa: E402


def _pairs(cols: set[str]) -> list[tuple[str, str]]:
    """HLC3 feature -> Close counterpart name mapping, for cols present."""
    out: list[tuple[str, str]] = []
    for c in sorted(cols):
        if "HLC3" not in c:
            continue
        # RSI_HLC3_20 -> RSI_20 ; BB_Width_HLC3_50 -> BB_Width_50 ;
        # Skew_HLC3_State_20 -> Skew_State_20 ; Momentum_HLC3 -> Momentum
        base = c.replace("_HLC3", "")
        if base in cols:
            out.append((c, base))
    return out


def main() -> None:
    hp = Hyperparameters.from_args(parse_args())
    config_name = _config_name_from_argv(hp)
    output_path = os.environ.get("AUTORESEARCH_OUTPUT") or auto_report_path(
        config_name, None, "collinearity_hlc3.csv"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    splits = load_and_process_symbol(hp, hp.symbols[0])
    if splits is None:
        raise SystemExit("No data loaded")
    split_map = dict(splits.items())
    df = split_map.get("Train")
    if df is None or df.empty:
        raise SystemExit("Train split empty")

    cols = set(df.columns)
    pairs = _pairs(cols)
    rows = []
    for hlc3, base in pairs:
        a = pd.to_numeric(df[hlc3], errors="coerce")
        b = pd.to_numeric(df[base], errors="coerce")
        m = a.notna() & b.notna()
        pear = float(a[m].corr(b[m])) if m.sum() > 2 else float("nan")
        spear = float(a[m].corr(b[m], method="spearman")) if m.sum() > 2 else float("nan")
        rows.append({"hlc3_feature": hlc3, "close_counterpart": base,
                     "pearson": round(pear, 4), "spearman": round(spear, 4)})
    out = pd.DataFrame(rows).sort_values("spearman", ascending=False)
    out.to_csv(output_path, index=False)
    print(f"[collinearity_hlc3] {len(rows)} HLC3 pairs → {output_path}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
