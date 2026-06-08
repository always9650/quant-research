"""IC analyzer — Spearman rank correlation per feature × horizon × split.

Outputs a Markdown table to autoresearch/feature_diag/{config}/ic_report.md
(or to a path given by AUTORESEARCH_OUTPUT env var).

CLI:
  uv run python tools/feature_diagnostics/ic_analyzer.py \\
    --config configs/btcusdt_1min.yaml

To run V2 features, additionally pass --data.processor_version v2.
"""
from __future__ import annotations

import os
import sys
from typing import List

import numpy as np
import pandas as pd

# Make project root importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.arg_parser import parse_args  # noqa: E402
from modules.params import Hyperparameters  # noqa: E402

from tools.feature_diagnostics._lib import (  # noqa: E402
    auto_report_path,
    benjamini_hochberg,
    compute_log_returns,
    default_horizons,
    feature_columns_of,
    ic_pvalue,
    load_and_process_symbol,
    rolling_spearman_ic,
    spearman_ic_and_n,
    write_report_section,
)


# Thresholds for flagging features (from plan §Layer 1 ①)
IC_NOPOWER_THRESHOLD = 0.005
IC_HIGHPOWER_THRESHOLD = 0.02
# FDR level for the strong_test gate. p-values use the overlapping-sample
# correction (n_eff = n / horizon); q-values are Benjamini-Hochberg adjusted
# across every (feature × horizon × split) cell tested in this run.
FDR_ALPHA = 0.05


def analyze_one(
    df: pd.DataFrame, horizons: List[int]
) -> pd.DataFrame:
    """Per-feature IC + IR for each horizon. Returns long-format DataFrame."""
    if "Close" not in df.columns:
        return pd.DataFrame()

    rows = []
    feature_cols = feature_columns_of(df)
    for h in horizons:
        target = compute_log_returns(df["Close"], h)
        for col in feature_cols:
            ic, n_obs = spearman_ic_and_n(df[col], target)
            roll = rolling_spearman_ic(df[col], target, window=1000)
            ic_std = float(roll.std()) if roll.notna().any() else 0.0
            ir = ic / ic_std if ic_std > 1e-9 else 0.0
            # Overlapping-sample corrected p-value (n_eff = n / horizon).
            p_value = ic_pvalue(ic, n_obs, h)
            rows.append(
                {
                    "feature": col,
                    "horizon": h,
                    "ic_mean": ic,
                    "ic_std": ic_std,
                    "ir": ir,
                    "n_obs": n_obs,
                    "p_value": p_value,
                }
            )
    return pd.DataFrame(rows)


def flag_features(merged: pd.DataFrame) -> pd.DataFrame:
    """Add status column based on cross-split behavior.

    ``strong_test`` now requires the Test IC to clear both the magnitude
    threshold AND Benjamini-Hochberg FDR significance (``q_test < FDR_ALPHA``),
    so it is no longer triggered by noise across the hundreds of cells tested.
    """
    pivot = merged.pivot_table(
        index=["feature", "horizon"], columns="split", values="ic_mean"
    ).reset_index()

    # Per (feature, horizon) Test-split FDR q-value, looked up while flagging.
    q_test_map = {}
    if "q_value" in merged.columns:
        test_rows = merged[merged["split"] == "Test"]
        q_test_map = (
            test_rows.set_index(["feature", "horizon"])["q_value"].to_dict()
        )

    flags = []
    q_tests = []
    for _, row in pivot.iterrows():
        ic_train = row.get("Train", np.nan)
        ic_test = row.get("Test", np.nan)
        q_test = q_test_map.get((row["feature"], row["horizon"]), np.nan)
        q_tests.append(q_test)
        flag_parts = []
        if abs(ic_train) < IC_NOPOWER_THRESHOLD and abs(ic_test) < IC_NOPOWER_THRESHOLD:
            flag_parts.append("no_power")
        if (
            not pd.isna(ic_train)
            and not pd.isna(ic_test)
            and ic_train * ic_test < 0
            and abs(ic_train) > IC_NOPOWER_THRESHOLD
            and abs(ic_test) > IC_NOPOWER_THRESHOLD
        ):
            flag_parts.append("regime_flipped")
        if (
            abs(ic_test) >= IC_HIGHPOWER_THRESHOLD
            and not pd.isna(q_test)
            and q_test < FDR_ALPHA
        ):
            flag_parts.append("strong_test")
        flags.append(",".join(flag_parts) if flag_parts else "ok")
    pivot["q_test"] = q_tests
    pivot["flag"] = flags
    return pivot


def to_markdown_section(
    pivot: pd.DataFrame, splits_long: pd.DataFrame, symbol: str
) -> str:
    md = ["## IC Analysis\n"]
    md.append(f"Symbol: **{symbol}**\n")
    md.append(f"Total features × horizons: {len(splits_long)} rows\n")
    md.append(
        "\n> p-values use an overlapping-sample correction "
        "(`n_eff = n / horizon`, Fisher z-transform); `q` is the "
        "Benjamini-Hochberg FDR-adjusted value across every "
        "(feature × horizon × split) cell in this run. "
        f"`strong_test` requires |Test IC| ≥ {IC_HIGHPOWER_THRESHOLD} "
        f"**and** q_test < {FDR_ALPHA}.\n"
    )

    # Top 20 by abs(test IC) at horizon=30
    h30 = pivot[pivot["horizon"] == 30].copy() if "horizon" in pivot.columns else pivot
    if "Test" in h30.columns:
        h30["abs_test"] = h30["Test"].abs()
        top = h30.sort_values("abs_test", ascending=False).head(20)
        md.append("\n### Top 20 features by |Test IC| at horizon=30\n")
        md.append("| feature | Train IC | Valid IC | Test IC | q (Test FDR) | flag |\n")
        md.append("|---|---:|---:|---:|---:|---|\n")
        for _, row in top.iterrows():
            md.append(
                f"| {row['feature']} | "
                f"{row.get('Train', float('nan')):.4f} | "
                f"{row.get('Validation', float('nan')):.4f} | "
                f"{row.get('Test', float('nan')):.4f} | "
                f"{row.get('q_test', float('nan')):.3g} | "
                f"{row.get('flag', '')} |\n"
            )

    # Aggregate counts of flag categories
    counts = pivot["flag"].str.split(",").explode().value_counts()
    md.append("\n### Flag summary\n")
    md.append("| flag | count |\n|---|---:|\n")
    for flag, n in counts.items():
        md.append(f"| {flag} | {n} |\n")

    # No-power features — flag for ablation, NOT automatic removal.
    # Low marginal IC does not mean low value: gating / conditioning features
    # (regime tags, interaction inputs) can carry near-zero marginal IC yet be
    # decisive inside the policy. Decide via ablation, not by dropping here.
    no_power = pivot[pivot["flag"].str.contains("no_power", na=False)]
    if not no_power.empty:
        md.append(
            f"\n### Flag for ablation (no_power — low *marginal* IC, "
            f"n={no_power['feature'].nunique()})\n"
        )
        md.append(
            "_Low marginal IC ≠ useless. These may still have conditional / "
            "interaction value (e.g. gating features). Confirm via ablation "
            "before removing — do not auto-drop._\n"
        )
        for f in sorted(no_power["feature"].unique()):
            md.append(f"- `{f}`\n")

    # Regime-flipped (candidates for renormalization)
    flipped = pivot[pivot["flag"].str.contains("regime_flipped", na=False)]
    if not flipped.empty:
        md.append(
            f"\n### Candidates with regime-flipped IC "
            f"(n={flipped['feature'].nunique()})\n"
        )
        for f in sorted(flipped["feature"].unique()):
            md.append(f"- `{f}`\n")

    return "".join(md) + "\n"


def main():
    args = parse_args()
    hp = Hyperparameters.from_args(args)

    config_name = _config_name_from_argv(hp)
    output_path = os.environ.get("AUTORESEARCH_OUTPUT") or auto_report_path(
        config_name, None, "ic_report.md"
    )
    append = os.environ.get("AUTORESEARCH_APPEND", "").lower() in ("1", "true", "yes")

    horizons = default_horizons()

    if not hp.symbols:
        raise SystemExit("hp.symbols is empty — set --data.symbols first")

    print(
        f"[ic_analyzer] processor={getattr(hp.data, 'processor_version', 'v1')} "
        f"symbol={hp.symbols[0]} config={config_name} → {output_path}"
    )

    splits = load_and_process_symbol(hp, hp.symbols[0])
    if splits is None:
        raise SystemExit(f"No data loaded for symbol={hp.symbols[0]}")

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
    # Benjamini-Hochberg FDR across every (feature × horizon × split) cell.
    if "p_value" in merged.columns:
        merged["q_value"] = benjamini_hochberg(merged["p_value"])
    pivot = flag_features(merged)
    section = to_markdown_section(pivot, merged, hp.symbols[0])

    write_report_section(output_path, section, append=append)
    print(f"[ic_analyzer] wrote section to {output_path}")


def _config_name_from_argv(hp: Hyperparameters) -> str:
    for i, arg in enumerate(sys.argv):
        if arg == "--config" and i + 1 < len(sys.argv):
            return os.path.splitext(os.path.basename(sys.argv[i + 1]))[0]
    return getattr(hp.run, "fit_model", "default").lower()


if __name__ == "__main__":
    main()
