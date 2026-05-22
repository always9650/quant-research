"""Regime-split IC — stratify each feature's IC by per-window MA × ATR quadrant.

For each window w in hp.window_sizes, splits bars into 4 regime quadrants
(BullHigh / BullLow / BearHigh / BearLow) and computes IC inside each.

Flags features that flip sign across quadrants (regime-unstable).

CLI:
  uv run python tools/feature_diagnostics/regime_split.py \\
    --config configs/btcusdt_1min.yaml
"""
from __future__ import annotations

import os
import sys
from typing import List

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.arg_parser import parse_args  # noqa: E402
from modules.params import Hyperparameters  # noqa: E402
from modules.processors.core.regime_features import (  # noqa: E402
    QUADRANT_LABELS,
    compute_regime_metadata,
)

from tools.feature_diagnostics._lib import (  # noqa: E402
    auto_report_path,
    compute_log_returns,
    feature_columns_of,
    load_and_process_symbol,
    spearman_ic,
    write_report_section,
)


HORIZON_FOR_REGIME = 30  # bars (1MIN → 30 min ahead)
MIN_BARS_PER_QUADRANT = 200


def _processed_to_raw_close(processed_df: pd.DataFrame) -> pd.Series:
    """Recover Close column from processed DataFrame (kept by both V1 and V2)."""
    if "Close" not in processed_df.columns:
        raise ValueError("Processed DataFrame missing Close column")
    return processed_df["Close"]


def _regime_ic_for_split(
    df: pd.DataFrame, window_sizes: List[int], hp: Hyperparameters
) -> pd.DataFrame:
    """Per-(feature, window, quadrant) IC over future log returns."""
    close = _processed_to_raw_close(df)
    target = compute_log_returns(close, HORIZON_FOR_REGIME)

    # Recompute regime metadata on processed df (uses same OHLC raw columns)
    atr_pct_window = getattr(hp.data, "long_window_rank", 5000)
    atr_high_quantile = getattr(hp.data, "regime_atr_high_quantile", 0.66)
    meta = compute_regime_metadata(
        df,
        window_sizes=window_sizes,
        atr_pct_window=atr_pct_window,
        atr_high_quantile=atr_high_quantile,
    )

    feature_cols = feature_columns_of(df)
    rows = []
    for w in window_sizes:
        quadrant_col = meta[f"Regime_Quadrant_{w}"]
        for q_int, q_label in QUADRANT_LABELS.items():
            mask = quadrant_col == q_int
            if mask.sum() < MIN_BARS_PER_QUADRANT:
                continue
            for col in feature_cols:
                ic = spearman_ic(df[col][mask], target[mask])
                rows.append(
                    {
                        "feature": col,
                        "window": w,
                        "quadrant": q_label,
                        "n_bars": int(mask.sum()),
                        "ic": ic,
                    }
                )
    return pd.DataFrame(rows)


def _flag_unstable(per_feature: pd.DataFrame) -> str:
    """Mark a feature as regime_unstable if IC sign flips across quadrants."""
    pos = per_feature["ic"] > 0.005
    neg = per_feature["ic"] < -0.005
    if pos.any() and neg.any():
        return "regime_unstable"
    if (per_feature["ic"].abs() < 0.005).all():
        return "no_power"
    return "ok"


def _df_to_md(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    """Render a DataFrame (single- or multi-index columns) as a GFM table.

    Avoids the optional `tabulate` dependency required by `pd.to_markdown()`.
    """
    if isinstance(df.columns, pd.MultiIndex):
        col_labels = ["/".join(str(p) for p in tup) for tup in df.columns]
    else:
        col_labels = [str(c) for c in df.columns]
    index_label = df.index.name or ""
    headers = [index_label] + col_labels

    def _fmt(v):
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, float) and not np.isnan(v):
            return float_fmt.format(v)
        return str(v)

    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for idx, row in df.iterrows():
        cells = [str(idx)] + [_fmt(v) for v in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def to_markdown_section(
    df: pd.DataFrame, window_sizes: List[int], symbol: str
) -> str:
    md = ["## Regime-Split IC\n"]
    md.append(
        f"Symbol: **{symbol}**  Horizon: **{HORIZON_FOR_REGIME} bars**  "
        f"Min bars per quadrant: **{MIN_BARS_PER_QUADRANT}**\n"
    )

    # Counts per quadrant per window
    md.append("\n### Bar counts per quadrant\n")
    counts = (
        df.groupby(["window", "quadrant"])["n_bars"].first().unstack(fill_value=0)
    )
    md.append(_df_to_md(counts, float_fmt="{:.0f}"))
    md.append("\n")

    # Per-feature flag aggregation across all windows
    md.append("\n### Feature stability across regimes (largest window)\n")
    if window_sizes:
        max_w = max(window_sizes)
        sub = df[df["window"] == max_w]
        flags = (
            sub.groupby("feature").apply(_flag_unstable).reset_index(name="flag")
        )
        unstable = flags[flags["flag"] == "regime_unstable"]
        no_power = flags[flags["flag"] == "no_power"]

        md.append(
            f"- regime_unstable (sign flips across quadrants): "
            f"**{len(unstable)}** features\n"
        )
        md.append(f"- no_power (|IC| < 0.005 in all quadrants): **{len(no_power)}**\n")

        if not unstable.empty:
            md.append("\n#### Unstable features (top 30)\n")
            top = unstable.head(30)["feature"].tolist()
            for f in top:
                ics = sub[sub["feature"] == f]
                ic_str = ", ".join(
                    f"{r['quadrant']}={r['ic']:.3f}" for _, r in ics.iterrows()
                )
                md.append(f"- `{f}`: {ic_str}\n")

    # Heat-map data — pivot for top features by max |IC| range
    md.append("\n### Top 20 features by IC variability across quadrants\n")
    pivot = df.pivot_table(
        index="feature", columns=["window", "quadrant"], values="ic", aggfunc="mean"
    )
    pivot["range"] = pivot.max(axis=1) - pivot.min(axis=1)
    top20 = pivot.sort_values("range", ascending=False).head(20).drop(columns="range")
    md.append(_df_to_md(top20.round(4), float_fmt="{:.4f}"))
    md.append("\n")

    return "".join(md) + "\n"


def main():
    args = parse_args()
    hp = Hyperparameters.from_args(args)

    if not hp.symbols:
        raise SystemExit("hp.symbols is empty")

    config_name = _config_name_from_argv(hp)
    output_path = os.environ.get("AUTORESEARCH_OUTPUT") or auto_report_path(
        config_name, None, "regime_split_report.md"
    )
    append = os.environ.get("AUTORESEARCH_APPEND", "").lower() in ("1", "true", "yes")

    print(
        f"[regime_split] processor={getattr(hp.data, 'processor_version', 'v1')} "
        f"symbol={hp.symbols[0]} → {output_path}"
    )

    splits = load_and_process_symbol(hp, hp.symbols[0])
    if splits is None:
        raise SystemExit(f"No data loaded for symbol={hp.symbols[0]}")

    # Use train split to anchor regime statistics (most data)
    train_df = splits.train
    if train_df.empty:
        raise SystemExit("Train split is empty after processing")

    per_split = _regime_ic_for_split(train_df, hp.window_sizes, hp)
    section = to_markdown_section(per_split, hp.window_sizes, hp.symbols[0])

    write_report_section(output_path, section, append=append)
    print(f"[regime_split] wrote section to {output_path}")


def _config_name_from_argv(hp: Hyperparameters) -> str:
    for i, arg in enumerate(sys.argv):
        if arg == "--config" and i + 1 < len(sys.argv):
            return os.path.splitext(os.path.basename(sys.argv[i + 1]))[0]
    return getattr(hp.run, "fit_model", "default").lower()


if __name__ == "__main__":
    main()
