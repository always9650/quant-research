"""Info-loss analyzer — quantify clipping & normalization information loss.

For each feature, compute:
  - clip_ratio: % of bars where the un-clipped z-score has |z| > 3
                (these would be flattened to ±3 by V1's hard-clip)
  - mi_raw:     mutual information(raw_feature_z_uncapped, future_30bar_log_return)
  - mi_norm:    mutual information(normalized_feature_in_processed_df, target)
  - mi_loss:    1 - mi_norm / mi_raw

Flags features with clip_ratio > 5% (tail info severely lost) or mi_loss > 30%.

CLI:
  uv run python tools/feature_diagnostics/info_loss.py \\
    --config configs/btcusdt_1min.yaml
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.arg_parser import parse_args  # noqa: E402
from modules.params import Hyperparameters  # noqa: E402

from tools.feature_diagnostics._lib import (  # noqa: E402
    auto_report_path,
    build_processor,
    compute_log_returns,
    feature_columns_of,
    load_and_process_symbol,
    mutual_information,
    write_report_section,
)
from modules.load_data import (  # noqa: E402
    DataLoader,
    split_df_by_date,
    split_df_by_rate,
)


HORIZON = 30
CLIP_RATIO_FLAG = 0.05
MI_LOSS_FLAG = 0.30
NORMALIZE_SKIP_PREFIXES = ("RSI_", "BB_Position_", "BB_Width_", "Regime_")


def _z_uncapped(s: pd.Series, window: int) -> pd.Series:
    """Z-score using rolling window, no clipping applied."""
    mean = s.rolling(window=window).mean()
    std = s.rolling(window=window).std()
    return (s - mean) / (std + 1e-8)


def _load_pre_normalize_features(hp: Hyperparameters) -> pd.DataFrame:
    """Re-run feature computation but skip the normalize step.

    Returns the feature DataFrame BEFORE _normalize_features is called.
    """
    loader = DataLoader(hp)
    processor = build_processor(hp)

    raw_df = None
    for df, sym in loader.load_stocks([hp.symbols[0]], force_raw=True):
        if sym == hp.symbols[0] and not df.empty:
            raw_df = df
            break
    if raw_df is None:
        return pd.DataFrame()

    train_part = split_df_by_date(
        raw_df, end=hp.train_end_date, column_name="Date"
    )
    train_df, _ = split_df_by_rate(train_part, hp.train_valid_split_rate)
    train_df = train_df.copy()
    train_df.columns = [c.capitalize() for c in train_df.columns]

    # Mirror V2 process()'s OHLCV float coercion — npy load via allow_pickle yields
    # object dtype, which makes 0/0 raise ZeroDivisionError instead of returning NaN.
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in train_df.columns:
            train_df[col] = pd.to_numeric(
                train_df[col], errors="coerce"
            ).astype(float)

    processor._precompute_shared_indicators(train_df)
    feature_groups = list(processor.feature_groups)
    if "Volume" in train_df.columns:
        from modules.processors.core.volume_features import VolumeFeatures

        feature_groups.append(VolumeFeatures())
        # If V2, also add microstructure
        if getattr(processor.hp.data, "enable_microstructure_features", True):
            try:
                from modules.processors.core.microstructure_features import (
                    MicrostructureFeatures,
                )

                feature_groups.append(MicrostructureFeatures())
            except ImportError:
                pass

    for group in feature_groups:
        train_df = group.compute(train_df, hp)

    if hasattr(processor, "_process_interaction_features"):
        processor._process_interaction_features(train_df)

    return train_df


def analyze(hp: Hyperparameters) -> pd.DataFrame:
    raw_features_df = _load_pre_normalize_features(hp)
    splits = load_and_process_symbol(hp, hp.symbols[0])
    if splits is None or raw_features_df.empty:
        return pd.DataFrame()

    norm_df = splits.train
    if norm_df.empty:
        return pd.DataFrame()

    # Align lengths via min length (warmup may differ)
    n = min(len(raw_features_df), len(norm_df))
    raw_features_df = raw_features_df.iloc[-n:].reset_index(drop=True)
    norm_df = norm_df.iloc[-n:].reset_index(drop=True)

    if "Close" not in norm_df.columns:
        return pd.DataFrame()
    target = compute_log_returns(norm_df["Close"], HORIZON)

    z_window = (
        max(hp.window_sizes) if hp.window_sizes else 20
    )

    rows = []
    for col in feature_columns_of(norm_df):
        if any(col.startswith(p) for p in NORMALIZE_SKIP_PREFIXES):
            # Already-scaled / categorical — skip clip analysis
            mi_norm = mutual_information(
                norm_df[col].values, target.values, bins=20
            )
            rows.append(
                {
                    "feature": col,
                    "clip_ratio": 0.0,
                    "mi_raw": float("nan"),
                    "mi_norm": mi_norm,
                    "mi_loss": float("nan"),
                    "skipped_normalize": True,
                }
            )
            continue

        if col not in raw_features_df.columns:
            continue

        raw = raw_features_df[col].astype(float)
        z = _z_uncapped(raw, z_window)
        valid = z.dropna()
        clip_ratio = float((valid.abs() > 3.0).mean()) if len(valid) else 0.0

        mi_raw = mutual_information(z.values, target.values, bins=20)
        mi_norm = mutual_information(norm_df[col].values, target.values, bins=20)
        mi_loss = (
            float(1.0 - mi_norm / mi_raw) if mi_raw > 1e-9 else float("nan")
        )

        rows.append(
            {
                "feature": col,
                "clip_ratio": clip_ratio,
                "mi_raw": mi_raw,
                "mi_norm": mi_norm,
                "mi_loss": mi_loss,
                "skipped_normalize": False,
            }
        )
    return pd.DataFrame(rows)


def to_markdown_section(df: pd.DataFrame, symbol: str, processor_version: str) -> str:
    md = ["## Information Loss Analysis\n"]
    md.append(
        f"Symbol: **{symbol}**  Processor: **{processor_version}**  "
        f"Horizon: **{HORIZON} bars**\n"
    )
    md.append(
        f"\nThresholds: clip_ratio > **{CLIP_RATIO_FLAG:.0%}** (tail loss); "
        f"mi_loss > **{MI_LOSS_FLAG:.0%}** (over-normalized)\n"
    )

    if df.empty:
        md.append("\n_No data — analysis skipped._\n")
        return "".join(md)

    df = df.copy()
    df["flag"] = ""
    df.loc[df["clip_ratio"] > CLIP_RATIO_FLAG, "flag"] += "clip_loss;"
    df.loc[df["mi_loss"] > MI_LOSS_FLAG, "flag"] += "over_normalized;"
    df["flag"] = df["flag"].str.rstrip(";").replace("", "ok")

    # Worst offenders
    worst_clip = df.sort_values("clip_ratio", ascending=False).head(15)
    md.append("\n### Top 15 features by clip_ratio (tail info lost)\n")
    md.append("| feature | clip_ratio | mi_raw | mi_norm | mi_loss | flag |\n")
    md.append("|---|---:|---:|---:|---:|---|\n")
    for _, row in worst_clip.iterrows():
        md.append(
            f"| {row['feature']} | {row['clip_ratio']:.2%} | "
            f"{row['mi_raw']:.4f} | {row['mi_norm']:.4f} | "
            f"{row['mi_loss']:.2f} | {row['flag']} |\n"
        )

    worst_mi = df.dropna(subset=["mi_loss"]).sort_values("mi_loss", ascending=False).head(15)
    md.append("\n### Top 15 features by mi_loss (over-normalized)\n")
    md.append("| feature | clip_ratio | mi_raw | mi_norm | mi_loss | flag |\n")
    md.append("|---|---:|---:|---:|---:|---|\n")
    for _, row in worst_mi.iterrows():
        md.append(
            f"| {row['feature']} | {row['clip_ratio']:.2%} | "
            f"{row['mi_raw']:.4f} | {row['mi_norm']:.4f} | "
            f"{row['mi_loss']:.2f} | {row['flag']} |\n"
        )

    counts = df["flag"].str.split(";").explode().value_counts()
    md.append("\n### Flag summary\n| flag | count |\n|---|---:|\n")
    for f, n in counts.items():
        md.append(f"| {f} | {n} |\n")

    return "".join(md) + "\n"


def main():
    args = parse_args()
    hp = Hyperparameters.from_args(args)

    if not hp.symbols:
        raise SystemExit("hp.symbols is empty")

    config_name = _config_name_from_argv(hp)
    output_path = os.environ.get("AUTORESEARCH_OUTPUT") or auto_report_path(
        config_name, None, "info_loss_report.md"
    )
    append = os.environ.get("AUTORESEARCH_APPEND", "").lower() in ("1", "true", "yes")

    processor_version = getattr(hp.data, "processor_version", "v1")
    print(
        f"[info_loss] processor={processor_version} "
        f"symbol={hp.symbols[0]} → {output_path}"
    )

    df = analyze(hp)
    section = to_markdown_section(df, hp.symbols[0], processor_version)
    write_report_section(output_path, section, append=append)
    print(f"[info_loss] wrote section to {output_path}")


def _config_name_from_argv(hp: Hyperparameters) -> str:
    for i, arg in enumerate(sys.argv):
        if arg == "--config" and i + 1 < len(sys.argv):
            return os.path.splitext(os.path.basename(sys.argv[i + 1]))[0]
    return getattr(hp.run, "fit_model", "default").lower()


if __name__ == "__main__":
    main()
