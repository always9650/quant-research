"""Targeted IC/MI probe for the V4 NEW feature families only.

The standard `run_all.py` recomputes the slow legacy groups (Hurst/Skew/Kurt
rolling.apply) on 4M bars × 3 splits and is pathologically slow due to wide
DataFrame fragmentation. The V4 new families (SignedStructure / Ehlers /
Spectral / Wavelet) are self-contained (need only OHLC) and vectorized, so we
evaluate them directly — the V2/V3 baseline IC numbers are already on record in
feature_diag_report_v2/v3.md, so this probe answers the only open question:

    Do the new signed + frequency-domain families carry incremental IC/MI?

Features are normalized exactly as the V4 processor does (rolling z-score over
max(window_sizes) + clip_strategy) so numbers are comparable to the baselines.

Run:
  uv run --active python tools/feature_diagnostics/v4_new_family_ic.py \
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
from modules.load_data import (  # noqa: E402
    DataLoader,
    split_df_by_date,
    split_df_by_rate,
)
from modules.processors.core.ehlers_features import EhlersFeatures  # noqa: E402
from modules.processors.core.signed_structure_features import (  # noqa: E402
    SignedStructureFeatures,
)
from modules.processors.core.spectral_features import SpectralFeatures  # noqa: E402
from modules.processors.core.wavelet_features import WaveletFeatures  # noqa: E402
from modules.processors.realtime_dataprocessor_v4 import (  # noqa: E402
    RealTimeDataProcessorV4,
)
from tools.feature_diagnostics._lib import (  # noqa: E402
    compute_log_returns,
    mutual_information,
    spearman_ic,
)

HORIZONS = [1, 5, 30, 60, 240]
GROUPS = [
    ("SignedStructure", SignedStructureFeatures()),
    ("Ehlers", EhlersFeatures()),
    ("Spectral", SpectralFeatures()),
    ("Wavelet", WaveletFeatures()),
]


def _build_new_features(df: pd.DataFrame, hp: Hyperparameters) -> tuple[pd.DataFrame, dict]:
    """Compute the 4 new groups + V4 normalization. Returns (features_df, group_map)."""
    work = df.copy()
    for c in ("Open", "High", "Low", "Close", "Volume"):
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")

    group_map: dict[str, str] = {}
    feat_cols: list[str] = []
    for gname, group in GROUPS:
        work = group.compute(work, hp)
        for col in group.get_feature_definitions(hp):
            if col in work.columns:
                feat_cols.append(col)
                group_map[col] = gname

    # Normalize exactly like V4 (rolling z-score over max(window_sizes) + clip).
    method = getattr(hp.data, "normalize_method", "zscore")
    clip_strategy = getattr(hp.data, "clip_strategy", "hard")
    rank_window = getattr(hp.data, "long_window_rank", 5000)
    zwin = max(hp.window_sizes) if hp.window_sizes else 20
    norm = {}
    for col in feat_cols:
        s = RealTimeDataProcessorV4._normalize_one(work[col], method, zwin, rank_window)
        norm[col] = RealTimeDataProcessorV4._apply_clip(s, clip_strategy)
    out = pd.DataFrame(norm, index=work.index)
    out["Close"] = work["Close"].values
    return out, group_map


def _ic_table(splits: dict[str, pd.DataFrame], group_map: dict) -> pd.DataFrame:
    rows = []
    targets = {
        name: {h: compute_log_returns(df["Close"], h) for h in HORIZONS}
        for name, df in splits.items()
    }
    feat_cols = [c for c in splits["Test"].columns if c != "Close"]
    for col in feat_cols:
        for h in HORIZONS:
            rec = {"feature": col, "group": group_map.get(col, "?"), "horizon": h}
            for split_name in ("Train", "Validation", "Test"):
                rec[f"ic_{split_name[:2].lower()}"] = spearman_ic(
                    splits[split_name][col], targets[split_name][h]
                )
            # MI on test split (histogram, |signal| proxy)
            tdf = pd.concat([splits["Test"][col], targets["Test"][h]], axis=1).dropna()
            rec["mi_test"] = (
                mutual_information(tdf.iloc[:, 0].values, tdf.iloc[:, 1].values)
                if len(tdf) > 30
                else 0.0
            )
            rows.append(rec)
    return pd.DataFrame(rows)


def _flag(ic_test: float) -> str:
    a = abs(ic_test)
    if a >= 0.03:
        return "strong_test"
    if a < 0.005:
        return "no_power"
    return "ok"


def main() -> int:
    args = parse_args()
    hp = Hyperparameters.from_args(args)
    symbol = hp.symbols[0]
    print(f"[v4_new_family_ic] symbol={symbol} horizons={HORIZONS}")

    loader = DataLoader(hp)
    raw_df = None
    for df, sym in loader.load_stocks([symbol], force_raw=True):
        if sym == symbol and not df.empty:
            raw_df = df
            break
    if raw_df is None:
        raise SystemExit("no raw data")
    print(f"[v4_new_family_ic] raw rows={len(raw_df)}")

    train_part = split_df_by_date(raw_df, end=hp.train_end_date, column_name="Date")
    train_df, valid_df = split_df_by_rate(train_part, hp.train_valid_split_rate)
    test_df = split_df_by_date(raw_df, start=hp.test_start_date, column_name="Date")

    splits_proc = {}
    gmap = {}
    for name, d in (("Train", train_df), ("Validation", valid_df), ("Test", test_df)):
        print(f"[v4_new_family_ic] processing {name} ({len(d)} rows)...", flush=True)
        feats, gmap = _build_new_features(d, hp)
        splits_proc[name] = feats

    ic = _ic_table(splits_proc, gmap)
    ic["abs_test"] = ic["ic_te"].abs()
    ic["flag"] = ic["ic_te"].apply(_flag)

    out_path = os.environ.get(
        "V4_IC_OUTPUT",
        os.path.join(
            PROJECT_ROOT,
            "autoresearch/feature_diag/btcusdt_1min/v4_new_family_ic.tsv",
        ),
    )
    ic.to_csv(out_path, sep="\t", index=False, float_format="%.4f")
    print(f"\n[v4_new_family_ic] wrote {out_path}")

    h30 = ic[ic["horizon"] == 30].sort_values("abs_test", ascending=False)
    print("\n=== V4 new families — |Test IC| @ h=30 (descending) ===")
    print(h30[["feature", "group", "ic_tr", "ic_va", "ic_te", "mi_test", "flag"]].to_string(index=False))

    best = ic.sort_values("abs_test", ascending=False).head(12)
    print("\n=== Top 12 (feature × horizon) by |Test IC| across all horizons ===")
    print(best[["feature", "group", "horizon", "ic_tr", "ic_va", "ic_te", "mi_test", "flag"]].to_string(index=False))

    print("\n=== flag summary @ h=30 ===")
    print(h30["flag"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
