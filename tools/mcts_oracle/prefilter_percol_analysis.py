"""Per-column filter-effect analysis for the prefilter walk-forward study.

Reads prefilter_walkforward_percol.tsv (long format) and answers the core
question directly: for every feature COLUMN, how much does each causal filter
change its oracle-MI and forward-IC versus no filter, under K-fold OOS?

Outputs per TF:
  * the no-filter (none) baseline MI/IC per column,
  * for the best-MI filter and best-IC filter, the per-column delta vs none,
  * counts of columns improved / degraded,
  * the largest single-column gains and losses,
and writes a tidy wide TSV (column × filter delta) for inspection.

Run: uv run python tools/mcts_oracle/prefilter_percol_analysis.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pandas as pd

CAMPAIGN = Path(_PROJECT_ROOT) / "autoresearch" / "btcusdt_1min_prefilter_ic"
PERCOL = CAMPAIGN / "prefilter_walkforward_percol.tsv"
OUT_MD = CAMPAIGN / "reports" / "percol_filter_effect.md"
EPS = 1e-9


def main():
    df = pd.read_csv(PERCOL, sep="\t")
    md = ["# Per-Column Filter Effect — walk-forward OOS (K-fold, mean across folds)\n",
          f"_source: {PERCOL.name}; proc_version(s): "
          f"{sorted(df['proc_version'].unique())}_\n",
          "\nFor each feature column: oracle-MI and |forward-IC| with no filter (`none`) "
          "vs with each causal filter. Δ = filter − none. Positive Δ = the filter "
          "raised that column's signal.\n"]

    tf_order = ["1min", "15min", "1h", "6h", "1D"]
    tfs = [t for t in tf_order if t in df["tf"].unique()] + \
          [t for t in df["tf"].unique() if t not in tf_order]

    for tf in tfs:
        sub = df[df["tf"] == tf]
        base = sub[sub["method"] == "none"].set_index("feature")
        if base.empty:
            continue
        filt = sub[sub["method"] != "none"]
        md.append(f"\n## {tf}\n")
        md.append(f"baseline `none`: max-MI column = **{base['mi_mean'].idxmax()}** "
                  f"({base['mi_mean'].max():.4f}); max-|IC| column = "
                  f"**{base['ic_mean'].idxmax()}** ({base['ic_mean'].max():.4f}); "
                  f"{len(base)} feature columns.\n")

        # per (filter,feature) delta vs none
        merged = filt.merge(
            base[["mi_mean", "ic_mean"]].rename(
                columns={"mi_mean": "mi_none", "ic_mean": "ic_none"}),
            left_on="feature", right_index=True, how="left")
        merged["d_mi"] = merged["mi_mean"] - merged["mi_none"]
        merged["d_ic"] = merged["ic_mean"] - merged["ic_none"]

        # aggregate per filter label: how many columns improved, mean delta, best gain
        by_filter = merged.groupby("label").agg(
            n_cols=("feature", "count"),
            mi_up=("d_mi", lambda s: int((s > 0.002).sum())),
            mi_dn=("d_mi", lambda s: int((s < -0.002).sum())),
            mean_d_mi=("d_mi", "mean"),
            max_d_mi=("d_mi", "max"),
            ic_up=("d_ic", lambda s: int((s > 0.005).sum())),
            mean_d_ic=("d_ic", "mean"),
        ).sort_values("mean_d_mi", ascending=False)

        md.append("\n### Filter-level summary (cols with Δ MI>+0.002 / <−0.002; mean Δ)\n")
        md.append("| filter | n_cols | MI↑ | MI↓ | mean ΔMI | max ΔMI | IC↑ | mean ΔIC |\n")
        md.append("|---|--:|--:|--:|--:|--:|--:|--:|\n")
        for lbl, r in by_filter.head(12).iterrows():
            md.append(f"| {lbl} | {int(r.n_cols)} | {int(r.mi_up)} | {int(r.mi_dn)} | "
                      f"{r.mean_d_mi:+.4f} | {r.max_d_mi:+.4f} | {int(r.ic_up)} | "
                      f"{r.mean_d_ic:+.4f} |\n")

        # largest single-column MI gains / losses across all filters
        top_gain = merged.nlargest(8, "d_mi")[["feature", "label", "mi_none", "mi_mean", "d_mi"]]
        top_loss = merged.nsmallest(8, "d_mi")[["feature", "label", "mi_none", "mi_mean", "d_mi"]]
        md.append("\n### Largest per-column MI gains (any filter)\n")
        md.append("| feature | filter | MI none | MI filt | Δ |\n|---|---|--:|--:|--:|\n")
        for _, r in top_gain.iterrows():
            md.append(f"| {r.feature} | {r.label} | {r.mi_none:.4f} | {r.mi_mean:.4f} | {r.d_mi:+.4f} |\n")
        md.append("\n### Largest per-column MI losses (any filter)\n")
        md.append("| feature | filter | MI none | MI filt | Δ |\n|---|---|--:|--:|--:|\n")
        for _, r in top_loss.iterrows():
            md.append(f"| {r.feature} | {r.label} | {r.mi_none:.4f} | {r.mi_mean:.4f} | {r.d_mi:+.4f} |\n")

        # net verdict
        net = merged["d_mi"]
        md.append(f"\n**Net over all {len(merged)} (filter×column) pairs**: "
                  f"mean ΔMI = {net.mean():+.4f}; "
                  f"{int((net>0.002).sum())} improved / {int((net<-0.002).sum())} degraded / "
                  f"{int((net.abs()<=0.002).sum())} unchanged. "
                  f"No-filter max-MI column ({base['mi_mean'].idxmax()}, {base['mi_mean'].max():.4f}) "
                  f"{'remains the global best' if base['mi_mean'].max() >= merged['mi_mean'].max() else 'is beaten by '+merged.loc[merged.mi_mean.idxmax(),'feature']+' under '+merged.loc[merged.mi_mean.idxmax(),'label']+' ('+format(merged['mi_mean'].max(),'.4f')+')'}.\n")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("".join(md), encoding="utf-8")
    print("".join(md))
    print(f"\nWritten: {OUT_MD}")


if __name__ == "__main__":
    main()
