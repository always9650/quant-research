"""Aggregate probe run folders (reports/p1_*/rows.tsv, p2_*) into markdown tables for the P1/P2 reports."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_panel import ROOT
REP = ROOT / "autoresearch" / "xasset_daily_attention" / "reports"

def load(tag):
    p = REP / tag / "rows.tsv"
    return pd.read_csv(p, sep="\t") if p.exists() else None

def table(df, labels=None, arms=None, aplus_ref=None):
    d = df if labels is None else df[df.label.isin(labels)]
    if arms: d = d[d.arm.isin(arms)]
    g = d.groupby(["arm", "label"])
    out = g.agg(mi_med=("mi_lb", "median"), null95_med=("null_p95", "median"),
                folds_pass=("mi_lb", lambda s: int(((s > 0.002) & (s.values > d.loc[s.index, "null_p95"].values)).sum())),
                n_folds=("mi_lb", "size"), gS_med=("gross_sharpe", "median"), nS_med=("net_sharpe", "median")).reset_index()
    if aplus_ref is not None:
        ref = aplus_ref.groupby("label").mi_lb.median()
        out["Δ_vs_Aplus"] = out.apply(lambda r: r.mi_med - ref.get(r.label, np.nan), axis=1)
    return out

def md(df, cols=None):
    df = df if cols is None else df[cols]
    fmt = lambda v: f"{v:+.4f}" if isinstance(v, float) and abs(v) < 10 else (f"{v:.2f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows(): lines.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(lines)

if __name__ == "__main__":
    for tag in sys.argv[1:]:
        df = load(tag); print(f"\n### {tag}\n"); print(md(table(df)))
