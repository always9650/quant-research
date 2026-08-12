#!/usr/bin/env python
"""oracle_tolerance_map 熱力圖：premium(Δ,h) + jitter 容錯 + 可學性讀數。

輸入：reports/premium_dh_grid.tsv（必要）、reports/dh_ce_probe.tsv（可選）。
輸出：reports/oracle_tolerance_map.png（3 panels；fold-median 座標）。

執行：uv run python tools/mcts_oracle/dh_map_plot.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "autoresearch/btcusdt_1min_mcts_oracle/reports"

DELTAS = [1, 5, 15, 60, 240]
HS = [1, 5, 15, 60, 240, 1440, 4320, 10080]


def cell_matrix(df: pd.DataFrame, col: str, agg: str = "median") -> np.ndarray:
    m = np.full((len(DELTAS), len(HS)), np.nan)
    g = df.groupby(["delta", "h"])[col].agg(agg)
    for (d, h), v in g.items():
        if d in DELTAS and h in HS:
            m[DELTAS.index(d), HS.index(h)] = v
    return m


def draw(ax, m, title, fmt="{:.0f}", cmap="viridis", vmin=None, vmax=None,
         lognorm=False):
    import matplotlib.colors as mcolors
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax) if lognorm else None
    im = ax.imshow(m, cmap=cmap, aspect="auto", norm=norm,
                   vmin=None if lognorm else vmin,
                   vmax=None if lognorm else vmax)
    ax.set_xticks(range(len(HS)), [str(h) for h in HS])
    ax.set_yticks(range(len(DELTAS)), [str(d) for d in DELTAS])
    ax.set_xlabel("h（最短持有，bars）")
    ax.set_ylabel("Δ（決策粒度，bars）")
    ax.set_title(title)
    for i in range(len(DELTAS)):
        for j in range(len(HS)):
            if not np.isnan(m[i, j]):
                ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center",
                        fontsize=8, color="white",
                        path_effects=None)
    return im


def main():
    grid = pd.read_csv(OUT_DIR / "premium_dh_grid.tsv", sep="\t")
    f = grid[grid.fold.isin(["F1", "F2", "F3", "F4"])]

    probe_path = OUT_DIR / "dh_exec_probe.tsv"
    has_probe = probe_path.exists()
    ncols = 3 if has_probe else 2
    plt.rcParams["font.family"] = ["Arial Unicode MS", "sans-serif"]
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 4.6))

    m_net = cell_matrix(f, "net_bps_day")
    im = draw(axes[0], m_net, "net premium（bps/day @1×，fold-median）",
              lognorm=True, cmap="viridis")
    fig.colorbar(im, ax=axes[0], shrink=0.85)

    m_j5 = cell_matrix(f, "jit5_retention")
    im = draw(axes[1], m_j5, "jitter j=5 淨保留率（fold-median）",
              fmt="{:.2f}", cmap="RdYlGn", vmin=-0.5, vmax=1.0)
    fig.colorbar(im, ax=axes[1], shrink=0.85)

    if has_probe:
        pr = pd.read_csv(probe_path, sep="\t")
        ok = pr[(pr["status"] == "ok") & (pr["tau"] == 0.6)]
        m_net = cell_matrix(ok, "net_bps_day")
        im = draw(axes[2], m_net,
                  "可學性（經濟裁決）：τ0.6 執行 net bps/day（fold-median）",
                  fmt="{:+.0f}", cmap="RdYlGn", vmin=-120, vmax=120)
        fig.colorbar(im, ax=axes[2], shrink=0.85)

    fig.suptitle("BTC 1MIN 受限 oracle (Δ,h) 容錯地圖 — WF F1–F4", fontsize=13)
    fig.tight_layout()
    out = OUT_DIR / "oracle_tolerance_map.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
