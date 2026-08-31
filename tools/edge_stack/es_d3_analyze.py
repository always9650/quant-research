"""edge_stack D3 — W3new 擴充讀數（spec §7.3）：相關矩陣補齊 / 左尾共現 / 含 W3new 疊加終測 / 頻率。

輸入：es_d1_series_{w1,w2}.tsv、es_d2_series_w4.tsv、es_d3_series_w3new.tsv（皆已對帳）。
數學逐字複用 D1（pair_corr / tail_cooc / ann_sharpe）。

口徑註記（如實）：
  - 相關/左尾：trade-day inner join（D1 W3 同口徑：序列只含有成交日）。
  - 疊加：stack 窗上 W3new 無成交日補 0（經濟正確：無倉=零損益）、W4 非交易日補 0；
    normed 於各自序列自身行事曆計算後 reindex。年化 √365（W1/W2/W3new 皆 7d/wk 曆）。
  - W1∩W3new 重疊 ≈141 天 <180 → spec §1 降級條款，讀數標註低統計力。

輸出：es_d3_corr.tsv / es_d3_tail.tsv / es_d3_stack.tsv / es_d3_freq.tsv。
執行：uv run python tools/edge_stack/es_d3_analyze.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.edge_stack.es_d1_analyze import (  # noqa: E402
    VOL_WIN, ann_sharpe, load, pair_corr, tail_cooc,
)

REP = ROOT / "autoresearch" / "edge_stack" / "reports"


def normed(s: pd.Series) -> pd.Series:
    vol = s.rolling(VOL_WIN, min_periods=10).std().shift(1)
    return (s / vol).replace([np.inf, -np.inf], np.nan)


def main():
    w1, w2 = load("es_d1_series_w1.tsv"), load("es_d1_series_w2.tsv")
    w4 = load("es_d2_series_w4.tsv")
    w3n = load("es_d3_series_w3new.tsv")
    w3b = load("_es_d3_w3b.tsv")

    # ── 1. 相關矩陣補齊 ──
    corr_rows = [
        pair_corr(w3n, w1, "W3new", "W1", "pairwise_max_overlap_LOWPOWER<180d"),
        pair_corr(w3n, w2, "W3new", "W2", "pairwise_max_overlap"),
        pair_corr(w3n, w4, "W3new", "W4(sel)", "pairwise_max_overlap"),
        pair_corr(w3b, w1, "W3b(RDC01)", "W1", "SENSITIVITY_LOWPOWER"),
        pair_corr(w3b, w2, "W3b(RDC01)", "W2", "SENSITIVITY"),
    ]
    cdf = pd.DataFrame(corr_rows)
    cdf.to_csv(REP / "es_d3_corr.tsv", sep="\t", index=False)
    print("[corr]"); print(cdf.to_string(index=False))

    # ── 2. 左尾共現 ──
    tail_rows = [
        tail_cooc(w3n, w1, "W3new", "W1", "pairwise_max_overlap_LOWPOWER<180d"),
        tail_cooc(w3n, w2, "W3new", "W2", "pairwise_max_overlap"),
        tail_cooc(w3n, w4, "W3new", "W4(sel)", "pairwise_max_overlap"),
    ]
    tdf = pd.DataFrame(tail_rows)
    tdf.to_csv(REP / "es_d3_tail.tsv", sep="\t", index=False)
    print("\n[tail]"); print(tdf.to_string(index=False))

    # ── 3. 疊加終測 ──
    n1, n2, n3, n4 = normed(w1), normed(w2), normed(w3n), normed(w4)
    base = pd.concat({"W1": n1, "W2": n2}, axis=1, join="inner").dropna()
    # 三井（D1 原命題）：W1∩W2 窗 ∩ W3new 覆蓋（W3new 迄 2025-05-01 截斷 stack 窗）
    tri_win = base.index[base.index <= w3n.index.max()]
    tri = base.loc[tri_win].assign(W3new=n3.reindex(tri_win).fillna(0.0))
    s_tri = ann_sharpe(tri.mean(axis=1))
    s2_tri = ann_sharpe(base.loc[tri_win].mean(axis=1))
    s_w1_t, s_w2_t = ann_sharpe(tri["W1"]), ann_sharpe(tri["W2"])
    s_w3_own = ann_sharpe(n3.reindex(tri_win).dropna())
    # 四流：再加 W4（非交易日補 0）
    quad = tri.assign(W4=n4.reindex(tri_win).fillna(0.0))
    s_quad = ann_sharpe(quad.mean(axis=1))
    s_w4_own = ann_sharpe(n4.reindex(tri_win).dropna(), bpy=252.0)
    # ρ̄ / N_eff（{W1,W2,W3new} pairwise 各自最大重疊）
    rho12 = float(n1.corr(n2))
    rho13 = float(pd.concat([n1, n3], axis=1, join="inner").dropna().corr().iloc[0, 1])
    rho23 = float(pd.concat([n2, n3], axis=1, join="inner").dropna().corr().iloc[0, 1])
    rho_bar = float(np.mean([rho12, rho13, rho23]))
    n_eff = 3.0 / (1.0 + 2.0 * rho_bar)
    max_single = max(s_w1_t, s_w2_t, s_w3_own)
    rows = [
        {"metric": "tri_stack_window", "value": f"{tri_win[0].date()}→{tri_win[-1].date()} ({len(tri_win)}d)"},
        {"metric": "tri_members", "value": "W1+W2+W3new（D1 原命題補齊；W3new 無成交日補 0）"},
        {"metric": "sharpe_stack3_W1W2W3new", "value": round(s_tri, 3)},
        {"metric": "sharpe_stack2_W1W2_samewin", "value": round(s2_tri, 3)},
        {"metric": "sharpe_W1_normed_samewin", "value": round(s_w1_t, 3)},
        {"metric": "sharpe_W2_normed_samewin", "value": round(s_w2_t, 3)},
        {"metric": "sharpe_W3new_normed_ownDays_samewin", "value": round(s_w3_own, 3)},
        {"metric": "max_single_normed", "value": round(max_single, 3)},
        {"metric": "stack3_gt_max_single", "value": bool(s_tri > max_single)},
        {"metric": "sharpe_stack4_plus_W4", "value": round(s_quad, 3)},
        {"metric": "sharpe_W4_normed_ownCal_samewin_sqrt252", "value": round(s_w4_own, 3)},
        {"metric": "stack4_gt_max_single_inclW4", "value": bool(s_quad > max(max_single, s_w4_own))},
        {"metric": "rho_pairwise(n12,n13,n23)", "value": f"{rho12:+.4f},{rho13:+.4f},{rho23:+.4f}"},
        {"metric": "rho_bar_W1W2W3new", "value": round(rho_bar, 4)},
        {"metric": "n_eff_3wells", "value": round(n_eff, 3)},
        {"metric": "caveat", "value": "tri 窗 ~135d（W1 起點→W3new 終點）低統計力；W3new=已消費 frozen 讀數（L-FT01）edge≈0；W4 帶 selection caveat"},
    ]
    sdf = pd.DataFrame(rows)
    sdf.to_csv(REP / "es_d3_stack.tsv", sep="\t", index=False)
    print("\n[stack]"); print(sdf.to_string(index=False))

    # ── 4. 頻率帳 ──
    wk3 = (w3n.index.max() - w3n.index.min()).days / 7.0
    rows = [
        {"well": "W3new", "metric": "w3new_trades_per_week", "value": 14.83,
         "note": "R-CT01 mk2 非重疊逐筆（build 工具讀數）"},
        {"well": "W3new", "metric": "w3new_trade_days_per_week", "value": round(len(w3n) / wk3, 2),
         "note": "有成交日/週"},
        {"well": "STACK", "metric": "note", "value": np.nan,
         "note": "頻率達標已由 D1/D2 裁決（W1 廣度承擔）；W3new 現行不可部署（L-FT01 edge≈0），不入 stack 頻率帳"},
    ]
    pd.DataFrame(rows).to_csv(REP / "es_d3_freq.tsv", sep="\t", index=False)
    print("\n[freq] written")


if __name__ == "__main__":
    main()
