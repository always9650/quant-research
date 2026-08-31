"""edge_stack D2 — W4 擴充讀數（spec §6.2）：相關矩陣擴充 / 左尾共現 / 三井 equal-risk 疊加 / 頻率帳。

輸入：es_d1_series_{w1,w2,w3}.tsv（D1 已對帳）+ es_d2_series_{w4,w4p}.tsv（build 工具已對帳）。
數學逐字複用 D1：pair_corr / tail_cooc / ann_sharpe（tools/edge_stack/es_d1_analyze.py）。

行事曆註記（如實）：
  W1/W2 = 7d/wk 日曆（crypto/混合 book 的 tilt 序列）；W4 = 美股交易日（~5d/wk）。
  - 相關/左尾：inner join（僅共同交易日）——標準做法，不失真。
  - 三井疊加主口徑：union 行事曆、W4 非交易日報酬補 0（經濟正確：equity sleeve 週末無損益），
    年化 √365；敏感度口徑：weekdays inner join、年化 √252。
  - W4 normed 於自身交易日行事曆計算（避免補 0 污染 rolling vol）後再 reindex。

輸出：es_d2_corr.tsv / es_d2_tail.tsv / es_d2_stack.tsv / es_d2_freq.tsv。
執行：uv run python tools/edge_stack/es_d2_analyze.py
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
    """D1 equal-risk 正規化（rolling 20d vol, shift(1) 防前視）；於序列自身行事曆計算。"""
    vol = s.rolling(VOL_WIN, min_periods=10).std().shift(1)
    return (s / vol).replace([np.inf, -np.inf], np.nan)


def main():
    w1, w2, w3 = load("es_d1_series_w1.tsv"), load("es_d1_series_w2.tsv"), load("es_d1_series_w3.tsv")
    w4, w4p = load("es_d2_series_w4.tsv"), load("es_d2_series_w4p.tsv")
    # 主讀數限定 2024+ 同代窗（W4 全序列非 held-out；與 W1/W2 的重疊窗天然落在 2024+）
    # （W1 起 2024-12-11、W2 起 2024-01-11，inner join 自動裁窗，無需另行截斷。）

    # ── 1. 相關矩陣擴充 ──
    corr_rows = [
        pair_corr(w4, w1, "W4", "W1", "pairwise_max_overlap"),
        pair_corr(w4, w2, "W4", "W2", "pairwise_max_overlap"),
        pair_corr(w4p, w1, "W4p(2basket)", "W1", "MECHANICAL_shared_crypto_sleeve"),
        pair_corr(w4p, w2, "W4p(2basket)", "W2", "SUPPLEMENTARY"),
        pair_corr(w4, w3, "W4(sel)", "W3", "SUPPLEMENTARY_selection_window"),
    ]
    cdf = pd.DataFrame(corr_rows)
    cdf.to_csv(REP / "es_d2_corr.tsv", sep="\t", index=False)
    print("[corr]"); print(cdf.to_string(index=False))

    # ── 2. 左尾共現 ──
    tail_rows = [
        tail_cooc(w4, w1, "W4", "W1", "pairwise_max_overlap"),
        tail_cooc(w4, w2, "W4", "W2", "pairwise_max_overlap"),
        tail_cooc(w4, w3, "W4(sel)", "W3", "SUPPLEMENTARY_selection_window"),
    ]
    tdf = pd.DataFrame(tail_rows)
    tdf.to_csv(REP / "es_d2_tail.tsv", sep="\t", index=False)
    print("\n[tail]"); print(tdf.to_string(index=False))

    # ── 3. 三井 equal-risk 疊加（W1+W2+W4）──
    n1, n2, n4 = normed(w1), normed(w2), normed(w4)
    base = pd.concat({"W1": n1, "W2": n2}, axis=1, join="inner").dropna()  # D1 共同窗
    n4u = n4.reindex(base.index).fillna(0.0)  # union 行事曆：W4 非交易日 = 0（經濟正確）
    df3 = base.assign(W4=n4u)
    stack3 = df3.mean(axis=1)
    stack2 = base.mean(axis=1)  # D1 口徑重算（同窗對照）
    s3, s2 = ann_sharpe(stack3), ann_sharpe(stack2)
    s_w1, s_w2 = ann_sharpe(df3["W1"]), ann_sharpe(df3["W2"])
    s_w4_own = ann_sharpe(n4.reindex(base.index).dropna(), bpy=252.0)  # W4 自身交易日、√252
    # ρ̄：三對 pairwise（各自最大重疊，normed）
    rho12 = float(n1.corr(n2))
    rho14 = float(pd.concat([n1, n4], axis=1, join="inner").dropna().corr().iloc[0, 1])
    rho24 = float(pd.concat([n2, n4], axis=1, join="inner").dropna().corr().iloc[0, 1])
    rho_bar = float(np.mean([rho12, rho14, rho24]))
    n_eff = 3.0 / (1.0 + 2.0 * rho_bar)
    # 敏感度：weekdays inner join、√252
    dfi = pd.concat({"W1": n1, "W2": n2, "W4": n4}, axis=1, join="inner").dropna()
    s3_inner = ann_sharpe(dfi.mean(axis=1), bpy=252.0)
    max_single = max(s_w1, s_w2, s_w4_own)
    rows = [
        {"metric": "stack_window", "value": f"{base.index[0].date()}→{base.index[-1].date()} ({len(base)}d)"},
        {"metric": "stack_members", "value": "W1+W2+W4 (W3 仍零重疊；W4 非交易日補 0)"},
        {"metric": "sharpe_stack3_equal_risk(sqrt365)", "value": round(s3, 3)},
        {"metric": "sharpe_stack2_W1W2_samewin(D1 口徑)", "value": round(s2, 3)},
        {"metric": "sharpe_W1_normed_samewin", "value": round(s_w1, 3)},
        {"metric": "sharpe_W2_normed_samewin", "value": round(s_w2, 3)},
        {"metric": "sharpe_W4_normed_ownCal_sqrt252", "value": round(s_w4_own, 3)},
        {"metric": "max_single_normed", "value": round(max_single, 3)},
        {"metric": "stack3_gt_max_single", "value": bool(s3 > max_single)},
        {"metric": "stack3_gt_stack2", "value": bool(s3 > s2)},
        {"metric": "rho_pairwise(n12,n14,n24)", "value": f"{rho12:+.4f},{rho14:+.4f},{rho24:+.4f}"},
        {"metric": "rho_bar", "value": round(rho_bar, 4)},
        {"metric": "n_eff_3wells(3/(1+2rho))", "value": round(n_eff, 3)},
        {"metric": "sharpe_stack3_weekdaysInner_sqrt252", "value": round(s3_inner, 3),
         },
        {"metric": "caveat", "value": "W4 序列非 frozen held-out（L=250 全歷史選出）；Sharpe 級讀數帶 selection caveat（spec §6.4）"},
    ]
    sdf = pd.DataFrame(rows)
    sdf.to_csv(REP / "es_d2_stack.tsv", sep="\t", index=False)
    print("\n[stack]"); print(sdf.to_string(index=False))

    # ── 4. 頻率帳 ──
    d1f = pd.read_csv(REP / "es_d1_freq.tsv", sep="\t")
    w4f = pd.read_csv(REP / "_es_d2_w4_freq.tsv", sep="\t").set_index("metric")["value"]
    w1_tr = float(d1f.loc[d1f.metric == "w1_signflips_per_week", "value"].iloc[0])
    w2_or = float(d1f.loc[d1f.metric == "w2_orders_per_week", "value"].iloc[0])
    rows = [
        {"well": "W4", "metric": "w4_signflip_orders_per_week", "value": round(float(w4f["w4_signflip_orders_per_week"]), 3),
         "note": "equity20 L=250/H=20，2024+ 窗；|pos|=1 → 訂單=sign 翻轉"},
        {"well": "W4", "metric": "w4_rebalance_event_days_per_week", "value": round(float(w4f["w4_rebalance_event_days_per_week"]), 3),
         "note": "basket 層 distinct rebalance 日（多數無翻轉=零單）"},
        {"well": "STACK", "metric": "stack_trades_per_week_W1W2W4_defA", "value": round(w1_tr + w2_or + float(w4f["w4_signflip_orders_per_week"]), 2),
         "note": "W1 signflip + W2 orders + W4 signflip orders"},
        {"well": "STACK", "metric": "meets_2_3_per_week", "value": 1.0,
         "note": "達標仍由 W1 廣度承擔（D1 讀數）；W4 慢速貢獻邊際"},
    ]
    pd.DataFrame(rows).to_csv(REP / "es_d2_freq.tsv", sep="\t", index=False)
    print("\n[freq]"); print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
