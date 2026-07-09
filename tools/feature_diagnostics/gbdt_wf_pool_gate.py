"""Gate evaluation for the crypto 1MIN pooled GBDT-WF probe.

Applies the pre-registered criteria of
autoresearch/crypto_1min_gbdt_wf_pool/design.md §8:
  8.1 Δ_BTC vs previous-round half-IQR anchors  (per arm × h)
  8.2 h=1 commonality: per-symbol all-fold composite > per-symbol best_single
  8.3 economic triple gate G1/G2/G3 on the pooled scope
  8.4 L-GW01 era decay: per-symbol Kendall τ vs fold order (h ≤ 60)
plus (c): pooled vs BTC-only best_single ceilings.

Prints markdown tables for reports/pool_001.md.
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from scipy.stats import kendalltau


def per_fold(g):
    """threshold-independent regressor metrics -> one row per fold"""
    return g.drop_duplicates("fold").sort_values("fold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="autoresearch/crypto_1min_gbdt_wf_pool")
    ap.add_argument("--prev-tsv",
                    default="autoresearch/btcusdt_1min_gbdt_wf/"
                            "gbdt_wf_results.tsv")
    args = ap.parse_args()
    pool = pd.read_csv(f"{args.dir}/pool_results.tsv", sep="\t")
    sym = pd.read_csv(f"{args.dir}/persym_results.tsv", sep="\t")
    prev = pd.read_csv(args.prev_tsv, sep="\t")
    # drop possible duplicate rows from interrupted resumes (keep last)
    pool = pool.drop_duplicates(
        ["universe", "scope", "arm", "horizon", "threshold_bps", "fold"],
        keep="last")
    sym = sym.drop_duplicates(
        ["universe", "arm", "horizon", "threshold_bps", "fold", "symbol"],
        keep="last")

    # ---------------- 8.1 Δ_BTC ------------------------------------------
    print("## §8.1 Δ_BTC — pooled 模型在 BTC test 列 vs 前輪 BTC-only\n")
    print("| arm | h | prev med | pooled-on-BTC med | Δ_BTC | 門檻(半IQR) | "
          "判定 | per-fold Δ 符號 |")
    print("|---|---|---|---|---|---|---|---|")
    btc = pool[(pool.universe == "full") & (pool.scope == "btc")]
    for (a, h), g in btc.groupby(["arm", "horizon"]):
        p_new = per_fold(g)["rank_ic"].astype(float).to_numpy()
        gp = prev[(prev.arm == a) & (prev.horizon == h)]
        p_old = per_fold(gp)["rank_ic"].astype(float).to_numpy()
        delta = float(np.median(p_new) - np.median(p_old))
        thr = (np.percentile(p_old, 75) - np.percentile(p_old, 25)) / 2
        verdict = ("Noise" if abs(delta) <= thr
                   else ("改變 ↑" if delta > 0 else "改變 ↓"))
        signs = "".join("+" if d > 0 else "−"
                        for d in (p_new - p_old))
        print(f"| {a} | {h} | {np.median(p_old):+.4f} "
              f"| {np.median(p_new):+.4f} | {delta:+.4f} | {thr:.4f} "
              f"| **{verdict}** | {signs} |")

    # ---------------- 8.2 h=1 commonality ---------------------------------
    print("\n## §8.2 h=1 共性 — per-symbol composite vs 同標的 best_single\n")
    for a in ("A", "C"):
        s1 = sym[(sym.universe == "full") & (sym.arm == a)
                 & (sym.horizon == 1)]
        rows, n_cons = [], 0
        for s, g in s1.groupby("symbol"):
            p = per_fold(g)
            ric = p["rank_ic"].astype(float).to_numpy()
            bs = p["best_single_rank_ic"].astype(float).to_numpy()
            wins = ric > bs
            consistent = bool(wins.all()) and len(wins) > 0
            n_cons += consistent
            rows.append((s, len(wins), int(wins.sum()),
                         "✓" if consistent else "✗",
                         np.median(ric - bs)))
        print(f"### arm {a}（{'主格' if a == 'A' else 'robustness'}）\n")
        print("| symbol | 入折數 | 勝折數 | 跨折一致 | med diff |")
        print("|---|---|---|---|---|")
        for r in rows:
            print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:+.4f} |")
        n = len(rows)
        verdict = ("crypto 1MIN 共性" if n_cons >= 7
                   else ("部分共性" if n_cons >= 4 else "BTC 特異"))
        print(f"\n**{n_cons}/{n} 跨折一致 → {verdict}**（判準 ≥7/9）\n")

    # ---------------- 8.3 triple gate (pooled scope) -----------------------
    print("\n## §8.3 經濟 gate（pooled scope；G1+G2+G3 全過才 GO）\n")
    print("| arm | h | off | med rank_ic | med best_single | diff Q1 | "
          "best net_bps (c) | G1 | G2 | G3 | GO? |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    pl = pool[(pool.universe == "full") & (pool.scope == "pooled")]
    n_go = 0
    for (a, h), g in pl.groupby(["arm", "horizon"]):
        p = per_fold(g)
        ric = p["rank_ic"].astype(float).to_numpy()
        bs = p["best_single_rank_ic"].astype(float).to_numpy()
        diff = ric - bs
        g1 = np.median(ric) > np.median(bs)
        g2 = np.percentile(diff, 25) > 0
        best_net, best_c = -np.inf, None
        for c, gc in g.groupby("threshold_bps"):
            m = float(np.median(gc["net_bps"].astype(float)))
            if m > best_net:
                best_net, best_c = m, c
        g3 = best_net > 0
        go = g1 and g2 and g3
        n_go += go
        off = str(g["off_spec"].iloc[0]).lower() == "true"
        print(f"| {a} | {h} | {'⚠' if off else ''} | {np.median(ric):+.4f} "
              f"| {np.median(bs):.4f} | {np.percentile(diff, 25):+.4f} "
              f"| {best_net:+.2f} (c={best_c}) "
              f"| {'✓' if g1 else '✗'} | {'✓' if g2 else '✗'} "
              f"| {'✓' if g3 else '✗'} | {'**GO**' if go else 'NoGo'} |")
    print(f"\ncells GO: {n_go}/{pl.groupby(['arm', 'horizon']).ngroups}")

    # honest-surprise check: any per-symbol net median > 0?
    warn = []
    for (a, h, s), g in sym[(sym.universe == "full")].groupby(
            ["arm", "horizon", "symbol"]):
        for c, gc in g.groupby("threshold_bps"):
            m = gc["net_bps"].astype(float)
            m = m[np.isfinite(m)]
            if len(m) and float(np.median(m)) > 0:
                warn.append((a, h, s, c, float(np.median(m))))
    if warn:
        print("\n**⚠ per-symbol net_bps median > 0 出現（依 §8.3 停下重驗）**：")
        for w in warn:
            print(f"  arm {w[0]} h{w[1]} {w[2]} c={w[3]} med={w[4]:+.2f}bps")
    else:
        print("\nper-symbol net_bps median > 0：無（符合誠實預期）")

    # ---------------- (c) ceilings ----------------------------------------
    print("\n## (c) 天花板比較 — pooled vs BTC-only best_single\n")
    print("| h | pooled best_single med | BTC-slice best_single med | "
          "前輪 BTC-only med |")
    print("|---|---|---|---|")
    for h in sorted(pl.horizon.unique()):
        bp = per_fold(pl[(pl.arm == "A") & (pl.horizon == h)])
        bb = per_fold(btc[(btc.arm == "A") & (btc.horizon == h)])
        po = per_fold(prev[(prev.arm == "A") & (prev.horizon == h)])
        print(f"| {h} | {np.median(bp['best_single_rank_ic'].astype(float)):.4f} "
              f"| {np.median(bb['best_single_rank_ic'].astype(float)):.4f} "
              f"| {np.median(po['best_single_rank_ic'].astype(float)):.4f} |")

    # ---------------- 8.4 L-GW01 decay -------------------------------------
    print("\n## §8.4 L-GW01 年代衰減 — per-symbol Kendall τ（arm A）\n")
    for uni in ("full", "fix"):
        su = sym[(sym.universe == uni) & (sym.arm == "A")
                 & (sym.horizon <= 60)]
        if not len(su):
            continue
        print(f"### universe = {uni}\n")
        print("| symbol | " + " | ".join(
            f"h{h} τ" for h in sorted(su.horizon.unique())) +
            " | 合格(≥3折) | 多數 h τ<0 |")
        ncols = len(sorted(su.horizon.unique()))
        print("|---|" + "---|" * (ncols + 2))
        n_ok, n_eligible = 0, 0
        for s, g in su.groupby("symbol"):
            taus, cells = [], []
            for h in sorted(su.horizon.unique()):
                p = per_fold(g[g.horizon == h])
                if len(p) < 3:
                    cells.append("–")
                    continue
                t = kendalltau(p["fold"], p["rank_ic"].astype(float))[0]
                taus.append(t)
                cells.append(f"{t:+.2f}")
            eligible = len(taus) > 0
            maj = eligible and (np.sum(np.array(taus) < 0) > len(taus) / 2)
            n_eligible += eligible
            n_ok += bool(maj)
            print(f"| {s} | " + " | ".join(cells) +
                  f" | {'✓' if eligible else '✗'} "
                  f"| {'✓' if maj else ('✗' if eligible else '–')} |")
        if n_eligible:
            frac = n_ok / n_eligible
            verdict = "L-GW01 升級為 crypto 共性" if frac >= 2 / 3 else "未達 2/3"
            print(f"\n**{n_ok}/{n_eligible} 合格標的多數 horizon τ<0 → "
                  f"{verdict}**\n")


if __name__ == "__main__":
    main()
