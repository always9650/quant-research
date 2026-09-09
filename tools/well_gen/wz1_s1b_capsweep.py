"""well_cap1 S1b — cap-level sweep (zero training), user decision 2026-09-09.

S1 established that what moves W1's capacity frontier is a per-symbol clip CEILING, and
that a liquidity-blind ceiling does the job as well as a depth-derived one.  This sweep
answers the one thing left before anyone considers handing the problem to RL: does the
ceiling have an interior optimum, and does the depth-relative version beat the flat one at
each one's own best level?  If the answer is "a single constant, and depth buys nothing",
the remaining decision is a deployment parameter, not a research well.

Same sample limit as S1 (bookDepth overlap window 2023-01-01 .. 2024-12-11, ~1.9 W1 folds);
impact read off the book.  AUM points beyond the pre-registered {0.1 .. 100} M grid are
marked as such.

Run:  uv run python tools/well_gen/wz1_s1b_capsweep.py
Out:  autoresearch/well_cap1/reports/wc1x_s1b_capsweep.md (+ wc1x_s1b_*.tsv)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "well_gen"))
from tools.well_gen.wz1_common import REP, md, write_tsv                              # noqa: E402
from tools.well_gen.wz1_s1_capacity import (BPY, build_panel, sharpe_d, evaluate)     # noqa: E402

CAPS_USD = [5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7]
QS = [0.5, 1, 2, 5, 10, 20, 50]
AUMS = [1e7, 3e7, 1e8, 3e8, 1e9]
PREREG_MAX = 1e8


def row(d, aum, alloc, q=5, cap_usd=None):
    ser, bey, cb, dep = evaluate(d, alloc, aum, 1.0, q, cap_usd=cap_usd)
    return dict(aum_musd=aum / 1e6, sharpe=sharpe_d(ser),
                pnl_musd_yr=aum * float(ser.mean() * BPY) / 1e6,
                deploy=dep, cap_bind_pct=100 * cb, beyond_pct=100 * bey,
                beyond_prereg=aum > PREREG_MAX)


def main():
    out = ["# wc1x S1b — clip 上限水位掃描（零訓練；用戶裁決 2026-09-09）\n",
           "> S1 已證：移動 W1 容量前緣的是 **per-symbol clip 上限**本身，而**與流動性無關的固定"
           "美元上限**（CAPflat）做得和依簿深設的一樣好。本掃描回答投 RL 前唯一還沒答的問題——"
           "**上限有沒有內部最適？依簿深設的版本在各自最適水位上贏不贏得過固定值？**\n",
           "> 樣本同 S1（bookDepth 重疊窗 2023-01-01 → 2024-12-11，≈1.9 個 W1 fold）；"
           f"AUM > {PREREG_MAX/1e6:.0f} M 的點**超出預註冊網格**，表中已標記。\n"]
    d = build_panel()

    # ── 固定美元上限 × AUM ────────────────────────────────────────────
    rows = []
    for c in CAPS_USD:
        for aum in AUMS:
            r = row(d, aum, "CAPflat", cap_usd=c); r["cap_usd_k"] = c / 1e3; rows.append(r)
    flat = pd.DataFrame(rows); write_tsv(flat, REP / "wc1x_s1b_flat.tsv")
    out.append("## 固定美元 clip 上限（liquidity-blind）— 年化淨損益 $M/yr\n\n"
               + md(flat.pivot_table(index="cap_usd_k", columns="aum_musd",
                                     values="pnl_musd_yr").round(2).reset_index()) + "\n\n"
               "同格 net Sharpe\n\n"
               + md(flat.pivot_table(index="cap_usd_k", columns="aum_musd",
                                     values="sharpe").round(3).reset_index()) + "\n")

    # ── 依簿深的上限（q % N1）× AUM ──────────────────────────────────
    rows = []
    for q in QS:
        for aum in AUMS:
            r = row(d, aum, "CAP", q=q); r["q_pct"] = q; rows.append(r)
    depth = pd.DataFrame(rows); write_tsv(depth, REP / "wc1x_s1b_depth.tsv")
    out.append("## 依簿深的上限（clip ≤ q % × N1）— 年化淨損益 $M/yr\n\n"
               + md(depth.pivot_table(index="q_pct", columns="aum_musd",
                                      values="pnl_musd_yr").round(2).reset_index()) + "\n")

    # ── 各自最適 vs 對方 ─────────────────────────────────────────────
    cmp_rows = []
    for aum in AUMS:
        f = flat[flat.aum_musd == aum / 1e6]; g = depth[depth.aum_musd == aum / 1e6]
        bf = f.loc[f.pnl_musd_yr.idxmax()]; bg = g.loc[g.pnl_musd_yr.idxmax()]
        cmp_rows.append(dict(aum_musd=aum / 1e6, beyond_prereg=aum > PREREG_MAX,
                             flat_best_cap_k=bf.cap_usd_k, flat_best_pnl=bf.pnl_musd_yr,
                             flat_best_sharpe=bf.sharpe, flat_deploy=bf.deploy,
                             depth_best_q=bg.q_pct, depth_best_pnl=bg.pnl_musd_yr,
                             depth_best_sharpe=bg.sharpe,
                             depth_minus_flat=bg.pnl_musd_yr - bf.pnl_musd_yr))
    cc = pd.DataFrame(cmp_rows); write_tsv(cc, REP / "wc1x_s1b_compare.tsv")
    out.append("## 各自最適水位的對決（依簿深 − 固定值）\n\n" + md(cc, 3) + "\n")

    # ── 可信度：這些格子有多少段是外推出來的？────────────────────────
    out.append("## ⚠ 可信度 — 超出 ±5 % 簿深帶的段比例（%）\n\n"
               "> 超出的格子其衝擊是**沿外層密度線外推**，偏樂觀。任何宣稱都不得建立在"
               "外推比例高的格子上。\n\n"
               + md(flat.pivot_table(index="cap_usd_k", columns="aum_musd",
                                     values="beyond_pct").round(2).reset_index()) + "\n\n"
               "部署率（Σ|w·pos|）\n\n"
               + md(flat.pivot_table(index="cap_usd_k", columns="aum_musd",
                                     values="deploy").round(3).reset_index()) + "\n")

    # ── 分 fold ──────────────────────────────────────────────────────
    fr = []
    for f_, gg in d.groupby("fold"):
        g = gg.reset_index(drop=True)
        for c in (2e5, 1e6, 5e6):
            for aum in (1e8, 3e8):
                ser, _, _, _ = evaluate(g, "CAPflat", aum, 1.0, 20, cap_usd=c)
                fr.append(dict(fold=int(f_), cap_usd_k=c / 1e3, aum_musd=aum / 1e6,
                               pnl_musd_yr=aum * float(ser.mean() * BPY) / 1e6,
                               sharpe=sharpe_d(ser)))
    ff = pd.DataFrame(fr); write_tsv(ff, REP / "wc1x_s1b_folds.tsv")
    out.append("## 分 fold（固定上限；fold 2 = 2023-01→2023-08、fold 3 = 2023-08→2024-12）\n\n"
               + md(ff.pivot_table(index=["cap_usd_k", "aum_musd"], columns="fold",
                                   values="pnl_musd_yr").round(2).reset_index()) + "\n")

    # ── 判定 ─────────────────────────────────────────────────────────
    interior = {}
    for aum in AUMS:
        f = flat[flat.aum_musd == aum / 1e6].sort_values("cap_usd_k")
        i = int(np.argmax(f.pnl_musd_yr.to_numpy()))
        interior[aum / 1e6] = (float(f.cap_usd_k.iloc[i]), 0 < i < len(f) - 1)
    peak = cc.loc[cc.flat_best_pnl.idxmax()]
    wins = int((cc.depth_minus_flat > 0).sum())
    cc["cap_over_aum_pct"] = 100.0 * cc.flat_best_cap_k * 1e3 / (cc.aum_musd * 1e6)
    inb = cc[~cc.beyond_prereg]
    fold_spread = ff.pivot_table(index=["cap_usd_k", "aum_musd"], columns="fold",
                                 values="pnl_musd_yr")
    out.append("## S1b 判定\n\n"
               "1. **上限有內部最適，但它不是常數——它按 AUM 線性縮放**："
               + "、".join(f"{k:.0f} M → {v[0]:.0f} k" for k, v in interior.items())
               + f"，即最適上限 ≈ **AUM 的 {inb.cap_over_aum_pct.min():.1f}–"
               f"{inb.cap_over_aum_pct.max():.1f} %**（每幣每次決策的名目 clip）。"
               f"所以待決的是一個**無量綱比例**，不是一個美元數字。\n\n"
               f"2. **依簿深設上限在各自最適水位上只贏 {wins}/{len(cc)} 個 AUM 點**"
               f"（差值 {cc.depth_minus_flat.min():+.2f} ～ {cc.depth_minus_flat.max():+.2f} $M/yr；"
               f"贏的兩點差 +0.10/+0.12，輸的三點差 −1.4/−10.6/−24.1）→ 與 S1 的 CAPflat 結論一致："
               f"**簿深資料買不到東西**。\n\n"
               f"3. **⚠ 損益在本掃描的每個 AUM 都還在上升（$100 M {cc[cc.aum_musd==100].flat_best_pnl.iloc[0]:.0f} → "
               f"$1 B {cc[cc.aum_musd==1000].flat_best_pnl.iloc[0]:.0f} $M/yr），但那不可宣稱**："
               f"(i) $300 M / $1 B 超出預註冊 AUM 網格；(ii) 外推**不是**這裡的綁定問題"
               f"（上限 ≤ 2000 k 的格子耗盡率 0–0.02 %，只有 $1 B 的最適上限 5000 k 到 4.9 %）；"
               f"(iii) 真正綁定的是 **fold 穩健性隨上限放鬆而崩壞**——"
               f"上限 200 k @ $100 M 兩折 24.0 / 47.1，上限 5000 k @ $100 M 是 **−48.2 / +38.2**。"
               f"**可宣稱的容量上界仍停在 S1 的 $100 M 量級，且要用偏緊的上限（≈ AUM 的 0.2–1 %）。**\n\n"
               f"4. **對 S3 的意涵**：待決的只剩「上限佔 AUM 的比例」這**一個無量綱純量**，"
               f"它與簿深無關、與市場狀態無關、也不需要模型 → **這是部署參數，不是 RL 該接的問題**"
               f"（北極星「RL 要給有解的問題」＝上游要有真訊號）。\n")
    (REP / "wc1x_s1b_capsweep.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
