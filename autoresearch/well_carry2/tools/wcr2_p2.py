"""well_carry2 P2 — stress overlay, independence, concentration, K1 re-applied, frozen-prediction scoring.

Also draws the three standard figures (cumulative vs null band, per-year bars, verdict diagnostic).

Writes reports/wcr2_p2_verdict.{md,tsv}, reports/wcr2_fig_*.png, and the T0 record
wcr2_results.tsv in the CAMPAIGN ROOT (not under reports/).
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from wcr2_common import (H_REF, K_MAIN, KS, MAKER, NULL_DRAWS, NULL_SEED, REP, SPOT_FEE, breakeven_haircut,  # noqa: E402
                         build_panel, concentration, corr_with, daily_basket, md, metrics, pnl_panel,
                         select_abs, select_xsec, sharpe, stress_daily, tail_cooc, w1_series, year_share)
from tools.well_gen import rl1_plotlib as P  # noqa: E402

TAU_CTRL = 1.5e-4
REPO = Path(__file__).resolve().parents[3]
CARD_FAIL_SHARPE = 1.0        # HH-100 card section 5, "不成立" branch: stressed Sharpe < 1.0

#: P1's 200-draw null is the record of the scalability claim. The `NULL_k*` rows this module adds are a
#: 40-draw median read that exists only to place the markers on the diagnostic figure; quoting those in
#: prose is how the published multiples drifted away from the file they cited (HH-146 M-2).
SCALING_TSV = REP / "wcr2_p1_scaling.tsv"


def git_hash(relpath: str) -> str:
    """Short hash of the last commit that touched `relpath`."""
    return subprocess.run(["git", "log", "-1", "--format=%h", "--", relpath],
                          capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()


def arm(panel, hold, spot_fee=SPOT_FEE, perp_fee=MAKER):
    parts = pnl_panel(panel, hold, spot_fee, perp_fee)
    bask = daily_basket(parts, panel["live"])
    return parts, bask


def full_read(panel, name, parts, bask, w1, w1v2) -> dict:
    st = stress_daily(bask, parts, panel, panel["live"])
    m = metrics(bask)
    top_share, top_sym, _ = concentration(parts)
    return dict(
        arm=name, **{k: m[k] for k in ("sharpe", "ann_pct", "fund_ann_pct", "basis_ann_pct", "cost_ann_pct",
                                       "mdd_pct", "inpos", "years_pos", "n_years", "yearly")},
        sharpe_stressed=sharpe(st.pnl_stressed), ann_stressed_pct=float(st.pnl_stressed.mean() * 365 * 100),
        mdd_stressed_pct=float((st.pnl_stressed.cumsum() - st.pnl_stressed.cumsum().cummax()).min() * 100),
        shock_total_bps=float(st.shock.sum() * 1e4), shock_days=int((st.shock != 0).sum()),
        corr_w1=corr_with(bask.pnl, w1), corr_w1v2=corr_with(bask.pnl, w1v2),
        tail_cooc_w1v2=tail_cooc(bask.pnl, w1v2, bask.inpos),
        share_2021=year_share(parts), top_sym=top_sym, top_sym_share=top_share,
        h_star_notional=breakeven_haircut(m["ann_pct"], m["inpos"])[0],
        h_star_capital=breakeven_haircut(m["ann_pct"], m["inpos"])[1])


def null_curves(panel, k: int):
    rng = np.random.default_rng(NULL_SEED)
    curves, ann = [], []
    for _ in range(NULL_DRAWS):
        _, b = arm(panel, select_xsec(panel, k, rng=rng))
        curves.append(b.pnl.cumsum()); ann.append(b.pnl.mean() * 365 * 100)
    C = pd.concat(curves, axis=1)
    return C, np.asarray(ann)


def figures(panel, x0b, x3b, nullC, null_ann, D):
    idx = x3b.index
    lo = nullC.quantile(0.05, axis=1).reindex(idx).ffill()
    hi = nullC.quantile(0.95, axis=1).reindex(idx).ffill()
    mid = nullC.quantile(0.50, axis=1).reindex(idx).ffill()

    f, ax = P.fig(1, w=10.5, h=5.2)
    a = ax[0]
    a.fill_between(idx, lo * 100, hi * 100, color=P.PAL[0], alpha=0.16, lw=0, label="random-3 null 5–95%")
    a.plot(idx, mid * 100, color=P.PAL[0], lw=1.3, ls="--", label="random-3 null 中位")
    a.plot(idx, x3b.pnl.cumsum() * 100, color=P.PAL[1], lw=2.0, label="X1_3 橫斷面 top-3")
    a.plot(idx, x0b.pnl.cumsum().reindex(idx).ffill() * 100, color=P.PAL[2], lw=2.0,
           label="X0 parent 絕對門檻 τ=1.5")
    P.title(a, "累積淨值（÷9 名目基底，%）— top-3 穩定貼在隨機抽籤帶的上緣，parent 的擇時腿在另一個量級")
    a.set_ylabel("累積 %", fontsize=9.5, color=P.INK2)
    a.legend(frameon=False, fontsize=9, loc="upper left")
    P.save(f, REP / "wcr2_fig_cum_vs_null.png")

    yrs = sorted(set(x3b.index.year))
    def yr_ann(b):
        s = b.pnl.groupby(b.index.year).mean() * 365 * 100
        return [float(s.get(y, np.nan)) for y in yrs]
    nm = nullC.diff().fillna(nullC.iloc[0])
    null_yr = [float(nm.loc[nm.index.year == y].mean(axis=0).median() * 365 * 100) for y in yrs]
    f, ax = P.fig(1, w=10.5, h=4.8)
    a = ax[0]
    w = 0.26
    xs = np.arange(len(yrs))
    a.bar(xs - w, yr_ann(x0b), w, color=P.PAL[2], label="X0 parent τ=1.5")
    a.bar(xs, yr_ann(x3b), w, color=P.PAL[1], label="X1_3 top-3")
    a.bar(xs + w, null_yr, w, color=P.PAL[0], alpha=0.55, label="random-3 中位")
    a.axhline(0, color=P.INK2, lw=0.8)
    a.set_xticks(xs); a.set_xticklabels(yrs)
    P.title(a, "逐年年化（%）— parent 的優勢集中在 2021 高費率年，那正是它「擇時」的年份")
    a.legend(frameon=False, fontsize=9)
    P.save(f, REP / "wcr2_fig_yearly.png")

    f, ax = P.fig(2, w=13.0, h=4.9, ratios=[1.15, 1])
    a = ax[0]
    xk = D[D.arm.str.match(r"X1_k\d$")]
    a.plot(xk.inpos, xk.ann_pct / xk.inpos, "o-", color=P.PAL[1], lw=2.0, label="X1_k 橫斷面 top-k")
    for _, r in xk.iterrows():
        P.endlabel(a, r.inpos, r.ann_pct / r.inpos, f"k={r.arm[-1]}", P.PAL[1])
    nk = D[D.arm.str.match(r"NULL_k\d$")]
    a.plot(nk.inpos, nk.ann_pct / nk.inpos, "s--", color=P.PAL[0], lw=1.5, alpha=0.8, label="random-k 中位")
    r0 = D[D.arm == "X0_abs_tau1.5"].iloc[0]
    a.plot([r0.inpos], [r0.ann_pct / r0.inpos], "*", ms=20, color=P.PAL[2], label="X0 parent τ=1.5")
    P.endlabel(a, r0.inpos, r0.ann_pct / r0.inpos, "τ=1.5", P.PAL[2])
    a.set_xlabel("平均在倉比（資本佔用）", fontsize=9.5, color=P.INK2)
    a.set_ylabel("在倉資本的年化收益率 %", fontsize=9.5, color=P.INK2)
    P.title(a, "裁決診斷：同一資本佔用下的單位收益")
    a.legend(frameon=False, fontsize=9, loc="lower right")

    a = ax[1]
    names = ["X0_abs_tau1.5", "X1_k3"]
    labels = ["X0 parent τ=1.5", "X1_3 top-3"]
    sub = D.set_index("arm").loc[names]
    xs = np.arange(len(names))
    a.bar(xs - 0.2, sub.sharpe, 0.4, color=P.PAL[2], label="壓力前 Sharpe")
    a.bar(xs + 0.2, sub.sharpe_stressed, 0.4, color=P.PAL[3], label="壓力後 Sharpe")
    a.axhline(2.0, color=P.PAL[1], lw=1.2, ls="--")
    a.text(1.42, 2.08, "P-3 門檻 2.0", fontsize=8.5, color=P.PAL[1], ha="right")
    a.set_xticks(xs); a.set_xticklabels(labels, fontsize=9)
    P.title(a, "3σ funding 反轉 + 強平缺口壓力前後")
    a.legend(frameon=False, fontsize=9)
    P.save(f, REP / "wcr2_fig_verdict.png")


def main() -> int:
    t0 = time.time()
    REP.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    w1, w1v2 = w1_series()
    print(f"panel + W1/W1v2 [{time.time()-t0:.1f}s] corr(W1,W1v2)={corr_with(w1, w1v2):+.3f}", flush=True)

    rows = []
    p0, x0b = arm(panel, select_abs(panel, TAU_CTRL))
    rows.append(full_read(panel, "X0_abs_tau1.5", p0, x0b, w1, w1v2))
    baskets = {}
    for k in KS:
        pk, bk = arm(panel, select_xsec(panel, k))
        rows.append(full_read(panel, f"X1_k{k}", pk, bk, w1, w1v2)); baskets[k] = bk
    print(f"arms [{time.time()-t0:.1f}s] null curves ...", flush=True)

    nullC, null_ann = null_curves(panel, K_MAIN)
    for k in KS:
        rk = np.random.default_rng(NULL_SEED)
        reads = []
        for _ in range(40):     # cheap median-only read, for the figure markers ONLY -- never quoted (SCALING_TSV)
            pk, bk = arm(panel, select_xsec(panel, k, rng=rk))
            reads.append((bk.pnl.mean() * 365 * 100, bk.inpos.mean()))
        a_, i_ = np.median([r[0] for r in reads]), np.median([r[1] for r in reads])
        rows.append(dict(arm=f"NULL_k{k}", ann_pct=a_, inpos=i_, sharpe=np.nan, sharpe_stressed=np.nan))
    D = pd.DataFrame(rows)
    D.to_csv(REP / "wcr2_p2_verdict.tsv", sep="\t", index=False, float_format="%.4f")

    x3 = D[D.arm == "X1_k3"].iloc[0]; x0 = D[D.arm == "X0_abs_tau1.5"].iloc[0]
    ann_p95 = float(np.percentile(null_ann, 95))
    ann_max = float(null_ann.max())
    S = pd.read_csv(SCALING_TSV, sep="\t").set_index("k")
    mult_chain = " → ".join(f"k={int(k)} {r.multiplier:.2f}×" for k, r in S.iterrows())
    mult_main = float(S.loc[K_MAIN, "multiplier"])
    figures(panel, x0b, baskets[K_MAIN], nullC, null_ann, D)

    # HIT / MISS / PARTIAL -- P-5 needs the third state: its frozen wording is the qualitative "遠高於",
    # which 1.4x (the measured margin) does not satisfy even though the mechanical K1 rule does. Collapsing that
    # into a tick would let a criterion pass on a reading its own wording rejects.
    HIT, MISS, PART = "✅ 命中", "❌ 未命中", "⚠️ 部分"
    p5_mech = bool(x3.h_star_capital >= H_REF)
    preds = [
        ("P-1", "X1_3 壓力前年化 ≥ +15.9%", f"{x3.ann_pct:+.2f}%", HIT if x3.ann_pct >= 15.9 else MISS),
        ("P-2", "X1_3 與 W1v2 日相關 ≤ 0.15", f"{x3.corr_w1v2:+.3f}", HIT if x3.corr_w1v2 <= 0.15 else MISS),
        ("P-3", "壓力後日 Sharpe ≥ 2.0", f"{x3.sharpe_stressed:.4f}", HIT if x3.sharpe_stressed >= 2.0 else MISS),
        ("P-4", "carry 收入單一標的佔比 < 70%", f"{x3.top_sym_share*100:.1f}%（{x3.top_sym}）",
         HIT if x3.top_sym_share < 0.70 else MISS),
        ("P-5", "K1 h\\* **遠高於** 6.25%/yr",
         f"{x3.h_star_capital*100:.1f}% 資本（{x3.h_star_capital/H_REF:.1f}×）／"
         f"{x3.h_star_notional*100:.1f}% 名目（{x3.h_star_notional/H_REF:.1f}×）",
         PART if p5_mech else MISS),
        ("P-6", "2021 年對累積 carry 貢獻 < 90%", f"{x3.share_2021*100:.1f}%", HIT if x3.share_2021 < 0.90 else MISS),
        ("P-7", "壓力後年化 +8%~+16% 且 Sharpe 1.5~3.0",
         f"{x3.ann_stressed_pct:+.2f}% / {x3.sharpe_stressed:.4f}",
         HIT if (8.0 <= x3.ann_stressed_pct <= 16.0) and (1.5 <= x3.sharpe_stressed <= 3.0) else MISS),
        ("P-8", "X1_3 年化 > random-3 null p95",
         f"{x3.ann_pct:+.2f}% vs p95 {ann_p95:+.2f}%（max {ann_max:+.2f}）",
         HIT if x3.ann_pct > ann_p95 else MISS),
        ("卡片 §5「不成立」", "壓力後 Sharpe **< 1.0** ⇒ 卡片自己宣告不成立",
         f"{x3.sharpe_stressed:.4f}", "⛔ 條件成立" if x3.sharpe_stressed < CARD_FAIL_SHARPE else "— 未觸及"),
    ]
    scored = [s for pid, _, _, s in preds if pid.startswith("P-")]   # the card-condition row is not a prediction
    n_hit = scored.count(HIT)
    n_miss = scored.count(MISS)
    n_part = scored.count(PART)
    gate = all(s == HIT for pid, _, _, s in preds if pid in ("P-1", "P-2", "P-3", "P-8")) and \
        p5_mech and bool(x3.share_2021 < 0.90)

    cols = ["arm", "sharpe", "ann_pct", "sharpe_stressed", "ann_stressed_pct", "mdd_pct", "mdd_stressed_pct",
            "inpos", "corr_w1", "corr_w1v2", "tail_cooc_w1v2", "share_2021", "top_sym", "top_sym_share",
            "h_star_notional", "h_star_capital"]
    lines = [
        "# well_carry2 P2 — 壓力、獨立性、集中度、凍結預測對照",
        "",
        "壓力模型（`design.md` §6.2 凍結）：S1 = 每年一次、每個在倉腿倒付 3σ(8h 費率) × 3 次結算；"
        "S2 = 每年一次、每個在倉腿承受 dev 窗內最差單根 4h 逆向基差移動。兩者疊在該年**已經最差的那一日**。",
        "",
        md(D[D.arm.str.startswith("X")][cols], nd=3),
        "",
        "## 凍結預測逐條對照",
        "",
        "| id | 凍結內容 | 實測 | 判定 |",
        "|---|---|---|---|",
    ]
    for pid, claim, obs, state in preds:
        lines.append(f"| **{pid}** | {claim} | {obs} | {state} |")
    lines += [
        "",
        f"計分：**{n_hit} 中 {n_miss} 不中、{n_part} 部分**（P-5 的機械判準 `h* ≥ h_ref` 成立，"
        f"但凍結文字的定性語「**遠高於**」在 {x3.h_star_capital/H_REF:.1f}× 之下不成立，故記部分）。",
        "",
        f"> ⛔ **卡片 §5 的「不成立」條件已觸及。** HH-100 卡片 §5 明寫「不成立：建模後 Sharpe < 1.0」，"
        f"實測 **{x3.sharpe_stressed:.4f} < 1.0**——四捨五入成 1.00 會把這件事蓋掉，所以這裡一律報四位小數。"
        "這條**沒有**在 `design.md` §5／§6 被落實為具名判準（§5 只落了 P-1～P-8、§6.3 只落了 K1/K2/K3），"
        "屬本卡 spec 的落實缺口，記在這裡而不是當作沒發生。",
        "",
        f"## Gate：**{'過' if gate else '不過'}**（P-1 ∧ P-2 ∧ P-3 ∧ P-8 ∧ K1／K2 不開火）",
        "",
        "## Kill 條件",
        "",
        f"- **K1**（交易所信用 haircut）：X1_3 的 break-even h\\* = **{x3.h_star_notional*100:.1f}% 名目／"
        f"{x3.h_star_capital*100:.1f}% 資本**，h_ref {H_REF*100:.2f}% 的 {x3.h_star_capital/H_REF:.1f} 倍 ⇒ "
        f"**{'開火' if x3.h_star_capital < H_REF else '不開火'}**。"
        f"對照 parent X0 的 {x0.h_star_notional*100:.1f}% 名目／{x0.h_star_capital*100:.1f}% 資本"
        f"（{x0.h_star_capital/H_REF:.1f} 倍）——年化腰斷一半、在倉比沒變，信用風險的安全邊際也跟著腰斷一半。"
        f"K1 對兩者都不開火，但 {x3.h_star_capital/H_REF:.1f} 倍的邊際已經薄到禁不起任何一項成本假設變壞。",
        "- **K1 的比較基底 = 資本**（`h*/2`），與 `wcr2_k1_haircut.md` 一致；`design.md` §6.3 未指明基底，"
        "這裡取較嚴的一個。兩個基底下 B1 系列皆不開火、B0 皆判死，裁決不受影響。",
        f"- **K2**（2021 集中度）：X1_3 的 2021 年佔累積 carry **{x3.share_2021*100:.1f}%**"
        f"（parent X0 {x0.share_2021*100:.1f}%）⇒ **{'開火' if x3.share_2021 >= 0.90 else '不開火'}**。"
        "兩者都遠低於 90%，L-WG6-01 的倖存者成分沒有吃掉這條腿——**這是本卡唯一對 carry 有利的讀數**。",
        f"- **K3**（W1v2 獨立性）：corr(X1_3, W1v2) = **{x3.corr_w1v2:+.3f}**、corr(X1_3, W1) = {x3.corr_w1:+.3f}"
        f"（parent X0：W1v2 {x0.corr_w1v2:+.3f}、W1 {x0.corr_w1:+.3f}）⇒ "
        f"**{'降級為 W1 附錄' if x3.corr_w1v2 > 0.30 else '不開火（仍是獨立井）'}**。"
        f"但**尾部共現變壞**：X1_3 對 W1v2 的最差 5% 日共現 {x3.tail_cooc_w1v2:.2f}×"
        f"（parent X0 {x0.tail_cooc_w1v2:.2f}×，獨立 = 1.00×）。"
        "線性相關沒動、尾部相依卻上升——恆定佔用 3 個槽位表示去槓桿日一定在場，"
        "而絕對門檻在同一批日子裡多半已經空手。**獨立性的好處也是擇時買來的。**",
        "",
        "## 讀數的意義",
        "",
        f"X1_3 與 parent X0 的資本佔用幾乎相同（{x3.inpos:.4f} vs {x0.inpos:.4f}），"
        f"年化卻是 **{x3.ann_pct:+.2f}% vs {x0.ann_pct:+.2f}%**——換算成在倉資本的收益率是 "
        f"**{x3.ann_pct/x3.inpos:.1f}% vs {x0.ann_pct/x0.inpos:.1f}%**，差一倍。",
        "",
        "**排序訊號是存在的，不要把結論講成它不存在。** 三筆讀數都指向存在：",
        "",
        f"1. X1_3 的 {x3.ann_pct:+.4f}% **高於 random-3 {NULL_DRAWS} 抽的最大值 {ann_max:+.4f}%**，"
        f"經驗 p < 1/{NULL_DRAWS + 1}——這條 null 是被打穿的，不是勉強打平。",
        f"2. 形狀讀數（`{SCALING_TSV.name}`、[裁決診斷圖](wcr2_fig_verdict.png) 左圖）：每單位在倉資本"
        f"相對同 k null 的倍數 **{mult_chain}**，單調衰減但始終 > 1。",
        "3. null 的**出場**仍用真實排名帶（`design.md` §6.1 凍結），所以量到的差距是**下界**。",
        "",
        f"> 本節引用的倍數一律取自 `{SCALING_TSV.name}`（P1 的 {NULL_DRAWS} 抽 null）。"
        "`wcr2_p2_verdict.tsv` 裡的 `NULL_k*` 列是 40 抽的中位讀數，"
        "**只用來擺裁決診斷圖左圖的標記點，不作引用**——兩條 null 的量級相同但小數不同，"
        "混用就會出現「引用的檔案和寫出來的數字對不上」。",
        "",
        "**撐得住的結論是可規模化性，不是存在性**："
        f"排序訊號真實存在且**集中在 top-1**，但隨 k 迅速稀釋——到 k={K_MAIN}（約 1/3 資本佔用）只剩 "
        f"{mult_main - 1:.1%} 的在倉資本收益增量，"
        f"補不上放棄費率水位擇時所損失的 {x0.ann_pct - x3.ann_pct:.2f} 個百分點年化。"
        "絕對門檻 τ=1.5 做的是擇時——費率水位高的時候九檔全進、2022–23 幾乎空手；"
        "**固定 k 個槽位把擇時交了出去，換回一個在這個規模下不夠用的排序。**",
        "",
        "圖：[累積淨值 vs null 帶](wcr2_fig_cum_vs_null.png)｜[逐年年化](wcr2_fig_yearly.png)｜"
        "[裁決診斷（單位收益 × 壓力前後）](wcr2_fig_verdict.png)",
        "",
    ]
    (REP / "wcr2_p2_verdict.md").write_text("\n".join(lines) + "\n")
    for pid, claim, obs, state in preds:
        print(f"{pid:8s} {state} {claim} -> {obs}", flush=True)
    print(f"GATE {'PASS' if gate else 'FAIL'} [{time.time()-t0:.1f}s]")

    # `git rev-parse HEAD` is the wrong thing to record here: it names whatever was checked out when the
    # run happened, which on the first pass was the spec-freeze commit -- a tree that does not contain
    # these tools at all, so nobody could reproduce a reading from it. Record the two hashes that
    # actually matter instead, and flag uncommitted tool edits rather than silently mislabelling them.
    spec_hash = git_hash("autoresearch/well_carry2/design.md")
    code_hash = git_hash("autoresearch/well_carry2/tools")
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "autoresearch/well_carry2/tools"],
                                capture_output=True, text=True, check=True, cwd=REPO).stdout.strip())
    if dirty:
        print("WARNING: tools/ has uncommitted changes -- code_hash does not name the code that ran", flush=True)
    camp = yaml.safe_load((Path(__file__).resolve().parents[1] / "campaign.yaml").read_text())
    t0rows = []
    for _, r in D[D.arm.str.startswith("X")].iterrows():
        t0rows.append(dict(trial=r.arm, campaign="BTC4H-MAC-002", stage="confirmatory",
                           code_hash=code_hash, code_dirty=dirty, spec_hash=spec_hash,
                           data_manifest_hash=camp["data_manifest_hash"],
                           platform_version=camp["platform_version"],
                           parent_trial="BTC4H-MAC-001/B1_tau1.5",
                           change="只換槽位選擇：per-symbol 絕對門檻 → U9 橫斷面排名 top-k" if r.arm != "X0_abs_tau1.5"
                           else "控制組：parent B1 τ=1.5 原樣重跑（儀器恆等式）",
                           sharpe=r.sharpe, ann_pct=r.ann_pct, sharpe_stressed=r.sharpe_stressed,
                           ann_stressed_pct=r.ann_stressed_pct, inpos=r.inpos, corr_w1v2=r.corr_w1v2,
                           share_2021=r.share_2021, top_sym_share=r.top_sym_share,
                           h_star_capital=r.h_star_capital, null_ann_p95=ann_p95 if r.arm == "X1_k3" else np.nan,
                           years_pos=r.years_pos, yearly=r.yearly))
    pd.DataFrame(t0rows).to_csv(REP.parent / "wcr2_results.tsv", sep="\t", index=False, float_format="%.4f")
    return 0


if __name__ == "__main__":
    sys.exit(main())
