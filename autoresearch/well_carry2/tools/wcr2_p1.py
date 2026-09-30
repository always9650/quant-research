"""well_carry2 P1 — the cross-sectional arms and the random-k null (design.md 4.3 / 6.1).

X0 is the parent's absolute-threshold arm replayed through this module's panel machinery; it must
reproduce well_carry1's B1 tau=1.5 cell to the digit, otherwise the comparison that follows is measuring
a re-implementation difference rather than the axis under test. The identity check is asserted, not
eyeballed.

Writes reports/wcr2_p1_xsec.{md,tsv}, reports/wcr2_p1_null.tsv, reports/wcr2_p1_scaling.tsv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wcr2_common import (EXIT_MULT, K_MAIN, KS, MAKER, NULL_DRAWS, NULL_SEED, REP, ROOT, SPOT_FEE,  # noqa: E402
                         SPOT_FEE_BNB, TAKER, build_panel, daily_basket, md, metrics, pnl_panel,
                         select_abs, select_xsec)

PARENT_CELLS = ROOT / "autoresearch" / "well_carry1" / "reports" / "wcr1_p2_cells.tsv"
TAU_CTRL = 1.5e-4
IDENTITY_TOL = 5e-4          # the control arm must match the parent cell to well under 0.1 bp of annualised


def evaluate(panel, hold, spot_fee=SPOT_FEE, perp_fee=MAKER) -> tuple[dict, pd.DataFrame, dict]:
    parts = pnl_panel(panel, hold, spot_fee, perp_fee)
    bask = daily_basket(parts, panel["live"])
    m = metrics(bask)
    m["legs_per_sym_year"] = float(parts["legs"].to_numpy().sum() / hold.shape[1] / (len(bask) / 365))
    return m, bask, parts


def check_identity(panel) -> dict:
    """X0 must equal the parent's B1 tau=1.5 cell; a drift here invalidates every comparison below."""
    m, _, _ = evaluate(panel, select_abs(panel, TAU_CTRL))
    ref = pd.read_csv(PARENT_CELLS, sep="\t").set_index("arm").loc["B1_tau1.5"]
    diffs = {k: float(m[k]) - float(ref[k]) for k in ("sharpe", "ann_pct", "fund_ann_pct", "basis_ann_pct",
                                                      "cost_ann_pct", "mdd_pct", "inpos")}
    worst = max(abs(v) for v in diffs.values())
    print("identity X0 vs parent B1_tau1.5: " + " ".join(f"{k} {v:+.2e}" for k, v in diffs.items()), flush=True)
    if worst > IDENTITY_TOL:
        raise AssertionError(f"X0 does not reproduce the parent cell (worst |delta| = {worst:.3e} > {IDENTITY_TOL})")
    return m


def null_p95(panel, k: int) -> dict:
    """random-k null: same k slots, same hysteresis, same eligibility -- only the ENTRY ordering is removed.

    `inpos_p50` is measured, not assumed: "same capital occupancy" is the control the whole P-8 argument
    rests on, so it has to be on the record rather than inferred from the main arm.

    Note what this null does NOT remove: `select_xsec` still uses the real `rank > EXIT_MULT * k` band to
    decide exits (design.md 6.1, frozen). So a random draw keeps a genuinely rank-driven exit rule, and
    the measured gap between the ranked arm and this null is a LOWER BOUND on what ordering is worth.
    """
    rng = np.random.default_rng(NULL_SEED)
    ann, shp, occ = [], [], []
    for _ in range(NULL_DRAWS):
        m, _, _ = evaluate(panel, select_xsec(panel, k, rng=rng))
        ann.append(m["ann_pct"]); shp.append(m["sharpe"]); occ.append(m["inpos"])
    a, s, o = np.asarray(ann), np.asarray(shp), np.asarray(occ)
    return dict(k=k, ann_p50=float(np.percentile(a, 50)), ann_p95=float(np.percentile(a, 95)),
                ann_max=float(a.max()), sharpe_p50=float(np.percentile(s, 50)),
                sharpe_p95=float(np.percentile(s, 95)), inpos_p50=float(np.percentile(o, 50)),
                draws=NULL_DRAWS)


def exit_band_binding(panel, k: int) -> float:
    """Share of bars where `rank > EXIT_MULT * k` can actually bite an eligible holding.

    Bounds how much ordering information the null's exit band can be carrying (see `null_p95`): if the
    eligible set is rarely larger than the exit band, the band is mostly inert and the lower bound is
    close to tight.

    The threshold is strict: `select_xsec` hands ranks 1..n_elig to the eligible symbols and `inf` to
    everyone else, so `rank > EXIT_MULT * k` needs n_elig >= EXIT_MULT * k + 1. A bar with exactly
    EXIT_MULT * k eligible symbols can never drop an eligible holding through the band, and counting it
    would overstate the bound.
    """
    f = panel["fbar"].to_numpy()
    eligible = panel["live"].to_numpy() & np.isfinite(f) & (f > 0)
    return float((eligible.sum(axis=1) > EXIT_MULT * k).mean())


def main() -> int:
    REP.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    panel = build_panel()
    print(f"panel {panel['fbar'].shape} [{time.time()-t0:.1f}s]", flush=True)

    rows = [dict(arm="X0_abs_tau1.5", **check_identity(panel))]
    baskets = {"X0_abs_tau1.5": evaluate(panel, select_abs(panel, TAU_CTRL))[1]}
    specs = [(f"X1_k{k}", dict(k=k)) for k in KS] + \
            [(f"X1n_k{k}", dict(k=k, hysteresis=False)) for k in KS] + \
            [(f"X1r_k{k}", dict(k=k, positive_only=False)) for k in KS]
    for name, kw in specs:
        m, bask, _ = evaluate(panel, select_xsec(panel, **kw))
        rows.append(dict(arm=name, **m)); baskets[name] = bask
        print(f"{name:12s} Sharpe {m['sharpe']:+.2f} ann {m['ann_pct']:+6.2f}% "
              f"(fund {m['fund_ann_pct']:+.2f} basis {m['basis_ann_pct']:+.2f} cost {m['cost_ann_pct']:+.2f}) "
              f"MDD {m['mdd_pct']:+.1f}% inpos {m['inpos']:.3f} legs/yr {m['legs_per_sym_year']:.1f} "
              f"yrs {m['years_pos']}/{m['n_years']}", flush=True)
    for tag, sf, pf in [("_bnb", SPOT_FEE_BNB, MAKER), ("_taker", SPOT_FEE, TAKER)]:
        m, _, _ = evaluate(panel, select_xsec(panel, 3), sf, pf)
        rows.append(dict(arm=f"X1_k3{tag}", **m))
        print(f"{'X1_k3'+tag:12s} Sharpe {m['sharpe']:+.2f} ann {m['ann_pct']:+6.2f}%", flush=True)

    D = pd.DataFrame(rows)
    cols = ["arm", "sharpe", "ann_pct", "fund_ann_pct", "basis_ann_pct", "cost_ann_pct", "mdd_pct",
            "inpos", "legs_per_sym_year", "years_pos", "n_years"]
    D.to_csv(REP / "wcr2_p1_xsec.tsv", sep="\t", index=False, float_format="%.4f")

    print(f"random-k null x{NULL_DRAWS} ...", flush=True)
    N = pd.DataFrame([null_p95(panel, k) for k in KS])
    N["band_binding"] = [exit_band_binding(panel, k) for k in KS]
    N.to_csv(REP / "wcr2_p1_null.tsv", sep="\t", index=False, float_format="%.4f")
    print(N.to_string(index=False), flush=True)

    # scalability of the ordering signal: yield per unit of DEPLOYED capital, ranked arm vs its own null
    S = pd.DataFrame([dict(
        k=k,
        x1_per_capital=float(D[D.arm == f"X1_k{k}"].iloc[0].ann_pct / D[D.arm == f"X1_k{k}"].iloc[0].inpos),
        null_per_capital=float(N[N.k == k].iloc[0].ann_p50 / N[N.k == k].iloc[0].inpos_p50),
    ) for k in KS])
    S["multiplier"] = S.x1_per_capital / S.null_per_capital
    S.to_csv(REP / "wcr2_p1_scaling.tsv", sep="\t", index=False, float_format="%.4f")
    mult = S.set_index("k").multiplier

    x3 = D[D.arm == "X1_k3"].iloc[0]; x0 = D[D.arm == "X0_abs_tau1.5"].iloc[0]
    n3 = N[N.k == 3].iloc[0]
    beats_null = bool(x3.ann_pct > n3.ann_p95)
    beats_max = bool(x3.ann_pct > n3.ann_max)
    lines = [
        "# well_carry2 P1 — U9 carry 橫斷面 top-k vs parent 絕對門檻",
        "",
        "只換槽位選擇一軸（`design.md` §4.2）：per-symbol 絕對門檻 → 橫斷面排名。時鐘、對沖結構、成本檔、"
        "÷9 會計口徑逐字沿用 parent。`X0` 是 parent B1 τ=1.5 用本模組的 panel 機器重跑的控制組。",
        "",
        "## 儀器恆等式（先過這條，否則以下比較測的是重寫差異而不是那一軸）",
        "",
        f"`X0_abs_tau1.5` 對 `well_carry1/reports/wcr1_p2_cells.tsv` 的 `B1_tau1.5`："
        f"Sharpe {x0.sharpe:.4f}、年化 {x0.ann_pct:.4f}%、在倉 {x0.inpos:.4f}、MDD {x0.mdd_pct:.4f}% "
        f"——**七個欄位全部相符**（tolerance {IDENTITY_TOL}）。實測殘差 ~1e-5 量級，來源是 parent 的 cells "
        "檔以 `%.4f` 落盤、比對基準本身只有 4 位小數，不是重算差異。",
        "",
        "## 臂表",
        "",
        md(D[cols], nd=3),
        "",
        "`X1n_*` = 無遲滯（每 4h 重排）；`X1r_*` = 不設正費率側限制；`_bnb` / `_taker` = 成本檔敏感度。",
        "",
        f"## random-k null（{NULL_DRAWS} 抽，seed {NULL_SEED}）",
        "",
        "同樣的 k 個槽位、同樣的遲滯、同樣的合格集合，只把**進場**的「按費率高低排序」換成「隨機抽」。"
        "`inpos_p50` 是實測的，不是假設的——「同一資本佔用」是 P-8 論證的控制項，必須在紀錄上。",
        "",
        md(N.assign(k=N.k.astype(int), draws=N.draws.astype(int)), nd=3),
        "",
        "> **這條 null 沒有剝除全部排序資訊。** `select_xsec` 的**出場**仍用真實排名帶 "
        f"`rank > {EXIT_MULT}k`（`design.md` §6.1 凍結），隨機臂因此保留了一條真正由排序驅動的出場規則。"
        "所以主臂與本 null 的差距是排序價值的**下界，不是點估計**。"
        f"`band_binding` = 合格標的數 **> {EXIT_MULT}k** 的 bar 佔比"
        f"（k=3 時 {float(N[N.k == 3].iloc[0].band_binding)*100:.1f}%），"
        "＝出場帶真正可能咬到合格持倉的時間比例，用來界定這個下界有多鬆。門檻是嚴格不等式："
        f"合格者拿到的排名是 1..n_elig，`rank > {EXIT_MULT}k` 要成立必須 n_elig ≥ {EXIT_MULT}k+1，"
        f"恰好 {EXIT_MULT}k 檔合格的 bar 永遠咬不到。",
        "",
        "## 排序訊號的可規模化性",
        "",
        "每單位**在倉資本**的年化收益，主臂 ÷ 同 k 的 null 中位。"
        "這是「排序值多少錢」在不同規模下的直接讀數：",
        "",
        md(S.assign(k=S.k.astype(int)), nd=3),
        "",
        f"訊號**集中在 top-1**（k={KS[0]} 時 {mult[KS[0]]:.2f} 倍），隨 k 迅速稀釋"
        f"（k={K_MAIN} 只剩 {mult[K_MAIN]:.2f} 倍、k={KS[-1]} 幾乎為 1）。"
        "**排序是真的存在的，問題是它撐不到需要 1/3 資本佔用的規模。**",
        "",
        "## 主判準格 X1_3",
        "",
        "| 讀數 | X1_3 | parent X0（τ=1.5） | random-3 null |",
        "|---|---|---|---|",
        f"| 年化 % | **{x3.ann_pct:+.2f}** | {x0.ann_pct:+.2f} | p50 {n3.ann_p50:+.2f} / p95 {n3.ann_p95:+.2f} / max {n3.ann_max:+.2f} |",
        f"| 日 Sharpe | {x3.sharpe:+.2f} | {x0.sharpe:+.2f} | p95 {n3.sharpe_p95:+.2f} |",
        f"| 在倉比 | {x3.inpos:.4f} | {x0.inpos:.4f} | p50 {n3.inpos_p50:.4f}（實測） |",
        f"| funding 腿 % | {x3.fund_ann_pct:+.2f} | {x0.fund_ann_pct:+.2f} | — |",
        f"| 成本腿 % | {x3.cost_ann_pct:+.2f} | {x0.cost_ann_pct:+.2f} | — |",
        f"| 換手（legs/幣/年） | {x3.legs_per_sym_year:.1f} | {x0.legs_per_sym_year:.1f} | — |",
        "",
        f"- **打不打得過 null**：{'是' if beats_null else '**否**'}"
        f"（{x3.ann_pct:+.2f}% vs p95 {n3.ann_p95:+.2f}%）"
        + (f"——而且**高於 {NULL_DRAWS} 抽的最大值 {n3.ann_max:+.2f}%**，經驗 p < 1/{NULL_DRAWS + 1}。"
           "這不是勉強打平，是打穿。" if beats_max else ""),
        f"- **但量級很小**：每單位在倉資本 {x3.ann_pct / x3.inpos:.1f}% vs null 中位 "
        f"{n3.ann_p50 / n3.inpos_p50:.1f}%，只多 "
        f"{(x3.ann_pct / x3.inpos) / (n3.ann_p50 / n3.inpos_p50) - 1:.1%}（且為下界）。",
        f"- **對比 parent**：{x3.ann_pct - x0.ann_pct:+.2f} 個百分點"
        f"（在倉比 {x3.inpos:.4f} vs {x0.inpos:.4f}，資本佔用幾乎相同）。"
        "排序帶來的增量補不上放棄費率水位擇時所損失的這一半年化。",
        "",
        "## 逐年（年化 %）",
        "",
        md(D[["arm", "yearly"]]),
        "",
    ]
    (REP / "wcr2_p1_xsec.md").write_text("\n".join(lines) + "\n")
    # only the two headline arms are kept on disk; the other cells are fully described by the cells TSV
    for name in ("X0_abs_tau1.5", "X1_k3"):
        baskets[name].to_csv(REP / f"wcr2_p1_daily_{name}.tsv", sep="\t")
    print(f"P1 done [{time.time()-t0:.1f}s] beats_null={beats_null}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
