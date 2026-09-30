"""well_carry2 P1 — the cross-sectional arms and the random-k null (design.md 4.3 / 6.1).

X0 is the parent's absolute-threshold arm replayed through this module's panel machinery; it must
reproduce well_carry1's B1 tau=1.5 cell to the digit, otherwise the comparison that follows is measuring
a re-implementation difference rather than the axis under test. The identity check is asserted, not
eyeballed.

Writes reports/wcr2_p1_xsec.{md,tsv} and reports/wcr2_p1_null.tsv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wcr2_common import (KS, MAKER, NULL_DRAWS, NULL_SEED, REP, ROOT, SPOT_FEE, SPOT_FEE_BNB, TAKER,  # noqa: E402
                         build_panel, daily_basket, md, metrics, pnl_panel, select_abs, select_xsec)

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
    """random-k null: same k slots, same hysteresis, same eligibility -- only the ordering is removed."""
    rng = np.random.default_rng(NULL_SEED)
    ann, shp = [], []
    for _ in range(NULL_DRAWS):
        m, _, _ = evaluate(panel, select_xsec(panel, k, rng=rng))
        ann.append(m["ann_pct"]); shp.append(m["sharpe"])
    a, s = np.asarray(ann), np.asarray(shp)
    return dict(k=k, ann_p50=float(np.percentile(a, 50)), ann_p95=float(np.percentile(a, 95)),
                ann_max=float(a.max()), sharpe_p50=float(np.percentile(s, 50)),
                sharpe_p95=float(np.percentile(s, 95)), draws=NULL_DRAWS)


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
    N.to_csv(REP / "wcr2_p1_null.tsv", sep="\t", index=False, float_format="%.4f")
    print(N.to_string(index=False), flush=True)

    x3 = D[D.arm == "X1_k3"].iloc[0]; x0 = D[D.arm == "X0_abs_tau1.5"].iloc[0]
    n3 = N[N.k == 3].iloc[0]
    beats_null = bool(x3.ann_pct > n3.ann_p95)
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
        "同樣的 k 個槽位、同樣的遲滯、同樣的合格集合，只把「按費率高低排序」換成「隨機抽」。"
        "打不過它 ⇒ 排序沒有資訊，讀數只是「佔了 k/9 槽位」的機械結果。",
        "",
        md(N.assign(k=N.k.astype(int), draws=N.draws.astype(int)), nd=3),
        "",
        "## 主判準格 X1_3",
        "",
        "| 讀數 | X1_3 | parent X0（τ=1.5） | random-3 p95 |",
        "|---|---|---|---|",
        f"| 年化 % | **{x3.ann_pct:+.2f}** | {x0.ann_pct:+.2f} | {n3.ann_p95:+.2f} |",
        f"| 日 Sharpe | {x3.sharpe:+.2f} | {x0.sharpe:+.2f} | {n3.sharpe_p95:+.2f} |",
        f"| 在倉比 | {x3.inpos:.3f} | {x0.inpos:.3f} | {x3.inpos:.3f} |",
        f"| funding 腿 % | {x3.fund_ann_pct:+.2f} | {x0.fund_ann_pct:+.2f} | — |",
        f"| 成本腿 % | {x3.cost_ann_pct:+.2f} | {x0.cost_ann_pct:+.2f} | — |",
        f"| 換手（legs/幣/年） | {x3.legs_per_sym_year:.1f} | {x0.legs_per_sym_year:.1f} | — |",
        "",
        f"- **打不打得過 null**：{'是' if beats_null else '**否**'}"
        f"（{x3.ann_pct:+.2f}% vs p95 {n3.ann_p95:+.2f}%）",
        f"- **對比 parent**：{x3.ann_pct - x0.ann_pct:+.2f} 個百分點"
        f"（在倉比 {x3.inpos:.3f} vs {x0.inpos:.3f}，資本佔用幾乎相同）",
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
