"""well_carry1 P2 — spot-hedged cash-and-carry on the 4h grid (spec design.md, frozen 72c71e0).
  B0  always short perp / long spot (reference: funding income vs basis drag ceiling)
  B1  enter when fbar21 > tau_enter, exit when fbar21 < tau_enter/2 after >= 7 days; tau_enter in {1.5, 3, 5} bp/8h
  P&L per 4h bar in position = funding settled in (c_i, c_{i+1}] - r_perp + r_spot ; entry/exit cost = perp 2 + spot 10 bps per leg
  decision at close c_i uses settlements <= c_i - 1h (coincident settlement excluded)
  independence vs W1: daily corr, worst-5% day co-occurrence ratio
Writes reports/wcr1_p2_carry.md, wcr1_p2_cells.tsv"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wcr1_common import (load_segments, load_perp, load_funding, load_close, daily_basket, sharpe, UNIVERSE9, REP,   # noqa: E402
                                        DEV_END, MAKER, TAKER, SPOT_FEE, SPOT_FEE_BNB, md)

TAUS = [1.5e-4, 3e-4, 5e-4]
MIN_HOLD = 42            # 7 days of 4h bars
K_SIG = 21


def build_grid(sym: str):
    P = load_perp(sym); S = load_close(sym, "4hour"); F = load_funding(sym)
    idx = P.index.intersection(S.index); idx = idx[idx < DEV_END - pd.Timedelta(hours=4)]
    P = P.reindex(idx); S = S.reindex(idx)
    close_t = idx + pd.Timedelta(hours=4)                                  # close times c_i
    r_perp = (P.shift(-1) / P - 1.0).to_numpy(); r_spot = (S.shift(-1) / S - 1.0).to_numpy()
    ft = F.index.to_numpy(); fv = F.to_numpy(); cum = np.concatenate([[0.0], np.cumsum(fv)])
    lo = np.searchsorted(ft, close_t.to_numpy(), side="right"); hi = np.searchsorted(ft, (close_t + pd.Timedelta(hours=4)).to_numpy(), side="right")
    f_in = cum[hi] - cum[lo]                                                # funding settled in (c_i, c_{i+1}]
    dec = (close_t - pd.Timedelta(hours=1)).to_numpy()
    h2 = np.searchsorted(ft, dec, side="right"); l2 = h2 - K_SIG
    fbar = np.full(len(idx), np.nan); ok = l2 >= 0; fbar[ok] = (cum[h2[ok]] - cum[l2[ok]]) / K_SIG
    return pd.DataFrame({"close_t": close_t, "r_perp": r_perp, "r_spot": r_spot, "f_in": f_in, "fbar": fbar}).dropna(subset=["r_perp", "r_spot"])


def run(g: pd.DataFrame, tau: float | None, spot_fee: float, perp_fee: float):
    n = len(g); fb = g.fbar.to_numpy(); inpos = np.zeros(n); on = False; held = 0
    for i in range(n):
        if tau is None:
            on = np.isfinite(fb[i])
        else:
            if not on and np.isfinite(fb[i]) and fb[i] > tau:
                on, held = True, 0
            elif on:
                held += 1
                if held >= MIN_HOLD and np.isfinite(fb[i]) and fb[i] < tau / 2:
                    on = False
        inpos[i] = 1.0 if on else 0.0
    legs = np.abs(np.diff(inpos, prepend=0.0))
    pnl = inpos * (g.f_in.to_numpy() - g.r_perp.to_numpy() + g.r_spot.to_numpy()) - legs * (spot_fee + perp_fee)
    return pd.DataFrame({"day": g.close_t.dt.floor("D").to_numpy(), "pnl": pnl, "fund": inpos * g.f_in.to_numpy(),
                         "basis": inpos * (-g.r_perp.to_numpy() + g.r_spot.to_numpy()), "cost": -legs * (spot_fee + perp_fee), "inpos": inpos})


def main():
    REP.mkdir(parents=True, exist_ok=True)
    grids = {s: build_grid(s) for s in UNIVERSE9}
    seg = load_segments(); w1 = daily_basket(seg, seg.w1_net_mf.to_numpy())
    rows = []
    arms = [("B0", None, SPOT_FEE, MAKER)] + [(f"B1_tau{t*1e4:g}", t, SPOT_FEE, MAKER) for t in TAUS] + \
           [(f"B1_tau{t*1e4:g}_bnb", t, SPOT_FEE_BNB, MAKER) for t in TAUS] + [(f"B1_tau{t*1e4:g}_taker", t, SPOT_FEE, TAKER) for t in TAUS]
    for name, tau, sf, pf in arms:
        per = {s: run(grids[s], tau, sf, pf) for s in UNIVERSE9}
        daily = pd.concat([d.groupby("day")[["pnl", "fund", "basis", "cost", "inpos"]].sum().assign(sym=s) for s, d in per.items()])
        bask = daily.groupby(level=0)[["pnl", "fund", "basis", "cost"]].mean().sort_index()
        inpos = daily.groupby(level=0).inpos.mean() / 6.0
        cum = bask.pnl.cumsum(); mdd = float((cum - cum.cummax()).min())
        yr = bask.pnl.groupby(bask.index.year).mean() * 365 * 100
        sy = daily.groupby("sym").pnl.mean() * 365 * 100
        al = bask.pnl.reindex(w1.index).dropna(); wa = w1.reindex(al.index)
        corr = float(np.corrcoef(al, wa)[0, 1]) if len(al) > 100 else np.nan
        # tail co-occurrence measured only on days the carry book has exposure (sparse arms otherwise put zeros in their tail)
        exp_days = inpos.reindex(al.index).fillna(0.0) > 0
        al_e, wa_e = al[exp_days], wa[exp_days]
        q = 0.05; w_bad = wa_e <= wa_e.quantile(q); c_bad = al_e <= al_e.quantile(q)
        co = float((w_bad & c_bad).sum() / max(1, w_bad.sum()) / q) if len(al_e) > 100 else np.nan
        legs_per_year = float(sum((d.cost != 0).sum() for d in per.values()) / len(UNIVERSE9) / (len(bask) / 365))
        r = dict(arm=name, sharpe=sharpe(bask.pnl), ann_pct=float(bask.pnl.mean() * 365 * 100), fund_ann_pct=float(bask.fund.mean() * 365 * 100),
                 basis_ann_pct=float(bask.basis.mean() * 365 * 100), cost_ann_pct=float(bask.cost.mean() * 365 * 100), mdd_pct=mdd * 100,
                 inpos=float(inpos.mean()), legs_per_sym_year=legs_per_year, years_pos=int((yr > 0).sum()), n_years=int(len(yr)),
                 syms_pos=int((sy > 0).sum()), corr_w1=corr, tail_cooc=co,
                 yearly=" ".join(f"{y}:{v:+.1f}" for y, v in yr.items()), by_sym=" ".join(f"{s[:3]}:{v:+.1f}" for s, v in sy.items()))
        r["gate"] = bool(r["years_pos"] >= 4 and r["sharpe"] > 1.0 and (np.isnan(corr) or corr < 0.3) and tau is not None and sf == SPOT_FEE and pf == MAKER)
        rows.append(r)
        print(f"{name:16s} Sharpe {r['sharpe']:+.2f} ann {r['ann_pct']:+.2f}% (fund {r['fund_ann_pct']:+.2f} basis {r['basis_ann_pct']:+.2f} cost {r['cost_ann_pct']:+.2f}) "
              f"MDD {r['mdd_pct']:+.1f}% inpos {r['inpos']:.2f} legs/yr {legs_per_year:.1f} yrs {r['years_pos']}/{r['n_years']} syms {r['syms_pos']} corrW1 {corr:+.2f} tail {co:.2f} {'GATE' if r['gate'] else ''}", flush=True)
        if name == "B0":
            bask.to_csv(REP / "wcr1_p2_b0_daily.tsv", sep="\t")
    D = pd.DataFrame(rows); D.to_csv(REP / "wcr1_p2_cells.tsv", sep="\t", index=False, float_format="%.4f")
    cols = ["arm", "sharpe", "ann_pct", "fund_ann_pct", "basis_ann_pct", "cost_ann_pct", "mdd_pct", "inpos", "legs_per_sym_year", "years_pos", "n_years", "syms_pos", "corr_w1", "tail_cooc", "gate"]
    lines = ["# well_carry1 P2 — 現貨對沖 cash-and-carry（4h 格；零訓練）", "",
             "空永續 + 多現貨各 1 單位名目；每 4h bar 損益 = 結算 funding − r_perp + r_spot；進出每腿 永續 maker 2 + 現貨 10 bps（`_bnb` 現貨 7.5、`_taker` 永續 7）。"
             "日 basket = 逐日跨幣平均；`inpos` = 在倉時間比；`tail_cooc` = W1 最差 5% 日中 carry 也落最差 5% 的比例 / 0.05（1 = 獨立）。", "",
             f"- 過 gate（主口徑 B1 × τ 三格）：**{int(D.gate.sum())}/3**", "", md(D[cols], nd=2), "", "## 逐年（年化 %）", "",
             md(D[["arm", "yearly"]]), "", "## 逐幣（年化 %）", "", md(D[["arm", "by_sym"]]), ""]
    (REP / "wcr1_p2_carry.md").write_text("\n".join(lines))
    print(f"gate {int(D.gate.sum())}/3")


if __name__ == "__main__":
    main()
