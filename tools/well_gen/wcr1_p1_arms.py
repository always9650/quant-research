"""well_carry1 P1 — A arms on the W1 grid (spec design.md, frozen 72c71e0).
  A1  carry direction (unhedged): pos = -sign(fbar_k - neutral), k in {1,3,9,21}; A1x: only beyond train-fold q10/q90
  A2  W1 x crowding gate: sig1 scaled x0.5 / x0 when sig1=+1 & fbar_k>q90 or sig1=-1 & fbar_k<q10 (train-fold quantiles)
  A3  Spearman IC(fbar_k, next-24h perp return) per fold / year / W1 side
  null: funding series circular-shifted per symbol (>=30d), 200 draws; positions from the shifted signal, P&L with true price & funding
Writes reports/wcr1_p1_arms.md, wcr1_p1_cells.tsv"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wcr1_common import (load_segments, load_funding, fbar_at, shifted_funding, net_mf, daily_basket, folds,   # noqa: E402
                                        sharpe, UNIVERSE9, REP, KS, NEUTRAL, MAKER, TAKER, md)

N_NULL = 200
SEED = 20260914


def stats(seg, pos, tag, mask=None):
    acc = net_mf(seg, pos)
    m = np.ones(len(seg), bool) if mask is None else mask
    d = daily_basket(seg[m], acc["net"][m]); dp = daily_basket(seg[m], acc["price"][m]); df_ = daily_basket(seg[m], acc["fund"][m])
    acc_tk = net_mf(seg, pos, cost=TAKER); dtk = daily_basket(seg[m], acc_tk["net"][m])
    yr = d.groupby(d.index.year).mean() * 365 * 100
    sy = pd.Series(acc["net"][m], index=seg.index[m]).groupby(seg.sym[m]).mean() * 365 * 100
    return dict(arm=tag, sharpe_mf=sharpe(d), ann_pct=float(d.mean() * 365 * 100), sharpe_taker=sharpe(dtk),
                price_ann_pct=float(dp.mean() * 365 * 100), fund_ann_pct=float(df_.mean() * 365 * 100),
                exposure=float(np.abs(pos[m]).mean()), turnover=float(np.abs(np.diff(pos[m], prepend=0)).mean()),
                years_pos=int((yr > 0).sum()), n_years=int(len(yr)), syms_pos=int((sy > 0).sum()),
                yearly=" ".join(f"{y}:{v:+.1f}" for y, v in yr.items()))


def pos_a1(fb):
    p = -np.sign(fb - NEUTRAL); p[~np.isfinite(fb)] = 0.0; return p


def pos_a1x(seg, fb):
    p = np.zeros(len(seg)); vmask = np.zeros(len(seg), bool)
    for tr, va, cut, end in folds(seg):
        x = fb[tr]; x = x[np.isfinite(x)]
        if len(x) < 100:
            continue
        lo, hi = np.nanquantile(x, [0.10, 0.90])
        p[va & (fb > hi)] = -1.0; p[va & (fb < lo)] = 1.0; vmask |= va
    return p, vmask


def pos_a2(seg, fb, mult):
    base = seg.sig1.to_numpy().copy(); p = base.copy(); vmask = np.zeros(len(seg), bool)
    for tr, va, cut, end in folds(seg):
        x = fb[tr]; x = x[np.isfinite(x)]
        if len(x) < 100:
            continue
        lo, hi = np.nanquantile(x, [0.10, 0.90])
        crowd = va & (((base > 0) & (fb > hi)) | ((base < 0) & (fb < lo)))
        p[crowd] = base[crowd] * mult; vmask |= va
    return p, base, vmask


def main():
    t0 = time.time(); REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    seg = load_segments()
    has = seg.seg_fwd_perp.notna().to_numpy() & seg.fbar21.notna().to_numpy()
    fund = {s: load_funding(s) for s in UNIVERSE9}
    rows, lines = [], ["# well_carry1 P1 — A 臂（W1 格；零訓練）", "",
                       f"母體：W1 dev 段 {len(seg)}，其中永續 seg_fwd 與 f̄_21 皆有者 {int(has.sum())}（2020-01→2024-12）。會計 = pos·seg_fwd_perp − |Δpos|·maker − pos·Σf；日 basket = 逐日跨幣平均（含 pos=0 段）。",
                       f"null = funding 序列逐幣 circular shift（≥30 天）{N_NULL} 抽，倉位取自平移訊號、損益用真價格與真 funding。", ""]

    def null_sharpes(make_pos, mask):
        out = []
        for _ in range(N_NULL):
            fo = {s: shifted_funding(fund[s], rng) for s in UNIVERSE9}
            fbn = {k: np.full(len(seg), np.nan) for k in KS}
            for s, g in seg.groupby("sym"):
                for k in KS:
                    fbn[k][g.index] = fbar_at(pd.DatetimeIndex(g.dec), fo[s], k)
            p, m = make_pos(fbn)
            acc = net_mf(seg, p); mm = mask & m
            out.append(sharpe(daily_basket(seg[mm], acc["net"][mm])))
        return np.array(out)

    # ── A1 / A1x ──
    for k in KS:
        fb = seg[f"fbar{k}"].to_numpy()
        p = pos_a1(fb); p[~has] = 0.0
        r = stats(seg, p, f"A1_k{k}", has)
        nl = null_sharpes(lambda fbn: (np.where(has, pos_a1(fbn[k]), 0.0), np.ones(len(seg), bool)), has)
        r.update(null_p50=float(np.median(nl)), null_p95=float(np.percentile(nl, 95)))
        r["gate"] = bool(r["sharpe_mf"] > 0 and r["sharpe_mf"] > r["null_p95"] and r["years_pos"] >= 4 and r["syms_pos"] >= 6)
        rows.append(r); print(r["arm"], f"Sharpe {r['sharpe_mf']:+.3f} ann {r['ann_pct']:+.2f}% price {r['price_ann_pct']:+.2f} fund {r['fund_ann_pct']:+.2f} null95 {r['null_p95']:+.3f} yrs {r['years_pos']}/{r['n_years']} syms {r['syms_pos']} [{time.time()-t0:.0f}s]", flush=True)
        px, vm = pos_a1x(seg, fb); px[~has] = 0.0
        r = stats(seg, px, f"A1x_k{k}", has & vm)
        nl = null_sharpes(lambda fbn: (lambda q: (np.where(has, q[0], 0.0), q[1]))(pos_a1x(seg, fbn[k])), has)
        r.update(null_p50=float(np.median(nl)), null_p95=float(np.percentile(nl, 95)))
        r["gate"] = bool(r["sharpe_mf"] > 0 and r["sharpe_mf"] > r["null_p95"] and r["years_pos"] >= 4 and r["syms_pos"] >= 6)
        rows.append(r); print(r["arm"], f"Sharpe {r['sharpe_mf']:+.3f} ann {r['ann_pct']:+.2f}% null95 {r['null_p95']:+.3f} [{time.time()-t0:.0f}s]", flush=True)

    # ── A2 ──
    for k in KS:
        fb = seg[f"fbar{k}"].to_numpy()
        for mult in (0.5, 0.0):
            p, base, vm = pos_a2(seg, fb, mult); mm = has & vm
            rb = stats(seg, base, "W1_base", mm); r = stats(seg, p, f"A2_k{k}_x{mult}", mm)
            dsh = r["sharpe_mf"] - rb["sharpe_mf"]
            nl = []
            for _ in range(N_NULL):
                fo = {s: shifted_funding(fund[s], rng) for s in UNIVERSE9}
                fbn = np.full(len(seg), np.nan)
                for s, g in seg.groupby("sym"):
                    fbn[g.index] = fbar_at(pd.DatetimeIndex(g.dec), fo[s], k)
                pn, _, vmn = pos_a2(seg, fbn, mult); mmn = has & vmn
                nl.append(sharpe(daily_basket(seg[mmn], net_mf(seg, pn)["net"][mmn])) - sharpe(daily_basket(seg[mmn], net_mf(seg, base)["net"][mmn])))
            nl = np.array(nl)
            r.update(base_sharpe=rb["sharpe_mf"], dsharpe=dsh, null_p50=float(np.median(nl)), null_p95=float(np.percentile(nl, 95)),
                     gated_share=float((p != base).mean()))
            r["gate"] = bool(dsh >= 0.05 and dsh > r["null_p95"] and r["years_pos"] >= 4 and r["syms_pos"] >= 6)
            rows.append(r); print(r["arm"], f"base {rb['sharpe_mf']:+.3f} -> {r['sharpe_mf']:+.3f} dSh {dsh:+.3f} null95 {r['null_p95']:+.3f} gated {r['gated_share']:.3f} [{time.time()-t0:.0f}s]", flush=True)

    # ── A3 IC ──
    ic_rows = []
    for k in KS:
        fb = seg[f"fbar{k}"].to_numpy(); y = seg.seg_fwd_perp.to_numpy()
        for tr, va, cut, end in folds(seg):
            m = va & has
            ic_rows.append(dict(k=k, slice=f"fold {str(cut)[:10]}", n=int(m.sum()), ic=float(spearmanr(fb[m], y[m]).statistic)))
        for yr_, m in seg[has].groupby(seg.year[has]).groups.items():
            idx = np.zeros(len(seg), bool); idx[m] = True
            ic_rows.append(dict(k=k, slice=f"year {yr_}", n=int(idx.sum()), ic=float(spearmanr(fb[idx], y[idx]).statistic)))
        for side in (1.0, -1.0):
            m = has & (seg.sig1.to_numpy() == side)
            ic_rows.append(dict(k=k, slice=f"W1 side {int(side):+d}", n=int(m.sum()), ic=float(spearmanr(fb[m], y[m]).statistic)))
        m = has; ic_rows.append(dict(k=k, slice="pooled", n=int(m.sum()), ic=float(spearmanr(fb[m], y[m]).statistic)))
    IC = pd.DataFrame(ic_rows)
    D = pd.DataFrame(rows); D.to_csv(REP / "wcr1_p1_cells.tsv", sep="\t", index=False, float_format="%.4f")
    IC.to_csv(REP / "wcr1_p1_ic.tsv", sep="\t", index=False, float_format="%.4f")
    cols = ["arm", "sharpe_mf", "sharpe_taker", "ann_pct", "price_ann_pct", "fund_ann_pct", "exposure", "turnover", "null_p50", "null_p95", "years_pos", "n_years", "syms_pos", "gate", "yearly"]
    lines += [f"- 過 gate：**{int(D.gate.sum())}/{len(D)}**", "", "## A1 / A1x（carry 方向，無對沖）", "", md(D[D.arm.str.startswith('A1')][cols]), "",
              "## A2（W1 × 擁擠閘）", "", md(D[D.arm.str.startswith('A2')][["arm", "base_sharpe", "sharpe_mf", "dsharpe", "null_p50", "null_p95", "gated_share", "years_pos", "syms_pos", "gate", "yearly"]]), "",
              "## A3 Spearman IC(f̄_k, 次 24h 永續報酬)", "", md(IC.pivot(index="slice", columns="k", values="ic"), index=True), ""]
    (REP / "wcr1_p1_arms.md").write_text("\n".join(lines))
    print(f"gate {int(D.gate.sum())}/{len(D)}")


if __name__ == "__main__":
    main()
