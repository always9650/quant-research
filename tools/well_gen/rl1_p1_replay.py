"""rulelib_htf1 P1 — 60-cell rule library replay (20 arms x 4h / 1D / 1W x U9), shift null (400 draws), family-level alpha,
yearly / symbol consistency, W1 independence (daily corr, worst-5% co-occurrence). Writes reports/rl1_p1_replay.md, rl1_p1_cells.tsv"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import (load_4h, resample, rule_positions, pnl, w1_daily, ARMS, TFS, UNIVERSE9, REP, MAKER, TAKER, sharpe)   # noqa: E402

N_NULL = 400; SEED = 20260915
BPY = {"4h": 365, "1D": 365, "1W": 52}


def basket(per: dict[str, pd.Series], tf: str) -> pd.Series:
    if tf == "4h":
        per = {s: x.groupby(x.index.floor("D")).sum() for s, x in per.items()}
    df = pd.concat(per, axis=1)
    return df.mean(axis=1).sort_index()


def sh(x: pd.Series, tf: str) -> float:
    return sharpe(x, BPY[tf])


def main():
    t0 = time.time(); REP.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    raw = {s: load_4h(s) for s in UNIVERSE9}
    w1 = w1_daily()
    rows = []
    for tf in TFS:
        bars = {s: resample(raw[s], tf) for s in UNIVERSE9}
        for fam, arm, param in ARMS:
            name = f"{fam}:{arm}" + (f"({param})" if param is not None else "")
            pos = {s: rule_positions(bars[s], fam, arm, param) for s in UNIVERSE9}
            per_mk = {s: pnl(bars[s], pos[s], MAKER) for s in UNIVERSE9}; per_tk = {s: pnl(bars[s], pos[s], TAKER) for s in UNIVERSE9}
            per_g = {s: pnl(bars[s], pos[s], 0.0) for s in UNIVERSE9}
            b_mk = basket(per_mk, tf); b_tk = basket(per_tk, tf); b_g = basket(per_g, tf)
            m = (b_mk.index >= "2020-01-01")
            s_mk = sh(b_mk[m], tf); s_tk = sh(b_tk[m], tf); s_g = sh(b_g[m], tf)
            yr = b_mk[m].groupby(b_mk[m].index.year).mean() * BPY[tf] * 100
            sy = pd.Series({s: per_mk[s][per_mk[s].index >= "2020-01-01"].mean() * (6 if tf == "4h" else 1) * BPY[tf] * 100 for s in UNIVERSE9})
            expo = float(np.mean([np.abs(pos[s][bars[s].index >= "2020-01-01"]).mean() for s in UNIVERSE9]))
            legs = float(np.mean([np.abs(np.diff(pos[s][bars[s].index >= "2020-01-01"])).sum() / max(1, (bars[s].index >= "2020-01-01").sum()) * BPY[tf] * (6 if tf == "4h" else 1) for s in UNIVERSE9]))
            # null: shift positions per symbol
            null = np.empty(N_NULL)
            for d in range(N_NULL):
                per_n = {}
                for s in UNIVERSE9:
                    n = len(pos[s]); k = int(rng.integers(30, max(31, n - 30)))
                    per_n[s] = pnl(bars[s], np.roll(pos[s], k), MAKER)
                bn = basket(per_n, tf); null[d] = sh(bn[bn.index >= "2020-01-01"], tf)
            p = float((null >= s_mk).mean())
            # W1 independence: W1 segment P&L accrues over (ts+4h, ts+28h] -> align on the accrual day (ts + 1 day); weekly on the Monday key
            w1a = w1.copy(); w1a.index = w1a.index + pd.Timedelta(days=1)
            if tf == "1W":
                w1c = w1a.groupby(w1a.index - pd.to_timedelta(w1a.index.weekday, unit="D")).sum()
                bmk = b_mk[m].copy(); bmk.index = bmk.index - pd.to_timedelta(bmk.index.weekday, unit="D"); bmk = bmk.groupby(level=0).sum()
            else:
                w1c = w1a; bmk = b_mk[m]
            al = bmk.reindex(w1c.index).dropna(); wa = w1c.reindex(al.index)
            corr = float(np.corrcoef(al, wa)[0, 1]) if len(al) > 50 and al.std() > 0 else np.nan
            al0 = b_mk[m].reindex(w1.index).dropna(); wa0 = w1.reindex(al0.index)
            corr_lag0 = float(np.corrcoef(al0, wa0)[0, 1]) if tf != "1W" and len(al0) > 50 and al0.std() > 0 else np.nan
            q = 0.05; wb = wa <= wa.quantile(q); cb = al <= al.quantile(q)
            co = float((wb & cb).sum() / max(1, wb.sum()) / q) if len(al) > 50 else np.nan
            rows.append(dict(tf=tf, family=fam, arm=name, sharpe_gross=s_g, sharpe_maker=s_mk, sharpe_taker=s_tk, ann_maker_pct=float(b_mk[m].mean() * BPY[tf] * 100),
                             exposure=expo, legs_per_year=legs, null_p50=float(np.median(null)), null_p95=float(np.percentile(null, 95)), p_null=p,
                             years_pos=int((yr > 0).sum()), n_years=len(yr), syms_pos=int((sy > 0).sum()), corr_w1=corr, corr_w1_lag0=corr_lag0, tail_cooc=co,
                             yearly=" ".join(f"{y}:{v:+.1f}" for y, v in yr.items())))
            print(f"{tf:3s} {name:24s} gross {s_g:+.2f} maker {s_mk:+.2f} taker {s_tk:+.2f} null95 {np.percentile(null,95):+.2f} p {p:.3f} yrs {int((yr>0).sum())}/{len(yr)} syms {int((sy>0).sum())} corrW1 {corr:+.2f} [{time.time()-t0:.0f}s]", flush=True)
    D = pd.DataFrame(rows)
    nfam = D.groupby(["tf", "family"]).arm.transform("count")
    D["alpha_family"] = 0.05 / nfam
    D["econ_gate"] = (D.sharpe_maker > 0.5) & (D.p_null < D.alpha_family) & (D.years_pos >= 4) & (D.syms_pos >= 6)
    D["indep_gate"] = D.econ_gate & (D.corr_w1 < 0.5) & (D.tail_cooc < 2.0)
    D["redundant"] = D.econ_gate & ~D.indep_gate
    D.to_csv(REP / "rl1_p1_cells.tsv", sep="\t", index=False, float_format="%.4f")
    write(D)


def write(D):
    def md(df, nd=2):
        cols = list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in df.iterrows():
            out.append("| " + " | ".join((f"{v:.{nd}f}" if isinstance(v, float) else str(v)) for v in r.tolist()) + " |")
        return "\n".join(out)
    cols = ["tf", "family", "arm", "sharpe_gross", "sharpe_maker", "sharpe_taker", "ann_maker_pct", "exposure", "legs_per_year", "null_p95", "p_null", "alpha_family", "years_pos", "syms_pos", "corr_w1", "corr_w1_lag0", "tail_cooc", "econ_gate", "indep_gate", "redundant"]
    L = ["# rulelib_htf1 P1 — 規則庫 60 cells（U9 × 4h / 1D / 1W；零訓練）", "",
         "會計：bar t 收盤確認 → 作用於 t→t+1 收盤報酬；|Δpos| × maker 2 / taker 7 bps；basket 逐日（4h 加總、1W 逐週）跨幣等權；統計窗 2020-01→2024-12。"
         f"null = 倉位序列逐幣 circular shift（≥30 bar）{N_NULL} 抽；α_family = 0.05 / 家族臂數；econ gate = maker Sharpe > 0.5 ∧ p < α_family ∧ 年 ≥ 4/5 ∧ 幣 ≥ 6/9；indep gate = econ ∧ corr(W1) < 0.5 ∧ 尾部共現 < 2×。W1 對齊：段損益歸屬 ts+1 日（`corr_w1`），`corr_w1_lag0` 為未對齊讀數（儀器記錄）。", "",
         f"- econ gate：**{int(D.econ_gate.sum())}/60**；indep gate：**{int(D.indep_gate.sum())}/60**；冗餘（econ 過、與 W1 相關 ≥ 0.5 或尾部共現 ≥ 2）：{int(D.redundant.sum())}", ""]
    for tf in TFS:
        L += [f"## {tf}", "", md(D[D.tf == tf][cols]), "", "逐年（maker 年化 %）：", "", md(D[D.tf == tf][["arm", "yearly"]]), ""]
    (REP / "rl1_p1_replay.md").write_text("\n".join(L))
    print(f"econ {int(D.econ_gate.sum())}/60 indep {int(D.indep_gate.sum())}/60 redundant {int(D.redundant.sum())}")


if __name__ == "__main__":
    main()
