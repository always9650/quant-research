"""rulelib_htf1 P2 — MACD family (article "crypto阿鬼" Binance Square 24448250921585 vs W1): 3 arms x 2 param sets x 4h / 1D / 1W x U9 = 18 cells.
Arms: macd_zero = sign(DIF) (1st-order momentum, always-in); macd_cross = sign(DIF - DEA) (2nd-order, golden/death cross, always-in);
macd_gated = article rule: cross only counts when on the same side of the zero line (sign(DIF) == sign(hist)), else flat.
Same accounting / shift null / family alpha / W1 independence as rl1_p1_replay (frozen spec: autoresearch/rulelib_htf1/design.md).
Writes reports/rl1_p2_macd.md, rl1_p2_macd_cells.tsv. Zero RL / training / frozen read (dev < 2024-12-11)."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import (load_4h, resample, pnl, w1_daily, TFS, UNIVERSE9, REP, MAKER, TAKER, sharpe)   # noqa: E402
from tools.well_gen.rl1_p1_replay import basket, sh, N_NULL, BPY                                                       # noqa: E402

SEED = 20260916
PARAM_SETS = {"12/26/9": (12, 26, 9), "24/52/18": (24, 52, 18)}
ARMS = [("MACD", arm, ps) for arm in ("macd_zero", "macd_cross", "macd_gated") for ps in PARAM_SETS]


def macd(C: np.ndarray, fast: int, slow: int, sig: int):
    s = pd.Series(C)
    dif = s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
    dea = dif.ewm(span=sig, adjust=False).mean()
    return dif.to_numpy(), (dif - dea).to_numpy()


def macd_positions(bars: pd.DataFrame, arm: str, ps: str) -> np.ndarray:
    C = bars.c.to_numpy(float); dif, hist = macd(C, *PARAM_SETS[ps])
    if arm == "macd_zero":
        pos = np.sign(dif)
    elif arm == "macd_cross":
        pos = np.sign(hist)
    elif arm == "macd_gated":
        pos = np.where(np.sign(dif) == np.sign(hist), np.sign(dif), 0.0)
    else:
        raise ValueError(arm)
    pos = np.nan_to_num(np.asarray(pos, float)); pos[:60] = 0.0            # scanner warm-up convention (60 TF bars)
    return pos


def main():
    t0 = time.time(); REP.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    raw = {s: load_4h(s) for s in UNIVERSE9}
    w1 = w1_daily()
    rows = []
    for tf in TFS:
        bars = {s: resample(raw[s], tf) for s in UNIVERSE9}
        for fam, arm, ps in ARMS:
            name = f"{fam}:{arm}({ps})"
            pos = {s: macd_positions(bars[s], arm, ps) for s in UNIVERSE9}
            per_mk = {s: pnl(bars[s], pos[s], MAKER) for s in UNIVERSE9}; per_tk = {s: pnl(bars[s], pos[s], TAKER) for s in UNIVERSE9}
            per_g = {s: pnl(bars[s], pos[s], 0.0) for s in UNIVERSE9}
            b_mk = basket(per_mk, tf); b_tk = basket(per_tk, tf); b_g = basket(per_g, tf)
            m = (b_mk.index >= "2020-01-01")
            s_mk = sh(b_mk[m], tf); s_tk = sh(b_tk[m], tf); s_g = sh(b_g[m], tf)
            yr = b_mk[m].groupby(b_mk[m].index.year).mean() * BPY[tf] * 100
            sy = pd.Series({s: per_mk[s][per_mk[s].index >= "2020-01-01"].mean() * (6 if tf == "4h" else 1) * BPY[tf] * 100 for s in UNIVERSE9})
            expo = float(np.mean([np.abs(pos[s][bars[s].index >= "2020-01-01"]).mean() for s in UNIVERSE9]))
            legs = float(np.mean([np.abs(np.diff(pos[s][bars[s].index >= "2020-01-01"])).sum() / max(1, (bars[s].index >= "2020-01-01").sum()) * BPY[tf] * (6 if tf == "4h" else 1) for s in UNIVERSE9]))
            null = np.empty(N_NULL)
            for d in range(N_NULL):
                per_n = {}
                for s in UNIVERSE9:
                    n = len(pos[s]); k = int(rng.integers(30, max(31, n - 30)))
                    per_n[s] = pnl(bars[s], np.roll(pos[s], k), MAKER)
                bn = basket(per_n, tf); null[d] = sh(bn[bn.index >= "2020-01-01"], tf)
            p = float((null >= s_mk).mean())
            w1a = w1.copy(); w1a.index = w1a.index + pd.Timedelta(days=1)
            if tf == "1W":
                w1c = w1a.groupby(w1a.index - pd.to_timedelta(w1a.index.weekday, unit="D")).sum()
                bmk = b_mk[m].copy(); bmk.index = bmk.index - pd.to_timedelta(bmk.index.weekday, unit="D"); bmk = bmk.groupby(level=0).sum()
            else:
                w1c = w1a; bmk = b_mk[m]
            al = bmk.reindex(w1c.index).dropna(); wa = w1c.reindex(al.index)
            corr = float(np.corrcoef(al, wa)[0, 1]) if len(al) > 50 and al.std() > 0 else np.nan
            q = 0.05; wb = wa <= wa.quantile(q); cb = al <= al.quantile(q)
            co = float((wb & cb).sum() / max(1, wb.sum()) / q) if len(al) > 50 else np.nan
            rows.append(dict(tf=tf, family=fam, arm=name, sharpe_gross=s_g, sharpe_maker=s_mk, sharpe_taker=s_tk, ann_maker_pct=float(b_mk[m].mean() * BPY[tf] * 100),
                             exposure=expo, legs_per_year=legs, null_p50=float(np.median(null)), null_p95=float(np.percentile(null, 95)), p_null=p,
                             years_pos=int((yr > 0).sum()), n_years=len(yr), syms_pos=int((sy > 0).sum()), corr_w1=corr, tail_cooc=co,
                             yearly=" ".join(f"{y}:{v:+.1f}" for y, v in yr.items())))
            print(f"{tf:3s} {name:26s} gross {s_g:+.2f} maker {s_mk:+.2f} taker {s_tk:+.2f} legs/yr {legs:6.0f} null95 {np.percentile(null,95):+.2f} p {p:.3f} yrs {int((yr>0).sum())}/{len(yr)} syms {int((sy>0).sum())} corrW1 {corr:+.2f} cooc {co:.1f} [{time.time()-t0:.0f}s]", flush=True)
    D = pd.DataFrame(rows)
    D["alpha_family"] = 0.05 / D.groupby(["tf", "family"]).arm.transform("count")
    D["econ_gate"] = (D.sharpe_maker > 0.5) & (D.p_null < D.alpha_family) & (D.years_pos >= 4) & (D.syms_pos >= 6)
    D["indep_gate"] = D.econ_gate & (D.corr_w1 < 0.5) & (D.tail_cooc < 2.0)
    D["redundant"] = D.econ_gate & ~D.indep_gate
    D.to_csv(REP / "rl1_p2_macd_cells.tsv", sep="\t", index=False, float_format="%.4f")
    print(f"econ {int(D.econ_gate.sum())}/{len(D)} indep {int(D.indep_gate.sum())}/{len(D)} redundant {int(D.redundant.sum())}")


if __name__ == "__main__":
    main()
