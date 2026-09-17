"""rulelib_htf1 P7 supplement (record-level, not new gated cells): the volume-gate control is unbalanced — volume z is
right-skewed, so z>0 covers ~35% of bars and z<0 ~62%, and the two gate arms are not complementary halves.
(1) bar coverage and per-exposure gross return for hi / lo / REF;
(2) a balanced median-split control (z above / below its rolling median → 50/50) — does the conditionality survive?
(3) a realised-vol median split as the attribution control (is volume just a vol proxy?);
(4) tsmom_volsize decomposition: exposure, realized vol, ann gross vs REF.
Writes reports/rl1_p7_supp.tsv. Zero RL / training / frozen read."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import load_4h, resample, pnl, w1_daily, UNIVERSE9, REP, MAKER, TAKER   # noqa: E402
from tools.well_gen.wf1_run import sharpe                                                               # noqa: E402
from tools.well_gen.rl1_p7_volume import basket, volz, tsmom, cooc, STAT0, BAR_H, TSMOM_H, VOLZ_BARS, N_NULL, SEED   # noqa: E402,F401


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED + 1)                                  # noqa: F841
    raw = {s: load_4h(s) for s in UNIVERSE9}
    w1 = w1_daily(); w1a = w1.copy(); w1a.index = w1a.index + pd.Timedelta(days=1); w1a = w1a[w1a.index >= STAT0]
    rows = []
    for tf in ("4h", "1D"):
        bars = {s: (raw[s] if tf == "4h" else resample(raw[s], tf)) for s in UNIVERSE9}
        Lb = int(round(TSMOM_H / BAR_H[tf]))
        arms = {}
        cov = {}
        for s in UNIVERSE9:
            C = bars[s].c.to_numpy(float); V = bars[s].v.to_numpy(float)
            base = tsmom(C, Lb); z = np.nan_to_num(volz(V)); warm = max(60, Lb, VOLZ_BARS)
            zs = pd.Series(volz(V))
            med = zs.rolling(VOLZ_BARS).median().to_numpy()                      # balanced split: 50/50 by construction
            st = bars[s].index >= STAT0
            r1 = np.concatenate([[0.0], np.diff(np.log(C))])
            rv = pd.Series(r1).rolling(VOLZ_BARS).std()
            rvz = ((rv - rv.rolling(VOLZ_BARS).mean()) / rv.rolling(VOLZ_BARS).std().replace(0, np.nan)).to_numpy()
            rvmed = pd.Series(rvz).rolling(VOLZ_BARS).median().to_numpy()
            drv = np.nan_to_num(rvz - rvmed)
            cov.setdefault("corr_volz_rvz", []).append(float(pd.Series(zs.to_numpy()).corr(pd.Series(rvz))))
            defs = dict(REF=base,
                        gate_hi=np.where(z > 0, base, 0.0), gate_lo=np.where(z < 0, base, 0.0),
                        med_hi=np.where(np.nan_to_num(zs.to_numpy() - med) > 0, base, 0.0),
                        med_lo=np.where(np.nan_to_num(zs.to_numpy() - med) < 0, base, 0.0),
                        rv_hi=np.where(drv > 0, base, 0.0), rv_lo=np.where(drv < 0, base, 0.0),
                        volsize=base * np.clip(z, 0.25, 1.5))
            for k, p in defs.items():
                p = np.asarray(p, float).copy(); p[:warm] = 0.0
                arms.setdefault(k, {})[s] = p
            cov.setdefault("z>0", []).append(float((z[st] > 0).mean()))
            cov.setdefault("z<0", []).append(float((z[st] < 0).mean()))
            cov.setdefault("z>med", []).append(float((np.nan_to_num(zs.to_numpy() - med)[st] > 0).mean()))
        ref_g = sharpe(basket({s: pnl(bars[s], arms["REF"][s], 0.0) for s in UNIVERSE9}, tf).pipe(lambda x: x[x.index >= STAT0]), 365)
        ref_m = sharpe(basket({s: pnl(bars[s], arms["REF"][s], MAKER) for s in UNIVERSE9}, tf).pipe(lambda x: x[x.index >= STAT0]), 365)
        for k, pos in arms.items():
            b_g = basket({s: pnl(bars[s], pos[s], 0.0) for s in UNIVERSE9}, tf); b_g = b_g[b_g.index >= STAT0]
            b_m = basket({s: pnl(bars[s], pos[s], MAKER) for s in UNIVERSE9}, tf); b_m = b_m[b_m.index >= STAT0]
            b_t = basket({s: pnl(bars[s], pos[s], TAKER) for s in UNIVERSE9}, tf); b_t = b_t[b_t.index >= STAT0]
            st = {s: (bars[s].index >= STAT0) for s in UNIVERSE9}
            expo = float(np.mean([np.abs(pos[s][st[s]]).mean() for s in UNIVERSE9]))
            legs = float(np.mean([np.abs(np.diff(pos[s][st[s]])).sum() / max(1, st[s].sum()) * (365 * 24 / BAR_H[tf]) for s in UNIVERSE9]))
            rows.append(dict(tf=tf, arm=k, sharpe_gross=sharpe(b_g, 365), sharpe_maker=sharpe(b_m, 365), sharpe_taker=sharpe(b_t, 365),
                             ann_gross_pct=float(b_g.mean() * 365 * 100), ann_gross_per_expo=float(b_g.mean() * 365 * 100 / max(expo, 1e-9)),
                             exposure=expo, legs_per_year=legs, vol_ann_pct=float(b_m.std() * np.sqrt(365) * 100),
                             d_gross_vs_ref=sharpe(b_g, 365) - ref_g, d_maker_vs_ref=sharpe(b_m, 365) - ref_m,
                             corr_w1=float(np.corrcoef(b_m.reindex(w1a.index).dropna(), w1a.reindex(b_m.reindex(w1a.index).dropna().index))[0, 1]),
                             tail_cooc=cooc(b_m, w1a, 0.05)))
            print(f"  {tf:3s} {k:8s} gross {rows[-1]['sharpe_gross']:+.3f} maker {rows[-1]['sharpe_maker']:+.3f} taker {rows[-1]['sharpe_taker']:+.3f} expo {expo:.3f} legs {legs:6.0f} annG {rows[-1]['ann_gross_pct']:6.1f}% annG/expo {rows[-1]['ann_gross_per_expo']:6.1f}% dG {rows[-1]['d_gross_vs_ref']:+.3f} dM {rows[-1]['d_maker_vs_ref']:+.3f} [{time.time()-t0:.0f}s]", flush=True)
        print(f"  {tf} bar coverage: z>0 {np.mean(cov['z>0']):.3f}  z<0 {np.mean(cov['z<0']):.3f}  z>rolling-median {np.mean(cov['z>med']):.3f} | corr(volume z, realised-vol z) per-symbol mean {np.mean(cov['corr_volz_rvz']):.3f}", flush=True)
        rows.append(dict(tf=tf, arm="coverage", exposure=float(np.mean(cov["z>0"])), ann_gross_pct=float(np.mean(cov["z<0"])),
                         ann_gross_per_expo=float(np.mean(cov["z>med"])), vol_ann_pct=float(np.mean(cov["corr_volz_rvz"]))))
    pd.DataFrame(rows).to_csv(REP / "rl1_p7_supp.tsv", sep="\t", index=False, float_format="%.4f"); print("tsv written")


if __name__ == "__main__":
    main()
