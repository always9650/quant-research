"""rulelib_htf1 P7 supplement 2 (record-level): is the volume-median split of TSMOM(168h) informative?
Test statistic = gross Sharpe(hi) - gross Sharpe(lo) for a 50/50 median split of the conditioning variable.
Null = circular shift of the GATE MASK per symbol (the trend positions and the returns stay put), 300 draws —
this isolates "does the gate line up with the good bars" from "does the trend carrier make money".
Run for the volume-z split and the realised-vol-z split. Writes reports/rl1_p7_gatenull.tsv."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import load_4h, resample, pnl, UNIVERSE9, REP, MAKER   # noqa: E402
from tools.well_gen.wf1_run import sharpe                                              # noqa: E402
from tools.well_gen.rl1_p7_volume import basket, volz, tsmom, STAT0, BAR_H, TSMOM_H, VOLZ_BARS   # noqa: E402

N_GNULL = 300; SEED = 20260917


def split_stat(bars, base, mask, tf, cost):
    hi = {s: pnl(bars[s], base[s] * mask[s], cost) for s in UNIVERSE9}
    lo = {s: pnl(bars[s], base[s] * (1.0 - mask[s]), cost) for s in UNIVERSE9}
    bh = basket(hi, tf); bl = basket(lo, tf)
    return sharpe(bh[bh.index >= STAT0], 365) - sharpe(bl[bl.index >= STAT0], 365)


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    raw = {s: load_4h(s) for s in UNIVERSE9}; rows = []
    for tf in ("4h", "1D"):
        bars = {s: (raw[s] if tf == "4h" else resample(raw[s], tf)) for s in UNIVERSE9}
        Lb = int(round(TSMOM_H / BAR_H[tf])); warm = max(60, Lb, 2 * VOLZ_BARS)
        base, masks = {}, {"volume_z": {}, "realised_vol_z": {}}
        for s in UNIVERSE9:
            C = bars[s].c.to_numpy(float); V = bars[s].v.to_numpy(float)
            p = tsmom(C, Lb); p[:warm] = 0.0; base[s] = p
            zs = pd.Series(volz(V))
            r1 = np.concatenate([[0.0], np.diff(np.log(C))]); rv = pd.Series(r1).rolling(VOLZ_BARS).std()
            rvz = (rv - rv.rolling(VOLZ_BARS).mean()) / rv.rolling(VOLZ_BARS).std().replace(0, np.nan)
            for nm, ser in (("volume_z", zs), ("realised_vol_z", rvz)):
                d = np.nan_to_num(ser.to_numpy() - ser.rolling(VOLZ_BARS).median().to_numpy())
                masks[nm][s] = (d > 0).astype(float)
        for nm in ("volume_z", "realised_vol_z"):
            act = split_stat(bars, base, masks[nm], tf, 0.0)
            act_mk = split_stat(bars, base, masks[nm], tf, MAKER)
            null = np.empty(N_GNULL)
            for d in range(N_GNULL):
                mn = {s: np.roll(masks[nm][s], int(rng.integers(30, len(base[s]) - 30))) for s in UNIVERSE9}
                null[d] = split_stat(bars, base, mn, tf, 0.0)
            p = float((null >= act).mean())
            rows.append(dict(tf=tf, gate=nm, d_sharpe_gross=act, d_sharpe_maker=act_mk, null_p50=float(np.median(null)),
                             null_p95=float(np.percentile(null, 95)), p_gate_null=p, n_draws=N_GNULL))
            print(f"  {tf:3s} {nm:14s} Δgross(hi−lo) {act:+.3f} (maker {act_mk:+.3f})  gate-shift null p50 {np.median(null):+.3f} p95 {np.percentile(null,95):+.3f}  p {p:.4f} [{time.time()-t0:.0f}s]", flush=True)
    pd.DataFrame(rows).to_csv(REP / "rl1_p7_gatenull.tsv", sep="\t", index=False, float_format="%.4f"); print("tsv written")


if __name__ == "__main__":
    main()
