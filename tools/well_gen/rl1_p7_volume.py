"""rulelib_htf1 P7 — volume-modulated trend arms (spec: design.md §P7, pre-registered).
VOL_KERNEL: obv_slope(L) / mfi_50(14) / mfi_50->168h / cmf(20) / cmf->168h / vwap_dist(L) / vw_mom(L), L in {168,336,720}h.
VOL_MOD: tsmom(168h) gated on volume z(240 bar) > 0 and the z < 0 control, plus volume-z sizing. REF: tsmom(168h).
Accounting / shift null / W1 independence as P1 (indep corr threshold 0.3, with the 0.5 reading recorded too).
Writes reports/rl1_p7_volume.tsv. Zero RL / training / frozen read (dev < 2024-12-11)."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import load_4h, resample, pnl, w1_daily, UNIVERSE9, REP, MAKER, TAKER   # noqa: E402
from tools.well_gen.wf1_run import sharpe                                                               # noqa: E402

SEED = 20260917; N_NULL = 400; STAT0 = pd.Timestamp("2020-01-01")
BAR_H = {"4h": 4.0, "1D": 24.0}
LS = [168, 336, 720]; VOLZ_BARS = 240; TSMOM_H = 168


# ───────────────────────── volume kernels ─────────────────────────
def obv(C, V):
    return np.cumsum(np.sign(np.concatenate([[0.0], np.diff(C)])) * V)


def mfi(H, L, C, V, n):
    tp = (H + L + C) / 3.0; rmf = tp * V
    up = np.where(np.concatenate([[0.0], np.diff(tp)]) > 0, rmf, 0.0)
    dn = np.where(np.concatenate([[0.0], np.diff(tp)]) < 0, rmf, 0.0)
    ps = pd.Series(up).rolling(n).sum().to_numpy(); ns = pd.Series(dn).rolling(n).sum().to_numpy()
    return 100.0 - 100.0 / (1.0 + ps / np.maximum(ns, 1e-12))


def cmf(H, L, C, V, n):
    rng = np.maximum(H - L, 1e-12)
    mfv = ((C - L) - (H - C)) / rng * V
    return (pd.Series(mfv).rolling(n).sum() / pd.Series(V).rolling(n).sum().replace(0, np.nan)).to_numpy()


def vwap_dist(H, L, C, V, n):
    tp = (H + L + C) / 3.0
    vw = (pd.Series(tp * V).rolling(n).sum() / pd.Series(V).rolling(n).sum().replace(0, np.nan)).to_numpy()
    return C - vw


def vw_mom(C, V, n):
    r = np.concatenate([[0.0], np.diff(np.log(C))])
    num = pd.Series(V * r).rolling(n).sum().to_numpy(); den = pd.Series(V).rolling(n).sum().to_numpy()
    return num / np.maximum(den, 1e-12)


def volz(V, n=VOLZ_BARS):
    s = pd.Series(V); return ((s - s.rolling(n).mean()) / s.rolling(n).std().replace(0, np.nan)).to_numpy()


def tsmom(C, Lb):
    n = len(C); r = np.zeros(n); r[Lb:] = C[Lb:] / C[:-Lb] - 1.0
    return np.sign(r)


def positions(bars: pd.DataFrame, arm: str, bar_h: float) -> np.ndarray:
    H, L, C, V = (bars[k].to_numpy(float) for k in ("h", "l", "c", "v"))
    n = len(C); b = lambda hours: int(round(hours / bar_h))                                  # noqa: E731
    Lb_ts = b(TSMOM_H); warm = max(60, Lb_ts)
    if arm.startswith("obv_slope"):
        Lb = b(int(arm.split("(")[1][:-2])); o = obv(C, V)
        pos = np.zeros(n); pos[Lb:] = np.sign(o[Lb:] - o[:-Lb]); warm = max(60, Lb)
    elif arm.startswith("mfi_50"):
        nn = 14 if "(14)" in arm else b(168)
        pos = np.sign(np.nan_to_num(mfi(H, L, C, V, nn) - 50.0)); warm = max(60, nn)
    elif arm.startswith("cmf"):
        nn = 20 if "(20)" in arm else b(168)
        pos = np.sign(np.nan_to_num(cmf(H, L, C, V, nn))); warm = max(60, nn)
    elif arm.startswith("vwap_dist"):
        nn = b(int(arm.split("(")[1][:-2]))
        pos = np.sign(np.nan_to_num(vwap_dist(H, L, C, V, nn))); warm = max(60, nn)
    elif arm.startswith("vw_mom"):
        nn = b(int(arm.split("(")[1][:-2]))
        pos = np.sign(np.nan_to_num(vw_mom(C, V, nn))); warm = max(60, nn)
    elif arm in ("tsmom_volgate_hi", "tsmom_volgate_lo", "tsmom_volsize"):
        base = tsmom(C, Lb_ts); z = volz(V); warm = max(60, Lb_ts, VOLZ_BARS)
        if arm == "tsmom_volgate_hi":
            pos = np.where(np.nan_to_num(z) > 0, base, 0.0)
        elif arm == "tsmom_volgate_lo":
            pos = np.where(np.nan_to_num(z) < 0, base, 0.0)
        else:
            pos = base * np.clip(np.nan_to_num(z), 0.25, 1.5)
    elif arm == "tsmom(168h)":
        pos = tsmom(C, Lb_ts)
    else:
        raise ValueError(arm)
    pos = np.nan_to_num(np.asarray(pos, float)); pos[:warm] = 0.0
    return pos


ARMS = ([("VOL_KERNEL", f"obv_slope({L}h)") for L in LS] + [("VOL_KERNEL", "mfi_50(14)"), ("VOL_KERNEL", "mfi_50->168h"),
        ("VOL_KERNEL", "cmf(20)"), ("VOL_KERNEL", "cmf->168h")] + [("VOL_KERNEL", f"vwap_dist({L}h)") for L in LS]
        + [("VOL_KERNEL", f"vw_mom({L}h)") for L in LS]
        + [("VOL_MOD", a) for a in ("tsmom_volgate_hi", "tsmom_volgate_lo", "tsmom_volsize")] + [("REF", "tsmom(168h)")])
NFAM = {"VOL_KERNEL": 13, "VOL_MOD": 3, "REF": 1}


def basket(per: dict[str, pd.Series], tf: str) -> pd.Series:
    if tf == "4h":
        per = {s: x.groupby(x.index.floor("D")).sum() for s, x in per.items()}
    return pd.concat(per, axis=1).mean(axis=1).sort_index()


def cooc(x: pd.Series, w: pd.Series, q: float) -> float:
    al = x.reindex(w.index).dropna(); wa = w.reindex(al.index)
    if len(al) < 50:
        return np.nan
    return float(((al <= al.quantile(q)) & (wa <= wa.quantile(q))).sum() / max(1, (wa <= wa.quantile(q)).sum()) / q)


def main():
    t0 = time.time(); REP.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    raw = {s: load_4h(s) for s in UNIVERSE9}
    w1 = w1_daily(); w1a = w1.copy(); w1a.index = w1a.index + pd.Timedelta(days=1); w1a = w1a[w1a.index >= STAT0]
    rows = []
    for tf in ("4h", "1D"):
        bars = {s: (raw[s] if tf == "4h" else resample(raw[s], tf)) for s in UNIVERSE9}
        bar_h = BAR_H[tf]
        for fam, arm in ARMS:
            pos = {s: positions(bars[s], arm, bar_h) for s in UNIVERSE9}
            b_mk = basket({s: pnl(bars[s], pos[s], MAKER) for s in UNIVERSE9}, tf)
            b_g = basket({s: pnl(bars[s], pos[s], 0.0) for s in UNIVERSE9}, tf)
            b_tk = basket({s: pnl(bars[s], pos[s], TAKER) for s in UNIVERSE9}, tf)
            per_mk = {s: pnl(bars[s], pos[s], MAKER) for s in UNIVERSE9}
            m = b_mk.index >= STAT0; x = b_mk[m]
            s_mk = sharpe(x, 365)
            yr = x.groupby(x.index.year).mean() * 365 * 100
            ysh = x.groupby(x.index.year).apply(lambda z: sharpe(z, 365))
            sy = pd.Series({s: per_mk[s][per_mk[s].index >= STAT0].mean() for s in UNIVERSE9})
            st = {s: (bars[s].index >= STAT0) for s in UNIVERSE9}
            expo = float(np.mean([np.abs(pos[s][st[s]]).mean() for s in UNIVERSE9]))
            legs = float(np.mean([np.abs(np.diff(pos[s][st[s]])).sum() / max(1, st[s].sum()) * (365 * 24 / bar_h) for s in UNIVERSE9]))
            null = np.empty(N_NULL)
            for d in range(N_NULL):
                per_n = {}
                for s in UNIVERSE9:
                    nn = len(pos[s]); per_n[s] = pnl(bars[s], np.roll(pos[s], int(rng.integers(30, nn - 30))), MAKER)
                bn = basket(per_n, tf); null[d] = sharpe(bn[bn.index >= STAT0], 365)
            al = x.reindex(w1a.index).dropna(); wa = w1a.reindex(al.index)
            o = dict(tf=tf, family=fam, arm=arm, sharpe_gross=sharpe(b_g[b_g.index >= STAT0], 365), sharpe_maker=s_mk,
                     sharpe_taker=sharpe(b_tk[b_tk.index >= STAT0], 365), ann_maker_pct=float(x.mean() * 365 * 100),
                     exposure=expo, legs_per_year=legs, null_p50=float(np.median(null)), null_p95=float(np.percentile(null, 95)),
                     p_null=float((null >= s_mk).mean()), years_pos=int((yr > 0).sum()), n_years=len(yr),
                     min_year_sharpe=float(ysh.min()), syms_pos=int((sy > 0).sum()),
                     corr_w1=float(np.corrcoef(al, wa)[0, 1]) if len(al) > 50 else np.nan,
                     tail_cooc=cooc(x, w1a, 0.05), tail_cooc10=cooc(x, w1a, 0.10), n_arms_family=NFAM[fam],
                     yearly=" ".join(f"{y}:{v:+.1f}" for y, v in yr.items()))
            rows.append(o)
            print(f"{tf:3s} {fam:10s} {arm:20s} gross {o['sharpe_gross']:+.2f} maker {s_mk:+.2f} taker {o['sharpe_taker']:+.2f} expo {expo:.2f} legs {legs:6.0f} null95 {o['null_p95']:+.2f} p {o['p_null']:.3f} yrs {o['years_pos']}/5 syms {o['syms_pos']} corrW1 {o['corr_w1']:+.2f} cooc {o['tail_cooc']:4.1f} [{time.time()-t0:.0f}s]", flush=True)
    D = pd.DataFrame(rows)
    D["alpha_family"] = 0.05 / D.n_arms_family
    D["econ_gate"] = (D.sharpe_maker > 0.5) & (D.p_null < D.alpha_family) & (D.years_pos >= 4) & (D.syms_pos >= 6) & (D.family != "REF")
    D["indep_gate"] = D.econ_gate & (D.corr_w1 < 0.3) & (D.tail_cooc < 2.0)
    D["indep_gate_corr05"] = D.econ_gate & (D.corr_w1 < 0.5) & (D.tail_cooc < 2.0)
    D["redundant"] = D.econ_gate & ~D.indep_gate_corr05
    for tf in ("4h", "1D"):
        ref = D[(D.tf == tf) & (D.family == "REF")].sharpe_maker.iloc[0]
        D.loc[D.tf == tf, "d_sharpe_vs_ref"] = D.loc[D.tf == tf, "sharpe_maker"] - ref
    D.to_csv(REP / "rl1_p7_volume.tsv", sep="\t", index=False, float_format="%.4f")
    print(f"cells {len(D)-2} (+2 REF) econ {int(D.econ_gate.sum())} indep@0.3 {int(D.indep_gate.sum())} indep@0.5 {int(D.indep_gate_corr05.sum())} redundant {int(D.redundant.sum())}")
    print("tsv written")


if __name__ == "__main__":
    main()
