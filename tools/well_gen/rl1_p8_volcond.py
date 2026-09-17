"""rulelib_htf1 P8 — pre-registered replication of the P7 high-volume conditionality (spec: design.md §P8).
Family S (split): 5 carriers x {volume_z (test), rv_z, absr_z, volume_z_lag30 (controls)} x {4h, 1D}; statistic =
delta gross Sharpe (high half - low half) of a 50/50 rolling-median split; null = circular shift of the CONDITION MASK.
Mechanism decomposition per half: hit rate of sign(pos_t)*sign(r_{t+1}) and mean |r_{t+1}|.
Family H (harvest): always-in weights clip(1+a*z,0,2) for a in {0.3,0.5} and a 1.5/0.5 binary tilt; statistic =
net maker Sharpe minus the same-warm-up unweighted carrier; null = circular shift of the WEIGHT series.
All arms share warm-up max(60, L_bars, 480). Writes reports/rl1_p8_volcond.tsv. Zero RL / training / frozen read."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import load_4h, resample, pnl, w1_daily, rule_positions, UNIVERSE9, REP, MAKER, TAKER   # noqa: E402
from tools.well_gen.wf1_run import sharpe                                                                              # noqa: E402
from tools.well_gen.rl1_p2_macd import macd                                                                            # noqa: E402
from tools.well_gen.rl1_p7_volume import basket, cooc                                                                  # noqa: E402

SEED = 20260918; N_NULL = 400; STAT0 = pd.Timestamp("2020-01-01")
BAR_H = {"4h": 4.0, "1D": 24.0}; ZW = 240
CARRIERS = ["tsmom168", "tsmom336", "tsmom720", "macd_ema168", "donch20"]
CONDS = ["volume_z", "rv_z", "absr_z", "volume_z_lag30"]
MAPS = ["lin03", "lin05", "bin"]


def carrier_pos(bars: pd.DataFrame, name: str, bar_h: float):
    C = bars.c.to_numpy(float); n = len(C)
    if name.startswith("tsmom"):
        Lb = int(round(int(name[5:]) / bar_h))
        r = np.zeros(n); r[Lb:] = C[Lb:] / C[:-Lb] - 1.0
        return np.sign(r), Lb
    if name == "macd_ema168":
        k = 168 / (28.6 * bar_h); f, s, g = max(2, round(12 * k)), max(3, round(26 * k)), max(2, round(9 * k))
        dif, _ = macd(C, f, s, g)
        return np.nan_to_num(np.sign(dif)), 3 * s
    if name == "donch20":
        return rule_positions(bars, "BREAKOUT", "donch", 20), 60
    raise ValueError(name)


def zscore(x: pd.Series, w=ZW):
    return ((x - x.rolling(w).mean()) / x.rolling(w).std().replace(0, np.nan))


def conditioners(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    C = bars.c.to_numpy(float); V = bars.v.to_numpy(float)
    r1 = np.concatenate([[0.0], np.diff(np.log(C))])
    z = {"volume_z": zscore(pd.Series(V)),
         "rv_z": zscore(pd.Series(r1).rolling(ZW).std()),
         "absr_z": zscore(pd.Series(np.abs(r1))),
         "volume_z_lag30": zscore(pd.Series(V)).shift(30)}
    return {k: np.nan_to_num(v.to_numpy()) for k, v in z.items()}


def mask_of(zv: np.ndarray) -> np.ndarray:
    d = np.nan_to_num(zv - pd.Series(zv).rolling(ZW).median().to_numpy())
    return (d > 0).astype(float)


def weight_of(zv: np.ndarray, m: str) -> np.ndarray:
    if m == "lin03":
        return np.clip(1 + 0.3 * zv, 0, 2)
    if m == "lin05":
        return np.clip(1 + 0.5 * zv, 0, 2)
    return np.where(mask_of(zv) > 0, 1.5, 0.5)


def gsh(bars, pos, cost, tf):
    b = basket({s: pnl(bars[s], pos[s], cost) for s in UNIVERSE9}, tf)
    return sharpe(b[b.index >= STAT0], 365)


def hit_and_mag(bars, pos, mask):
    """direction accuracy and mean |forward return| on the bars the mask keeps (pos_t acts on r_{t+1})."""
    hits = mags = w = 0.0
    for s in UNIVERSE9:
        C = bars[s].c.to_numpy(float); r = np.concatenate([C[1:] / C[:-1] - 1.0, [0.0]])     # r_{t+1} aligned on t
        st = np.asarray(bars[s].index >= STAT0)
        sel = st & (mask[s] > 0) & (np.abs(pos[s]) > 0)
        if sel.sum() == 0:
            continue
        hits += float((np.sign(pos[s][sel]) * np.sign(r[sel]) > 0).sum()); mags += float(np.abs(r[sel]).sum()); w += float(sel.sum())
    return (hits / max(w, 1), mags / max(w, 1), int(w))


def main():
    t0 = time.time(); REP.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    raw = {s: load_4h(s) for s in UNIVERSE9}
    w1 = w1_daily(); w1a = w1.copy(); w1a.index = w1a.index + pd.Timedelta(days=1); w1a = w1a[w1a.index >= STAT0]
    rows = []
    for tf in ("4h", "1D"):
        bars = {s: (raw[s] if tf == "4h" else resample(raw[s], tf)) for s in UNIVERSE9}
        Z = {s: conditioners(bars[s]) for s in UNIVERSE9}
        for car in CARRIERS:
            base, Lb = {}, 0
            for s in UNIVERSE9:
                p, lb = carrier_pos(bars[s], car, BAR_H[tf]); Lb = max(Lb, lb); base[s] = np.asarray(p, float)
            warm = max(60, Lb, 2 * ZW)
            for s in UNIVERSE9:
                base[s] = base[s].copy(); base[s][:warm] = 0.0
            car_mk = gsh(bars, base, MAKER, tf); car_g = gsh(bars, base, 0.0, tf); car_tk = gsh(bars, base, TAKER, tf)
            car_legs = float(np.mean([np.abs(np.diff(base[s][np.asarray(bars[s].index >= STAT0)])).sum() / max(1, np.asarray(bars[s].index >= STAT0).sum()) * (365 * 24 / BAR_H[tf]) for s in UNIVERSE9]))
            # ---- family S ----
            for cond in CONDS:
                M = {s: mask_of(Z[s][cond]) for s in UNIVERSE9}
                hi = {s: base[s] * M[s] for s in UNIVERSE9}; lo = {s: base[s] * (1 - M[s]) for s in UNIVERSE9}
                d_g = gsh(bars, hi, 0.0, tf) - gsh(bars, lo, 0.0, tf)
                d_m = gsh(bars, hi, MAKER, tf) - gsh(bars, lo, MAKER, tf)
                null = np.empty(N_NULL)
                for i in range(N_NULL):
                    Mn = {s: np.roll(M[s], int(rng.integers(30, len(M[s]) - 30))) for s in UNIVERSE9}
                    null[i] = (gsh(bars, {s: base[s] * Mn[s] for s in UNIVERSE9}, 0.0, tf)
                               - gsh(bars, {s: base[s] * (1 - Mn[s]) for s in UNIVERSE9}, 0.0, tf))
                h_hi, m_hi, n_hi = hit_and_mag(bars, base, M)
                h_lo, m_lo, n_lo = hit_and_mag(bars, base, {s: 1 - M[s] for s in UNIVERSE9})
                rows.append(dict(tf=tf, family="S", carrier=car, cond=cond, arm=f"{car}|{cond}",
                                 sharpe_hi_gross=gsh(bars, hi, 0.0, tf), sharpe_lo_gross=gsh(bars, lo, 0.0, tf),
                                 d_sharpe_gross=d_g, d_sharpe_maker=d_m, null_p50=float(np.median(null)),
                                 null_p95=float(np.percentile(null, 95)), p_null=float((null >= d_g).mean()),
                                 hit_hi=h_hi, hit_lo=h_lo, d_hit_pp=(h_hi - h_lo) * 100,
                                 absr_hi=m_hi * 1e4, absr_lo=m_lo * 1e4, absr_ratio=m_hi / max(m_lo, 1e-12),
                                 n_bars_hi=n_hi, n_bars_lo=n_lo, carrier_sharpe_maker=car_mk, is_test=(cond == "volume_z")))
                print(f"  S {tf:3s} {car:12s} {cond:16s} Δgross {d_g:+.3f} (maker {d_m:+.3f}) null95 {np.percentile(null,95):+.3f} p {float((null>=d_g).mean()):.4f} | hit {h_hi*100:.2f}% vs {h_lo*100:.2f}% (Δ{(h_hi-h_lo)*100:+.2f}pp) |r| {m_hi*1e4:.1f} vs {m_lo*1e4:.1f} bps [{time.time()-t0:.0f}s]", flush=True)
            # ---- family H ----
            for mp in MAPS:
                W = {s: weight_of(Z[s]["volume_z"], mp) for s in UNIVERSE9}
                pw = {s: base[s] * W[s] for s in UNIVERSE9}
                s_mk = gsh(bars, pw, MAKER, tf); s_g = gsh(bars, pw, 0.0, tf); s_tk = gsh(bars, pw, TAKER, tf)
                null = np.empty(N_NULL)
                for i in range(N_NULL):
                    Wn = {s: np.roll(W[s], int(rng.integers(30, len(W[s]) - 30))) for s in UNIVERSE9}
                    null[i] = gsh(bars, {s: base[s] * Wn[s] for s in UNIVERSE9}, MAKER, tf) - car_mk
                d = s_mk - car_mk
                b = basket({s: pnl(bars[s], pw[s], MAKER) for s in UNIVERSE9}, tf); b = b[b.index >= STAT0]
                al = b.reindex(w1a.index).dropna(); wa = w1a.reindex(al.index)
                st = {s: np.asarray(bars[s].index >= STAT0) for s in UNIVERSE9}
                rows.append(dict(tf=tf, family="H", carrier=car, cond=mp, arm=f"{car}|{mp}", sharpe_maker=s_mk,
                                 sharpe_gross=s_g, sharpe_taker=s_tk, carrier_sharpe_maker=car_mk, carrier_sharpe_gross=car_g, carrier_sharpe_taker=car_tk, carrier_legs_per_year=car_legs, d_sharpe_taker=s_tk - car_tk,
                                 d_sharpe_maker=d, null_p50=float(np.median(null)), null_p95=float(np.percentile(null, 95)),
                                 p_null=float((null >= d).mean()),
                                 exposure=float(np.mean([np.abs(pw[s][st[s]]).mean() for s in UNIVERSE9])),
                                 legs_per_year=float(np.mean([np.abs(np.diff(pw[s][st[s]])).sum() / max(1, st[s].sum()) * (365 * 24 / BAR_H[tf]) for s in UNIVERSE9])),
                                 corr_w1=float(np.corrcoef(al, wa)[0, 1]), tail_cooc=cooc(b, w1a, 0.05), tail_cooc10=cooc(b, w1a, 0.10)))
                print(f"  H {tf:3s} {car:12s} {mp:16s} maker {s_mk:+.3f} (carrier {car_mk:+.3f}) Δ {d:+.3f} null95 {np.percentile(null,95):+.3f} p {float((null>=d).mean()):.4f} expo {rows[-1]['exposure']:.2f} legs {rows[-1]['legs_per_year']:6.0f} corrW1 {rows[-1]['corr_w1']:+.2f} cooc {rows[-1]['tail_cooc']:4.1f} [{time.time()-t0:.0f}s]", flush=True)
    D = pd.DataFrame(rows)
    D["alpha_family"] = np.where(D.family == "S", 0.005, 0.05 / 30)
    S = D[(D.family == "S") & (D.is_test == True)]                                            # noqa: E712
    ok_pos = int((S.d_sharpe_gross > 0).sum()); ok_p = int((S.p_null < 0.005).sum())
    D["pass_gate"] = np.where(D.family == "H", (D.d_sharpe_maker > 0) & (D.p_null < 0.05 / 30), False)
    D.to_csv(REP / "rl1_p8_volcond.tsv", sep="\t", index=False, float_format="%.4f")
    print(f"\nS test arms: Δ>0 {ok_pos}/10, p<0.005 {ok_p}/10")
    for c in ("rv_z", "absr_z", "volume_z_lag30"):
        g = D[(D.family == "S") & (D.cond == c)]
        print(f"  control {c:16s}: Δ>0 {(g.d_sharpe_gross>0).sum()}/10, p<0.005 {(g.p_null<0.005).sum()}/10, median Δ {g.d_sharpe_gross.median():+.3f}")
    print(f"H family: pass {int(D.pass_gate.sum())}/30")
    print("tsv written")


if __name__ == "__main__":
    main()
