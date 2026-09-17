"""rulelib_htf1 P6 supplement (record-level, not new gated cells): diagnostics for the single indep-gate pass (1D arm D, L_reg=168, L_cs=720, k=2).
(1) causal (expanding-window) beta for every D cell — the pre-registered D uses a full-window beta (look-ahead);
(2) family-internal redundancy corr(D, B) / corr(A, B) / corr(A, C) — is D just B in disguise;
(3) W1 lag scan for the winner (L-RL1-01 instrument rule) and tail co-occurrence at q = 0.05 / 0.10;
(4) 4h true-clock (rebalance every 4h) record rows for A / B;
(5) start-date sensitivity of the tail co-occurrence for the single indep pass.
Writes reports/rl1_p6_supp.tsv + prints. Zero RL / training / frozen read."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import load_4h, w1_daily, UNIVERSE9, REP, MAKER, TAKER          # noqa: E402
from tools.well_gen.wf1_run import sharpe                                                        # noqa: E402
import tools.well_gen.rl1_p6_csregime as p6                                                      # noqa: E402,F401
from tools.well_gen.rl1_p6_csregime import Grid, pos_A, pos_B, pos_C, beta_hedge, L_REG, L_CS, KS, STAT0, N_NULL, SEED   # noqa: E402

MINOBS = 250


def causal_beta(a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """beta_t from data strictly before t (expanding, min MINOBS obs); NaN before that."""
    n = np.arange(1, len(a) + 1, dtype=float)
    Sx, Sy, Sxx, Sxy = np.cumsum(c), np.cumsum(a), np.cumsum(c * c), np.cumsum(a * c)
    cov = Sxy - Sx * Sy / n; var = Sxx - Sx * Sx / n
    b = np.where(var > 0, cov / np.maximum(var, 1e-18), 0.0)
    out = np.full(len(a), np.nan); out[1:] = b[:-1]                       # shift: use info through t-1
    out[:MINOBS] = np.nan
    return out


def d_causal(a: pd.Series, c: pd.Series) -> pd.Series:
    b = causal_beta(a.to_numpy(), c.reindex(a.index).fillna(0.0).to_numpy())
    m = np.isfinite(b)
    return pd.Series(a.to_numpy()[m] - b[m] * c.reindex(a.index).fillna(0.0).to_numpy()[m], index=a.index[m])


def cooc(x: pd.Series, w: pd.Series, q: float) -> float:
    al = x.reindex(w.index).dropna(); wa = w.reindex(al.index)
    if len(al) < 50:
        return np.nan
    xb = al <= al.quantile(q); wb = wa <= wa.quantile(q)
    return float((xb & wb).sum() / max(1, wb.sum()) / q)


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED + 1)
    raw = {s: load_4h(s) for s in UNIVERSE9}
    w1 = w1_daily(); w1a = w1.copy(); w1a.index = w1a.index + pd.Timedelta(days=1); w1a = w1a[w1a.index >= STAT0]
    rows = []
    for tf in ("4h", "1D"):
        G = Grid(tf, raw)
        SC = {L: G.score(L) for L in L_CS}; RG = {L: G.regime(L) for L in L_REG}
        Cd = {}
        for Lr in L_REG:
            Pc = pos_C(G, RG[Lr], max(60, G.bars_of(Lr))); b = G.daily(Pc, MAKER); Cd[Lr] = b[b.index >= STAT0]
        Bd = {}
        for Lc in L_CS:
            for k in KS:
                Pb = pos_B(G, SC[Lc], k, max(60, G.bars_of(Lc))); b = G.daily(Pb, MAKER); Bd[(Lc, k)] = b[b.index >= STAT0]
        for Lr in L_REG:
            for Lc in L_CS:
                for k in KS:
                    warm = max(60, G.bars_of(Lr), G.bars_of(Lc))
                    P = pos_A(G, SC[Lc], RG[Lr], k, warm)
                    a = G.daily(P, MAKER); a = a[a.index >= STAT0]
                    a_tk = G.daily(P, TAKER); a_tk = a_tk[a_tk.index >= STAT0]
                    dc = d_causal(a, Cd[Lr]); dc_tk = d_causal(a_tk, Cd[Lr])
                    null = np.empty(N_NULL)
                    for i in range(N_NULL):
                        Pn = np.column_stack([np.roll(P[:, s], int(rng.integers(30, G.T - 30))) for s in range(9)])
                        bn = G.daily(Pn, MAKER); bn = bn[bn.index >= STAT0]
                        null[i] = sharpe(d_causal(bn, Cd[Lr]), 365)
                    ysh = dc.groupby(dc.index.year).apply(lambda z: sharpe(z, 365))
                    yr = dc.groupby(dc.index.year).mean() * 365 * 100
                    df, _ = beta_hedge(a, Cd[Lr])
                    rows.append(dict(tf=tf, arm="D_causal", L_reg=Lr, L_cs=Lc, k=k,
                                     sharpe_maker=sharpe(dc, 365), sharpe_taker=sharpe(dc_tk, 365), ann_maker_pct=float(dc.mean() * 365 * 100),
                                     sharpe_full_beta=sharpe(df, 365), beta_last=float(causal_beta(a.to_numpy(), Cd[Lr].reindex(a.index).fillna(0.0).to_numpy())[-1]),
                                     null_p95=float(np.percentile(null, 95)), p_null=float((null >= sharpe(dc, 365)).mean()),
                                     years_pos=int((yr > 0).sum()), min_year_sharpe=float(ysh.min()),
                                     corr_w1=float(np.corrcoef(dc.reindex(w1a.index).dropna(), w1a.reindex(dc.reindex(w1a.index).dropna().index))[0, 1]),
                                     cooc05=cooc(dc, w1a, 0.05), cooc10=cooc(dc, w1a, 0.10),
                                     corr_B=float(np.corrcoef(dc, Bd[(Lc, k)].reindex(dc.index).fillna(0.0))[0, 1]),
                                     corr_A=float(np.corrcoef(dc, a.reindex(dc.index))[0, 1]),
                                     yearly=" ".join(f"{y}:{v:+.1f}" for y, v in yr.items())))
                    print(f"  {tf} D_causal Lreg{Lr:4d} Lcs{Lc:4d} k{k} maker {rows[-1]['sharpe_maker']:+.2f} (full-beta {rows[-1]['sharpe_full_beta']:+.2f}) p {rows[-1]['p_null']:.3f} corrW1 {rows[-1]['corr_w1']:+.2f} cooc05 {rows[-1]['cooc05']:.2f} corrB {rows[-1]['corr_B']:+.2f} [{time.time()-t0:.0f}s]", flush=True)
        # family-internal correlations + lag scan for the pre-registered winner (1D, Lreg168, Lcs720, k2)
        for Lc in L_CS:
            for k in KS:
                for Lr in L_REG:
                    P = pos_A(G, SC[Lc], RG[Lr], k, max(60, G.bars_of(Lr), G.bars_of(Lc)))
                    a = G.daily(P, MAKER); a = a[a.index >= STAT0]
                    d_full, bet = beta_hedge(a, Cd[Lr].reindex(a.index).fillna(0.0))
                    B = Bd[(Lc, k)].reindex(a.index).fillna(0.0)
                    rows.append(dict(tf=tf, arm="xcorr", L_reg=Lr, L_cs=Lc, k=k, sharpe_maker=sharpe(d_full, 365),
                                     corr_A=float(np.corrcoef(a, B)[0, 1]), corr_B=float(np.corrcoef(d_full, B)[0, 1]),
                                     beta_last=bet, corr_w1=float(np.corrcoef(a, Cd[Lr].reindex(a.index).fillna(0.0))[0, 1]),
                                     cooc05=cooc(B, w1a, 0.05), cooc10=cooc(B, w1a, 0.10)))
        if tf == "1D":
            P = pos_A(G, SC[720], RG[168], 2, max(60, G.bars_of(720)))
            a = G.daily(P, MAKER); a = a[a.index >= STAT0]
            dfull, _ = beta_hedge(a, Cd[168].reindex(a.index).fillna(0.0))
            print("  LAG SCAN corr(D_winner_fullbeta, W1) by day-shift of W1:", flush=True)
            for lag in range(-3, 4):
                ws = w1.copy(); ws.index = ws.index + pd.Timedelta(days=lag); ws = ws[ws.index >= STAT0]
                al = dfull.reindex(ws.index).dropna(); wa = ws.reindex(al.index)
                print(f"    lag {lag:+d}: corr {np.corrcoef(al, wa)[0,1]:+.3f}  cooc05 {cooc(dfull, ws, 0.05):.2f}", flush=True)
            for name, ser in (("A_winner", a), ("D_winner_full", dfull), ("B(720,2)", Bd[(720, 2)]), ("C(168)", Cd[168])):
                print(f"    {name:16s} sharpe {sharpe(ser,365):+.3f} cooc05(W1) {cooc(ser, w1a, 0.05):.2f} cooc10 {cooc(ser, w1a, 0.10):.2f}", flush=True)
        del G
    # 4h true-clock record rows (rebalance every 4h instead of every 24h)
    G4 = Grid("4h", raw); G4.last_dec = np.arange(G4.T)
    SC = {L: G4.score(L) for L in L_CS}; RG = {L: G4.regime(L) for L in L_REG}
    for Lc in L_CS:
        for k in KS:
            Pb = pos_B(G4, SC[Lc], k, max(60, G4.bars_of(Lc))); b = G4.daily(Pb, MAKER); bt = G4.daily(Pb, TAKER)
            Pa = pos_A(G4, SC[Lc], RG[168], k, max(60, G4.bars_of(Lc), G4.bars_of(168))); aa = G4.daily(Pa, MAKER); at = G4.daily(Pa, TAKER)
            for nm, ser, sert, PP in (("B_clock4h", b, bt, Pb), ("A_clock4h", aa, at, Pa)):
                x = ser[ser.index >= STAT0]
                rows.append(dict(tf="4h_clock4h", arm=nm, L_reg=168 if nm.startswith("A") else 0, L_cs=Lc, k=k, sharpe_maker=sharpe(x, 365),
                                 sharpe_taker=sharpe(sert[sert.index >= STAT0], 365), ann_maker_pct=float(x.mean() * 365 * 100),
                                 legs_per_year=G4.legs_per_year(PP), corr_w1=float(np.corrcoef(x.reindex(w1a.index).dropna(), w1a.reindex(x.reindex(w1a.index).dropna().index))[0, 1]),
                                 cooc05=cooc(x, w1a, 0.05)))
                print(f"  4h_clock4h {nm:10s} Lcs{Lc:4d} k{k} maker {rows[-1]['sharpe_maker']:+.2f} taker {rows[-1]['sharpe_taker']:+.2f} legs {rows[-1]['legs_per_year']:6.0f} corrW1 {rows[-1]['corr_w1']:+.2f}", flush=True)
    # (5) start-date sensitivity of the tail co-occurrence for the single indep pass (threshold is 2.0; the pre-registered read is 1.98)
    G = Grid("1D", raw); sc = G.score(720); Rs = G.regime(168)
    Pc = pos_C(G, Rs, max(60, G.bars_of(168))); c0 = G.daily(Pc, MAKER)
    print("  START SWEEP (1D, arm D, L_reg=168, L_cs=720): beta re-fit on each sample", flush=True)
    for k in KS:
        P = pos_A(G, sc, Rs, k, max(60, G.bars_of(720))); a0 = G.daily(P, MAKER)
        Pb = pos_B(G, sc, k, max(60, G.bars_of(720))); b0 = G.daily(Pb, MAKER)
        for st in ("2020-01-01", "2020-04-01", "2020-07-01", "2020-09-07", "2021-01-01", "2021-07-01", "2022-01-01"):
            a = a0[a0.index >= st]; c = c0.reindex(a.index).fillna(0.0); b = b0.reindex(a.index).fillna(0.0)
            d, bet = beta_hedge(a, c)
            rows.append(dict(tf="1D", arm="start_sweep", L_reg=168, L_cs=720, k=k, start=st, beta_last=bet,
                             sharpe_maker=sharpe(d, 365), cooc05=cooc(d, w1a, 0.05), cooc10=cooc(d, w1a, 0.10),
                             corr_w1=float(np.corrcoef(d.reindex(w1a.index).dropna(), w1a.reindex(d.reindex(w1a.index).dropna().index))[0, 1]),
                             corr_B=float(np.corrcoef(d, b)[0, 1]), cooc05_B=cooc(b, w1a, 0.05), sharpe_B=sharpe(b, 365)))
            print(f"    k{k} from {st}: D_full Sh {rows[-1]['sharpe_maker']:+.3f} beta {bet:+.2f} corrW1 {rows[-1]['corr_w1']:+.3f} cooc05 {rows[-1]['cooc05']:.2f} cooc10 {rows[-1]['cooc10']:.2f} | B cooc05 {cooc(b, w1a, 0.05):.2f}", flush=True)
    pd.DataFrame(rows).to_csv(REP / "rl1_p6_supp.tsv", sep="\t", index=False, float_format="%.4f"); print("tsv written")


if __name__ == "__main__":
    main()
