"""rulelib_htf1 P6 — regime x cross-sectional ranking (spec: design.md §P6, pre-registered).
Article rule: "long the strongest coin in an up market, short the weakest in a down market".
Arms per TF: A (article rule), B (pure cross-section, market neutral), C (regime-only = W1 control), D (A beta-hedged on C).
TF: 4h (decision every 24h at the hour==0 bar close = 04:00 UTC, W1 clock) and 1D (00:00 UTC).
Accounting / shift null / W1 independence as P1; indep gate tightened to corr(W1) < 0.3.
Writes reports/rl1_p6_csregime.tsv. Zero RL / training / frozen read (dev < 2024-12-11)."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import load_4h, resample, w1_daily, UNIVERSE9, REP, MAKER, TAKER   # noqa: E402
from tools.well_gen.wf1_run import sharpe                                                          # noqa: E402

SEED = 20260917; N_NULL = 400; STAT0 = pd.Timestamp("2020-01-01")
L_REG = [168, 720]; L_CS = [168, 336, 720]; KS = [2, 3]
TF_BAR_H = {"4h": 4.0, "1D": 24.0}


class Grid:
    """common-index close matrix for U9 on one TF, plus forward returns, day index, decision mask."""
    def __init__(self, tf: str, raw: dict[str, pd.DataFrame]):
        self.tf = tf; self.bar_h = TF_BAR_H[tf]
        bars = {s: (raw[s] if tf == "4h" else resample(raw[s], tf)) for s in UNIVERSE9}
        C = pd.concat({s: bars[s].c for s in UNIVERSE9}, axis=1)[UNIVERSE9].sort_index()
        self.idx = C.index; self.C = C.to_numpy(float); self.T = len(C)
        self.R = np.zeros((self.T, 9)); self.R[1:] = self.C[1:] / self.C[:-1] - 1.0
        self.R = np.nan_to_num(self.R)
        self.valid = np.isfinite(self.C)
        # equal-weight market price index over available symbols
        rm = np.where(self.valid & np.roll(self.valid, 1, axis=0), self.R, np.nan)
        rm[0] = np.nan
        self.mkt = np.nancumprod(1.0 + np.nan_to_num(np.nanmean(rm, axis=1)))
        days = self.idx.floor("D"); self.day_keys, self.day_idx = np.unique(days.to_numpy(), return_inverse=True)
        self.nday = len(self.day_keys)
        dec = np.ones(self.T, bool) if tf == "1D" else np.asarray(self.idx.hour == 0)
        self.last_dec = np.maximum.accumulate(np.where(dec, np.arange(self.T), -1))
        self.stat = np.asarray(self.idx >= STAT0)

    def bars_of(self, hours: int) -> int:
        return int(round(hours / self.bar_h))

    def score(self, Lh: int) -> np.ndarray:
        Lb = self.bars_of(Lh); s = np.full((self.T, 9), np.nan)
        s[Lb:] = self.C[Lb:] / self.C[:-Lb] - 1.0
        s[~self.valid] = np.nan
        return s

    def regime(self, Lh: int) -> np.ndarray:
        Lb = self.bars_of(Lh); r = np.zeros(self.T); r[Lb:] = self.mkt[Lb:] / self.mkt[:-Lb] - 1.0
        return np.sign(np.nan_to_num(r))

    def hold(self, P: np.ndarray, warm: int) -> np.ndarray:
        """apply the decision clock: carry the last decided position; zero before warm-up."""
        P = P.copy(); P[:warm] = 0.0
        Q = np.where(self.last_dec[:, None] >= 0, P[self.last_dec], 0.0)
        return Q

    def daily(self, P: np.ndarray, cost: float) -> pd.Series:
        Z = np.zeros((1, 9)); Plag = np.vstack([Z, P[:-1]])
        legs = np.abs(np.diff(np.vstack([Z, P]), axis=0)).sum(1)
        net = (Plag * self.R).sum(1) - legs * cost
        return pd.Series(np.bincount(self.day_idx, weights=net, minlength=self.nday), index=self.day_keys)

    def daily_loo(self, P: np.ndarray, cost: float, s: int) -> pd.Series:
        Z = np.zeros(1); Plag = np.concatenate([Z, P[:-1, s]])
        legs = np.abs(np.diff(np.concatenate([Z, P[:, s]])))
        net = Plag * self.R[:, s] - legs * cost
        return pd.Series(np.bincount(self.day_idx, weights=net, minlength=self.nday), index=self.day_keys)

    def legs_per_year(self, P: np.ndarray) -> float:
        m = self.stat
        return float(np.abs(np.diff(np.vstack([np.zeros((1, 9)), P]), axis=0))[m].sum() / max(1, m.sum()) * (365 * 24 / self.bar_h))


def ranks(sc: np.ndarray, k: int):
    """descending order of valid scores; returns (top_k, bottom_k, usable_row_mask)."""
    v = np.isfinite(sc); nv = v.sum(1)
    order = np.argsort(np.where(v, sc, -np.inf), axis=1, kind="stable")[:, ::-1]
    top = order[:, :k]
    pos_b = np.clip(nv[:, None] - 1 - np.arange(k)[None, :], 0, 8)
    bot = np.take_along_axis(order, pos_b, axis=1)
    return top, bot, nv >= 2 * k + 1


def pos_A(G, sc, Rs, k, warm):
    top, bot, ok = ranks(sc, k); P = np.zeros((G.T, 9)); rows = np.arange(G.T)
    mL = ok & (Rs > 0); mS = ok & (Rs < 0)
    P[rows[mL][:, None], top[mL]] = 1.0 / k
    P[rows[mS][:, None], bot[mS]] = -1.0 / k
    return G.hold(P, warm)


def pos_B(G, sc, k, warm):
    top, bot, ok = ranks(sc, k); P = np.zeros((G.T, 9)); rows = np.arange(G.T)
    P[rows[ok][:, None], top[ok]] = 0.5 / k
    P[rows[ok][:, None], bot[ok]] = -0.5 / k
    return G.hold(P, warm)


def pos_C(G, Rs, warm):
    nv = G.valid.sum(1); P = np.where(G.valid, (Rs / np.maximum(nv, 1))[:, None], 0.0)
    P[nv < 5] = 0.0
    return G.hold(P, warm)


def beta_hedge(a: pd.Series, c: pd.Series) -> tuple[pd.Series, float]:
    """D = A - beta*C, beta = cov/var (intercept retained: a with-intercept residual has zero mean and Sharpe 0 by construction)."""
    if c.std() == 0:
        return a, 0.0
    b = float(np.cov(a, c)[0, 1] / np.var(c, ddof=1))
    return a - b * c, b


def stats(G, b_mk, b_g, b_tk, P, w1a, null, extra=None):
    m = b_mk.index >= STAT0
    x = b_mk[m]
    yr = x.groupby(x.index.year).mean() * 365 * 100
    ysh = x.groupby(x.index.year).apply(lambda z: sharpe(z, 365))
    o = dict(sharpe_gross=sharpe(b_g[b_g.index >= STAT0], 365), sharpe_maker=sharpe(x, 365), sharpe_taker=sharpe(b_tk[b_tk.index >= STAT0], 365),
             ann_maker_pct=float(x.mean() * 365 * 100), exposure=float(np.abs(P[G.stat]).sum(1).mean()), legs_per_year=G.legs_per_year(P),
             years_pos=int((yr > 0).sum()), n_years=len(yr), min_year_sharpe=float(ysh.min()),
             null_p50=float(np.median(null)), null_p95=float(np.percentile(null, 95)), p_null=float((null >= sharpe(x, 365)).mean()))
    if extra:
        o.update(extra)
    al = x.reindex(w1a.index).dropna(); wa = w1a.reindex(al.index)
    q = 0.05; wb = wa <= wa.quantile(q); cb = al <= al.quantile(q)
    o.update(corr_w1=float(np.corrcoef(al, wa)[0, 1]) if len(al) > 50 and al.std() > 0 else np.nan,
             tail_cooc=float((wb & cb).sum() / max(1, wb.sum()) / q) if len(al) > 50 else np.nan,
             yearly=" ".join(f"{y}:{v:+.1f}" for y, v in yr.items()))
    return o


def loo_syms(G, P, b_mk, hedge: pd.Series | None = None):
    """symbol consistency for cross-sectional arms: basket still positive after dropping each symbol
    (single-symbol P&L is not separable for a ranked portfolio). For arm D the leave-one-out basket is re-hedged on C."""
    n = 0
    for s in range(9):
        z = (b_mk - G.daily_loo(P, MAKER, s)); z = z[z.index >= STAT0]
        if hedge is not None:
            z, _ = beta_hedge(z, hedge.reindex(z.index).fillna(0.0))
        if z.mean() > 0:
            n += 1
    return n


def main():
    t0 = time.time(); REP.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    raw = {s: load_4h(s) for s in UNIVERSE9}
    w1 = w1_daily(); w1a = w1.copy(); w1a.index = w1a.index + pd.Timedelta(days=1); w1a = w1a[w1a.index >= STAT0]
    rows = []
    for tf in ("4h", "1D"):
        G = Grid(tf, raw); print(f"{tf}: T={G.T} days={G.nday} [{time.time()-t0:.0f}s]", flush=True)
        SC = {L: G.score(L) for L in L_CS}; RG = {L: G.regime(L) for L in L_REG}
        Cser = {}
        # ---- C arm first (needed as the hedge leg for D) ----
        for Lr in L_REG:
            warm = max(60, G.bars_of(Lr))
            P = pos_C(G, RG[Lr], warm)
            b_mk, b_g, b_tk = G.daily(P, MAKER), G.daily(P, 0.0), G.daily(P, TAKER)
            null = np.empty(N_NULL)
            for d in range(N_NULL):
                Pn = np.column_stack([np.roll(P[:, s], int(rng.integers(30, G.T - 30))) for s in range(9)])
                bn = G.daily(Pn, MAKER); null[d] = sharpe(bn[bn.index >= STAT0], 365)
            Cser[Lr] = b_mk
            o = stats(G, b_mk, b_g, b_tk, P, w1a, null, dict(syms_pos=loo_syms(G, P, b_mk)))
            rows.append(dict(tf=tf, arm="C", L_reg=Lr, L_cs=0, k=0, n_arms_family=2, **o))
            print(f"  {tf} C   Lreg{Lr:4d}            maker {o['sharpe_maker']:+.2f} p {o['p_null']:.3f} corrW1 {o['corr_w1']:+.2f} cooc {o['tail_cooc']:4.1f} [{time.time()-t0:.0f}s]", flush=True)
        # ---- B arm (no regime) ----
        for Lc in L_CS:
            for k in KS:
                warm = max(60, G.bars_of(Lc))
                P = pos_B(G, SC[Lc], k, warm)
                b_mk, b_g, b_tk = G.daily(P, MAKER), G.daily(P, 0.0), G.daily(P, TAKER)
                null = np.empty(N_NULL)
                for d in range(N_NULL):
                    Pn = np.column_stack([np.roll(P[:, s], int(rng.integers(30, G.T - 30))) for s in range(9)])
                    bn = G.daily(Pn, MAKER); null[d] = sharpe(bn[bn.index >= STAT0], 365)
                o = stats(G, b_mk, b_g, b_tk, P, w1a, null, dict(syms_pos=loo_syms(G, P, b_mk)))
                rows.append(dict(tf=tf, arm="B", L_reg=0, L_cs=Lc, k=k, n_arms_family=6, **o))
                print(f"  {tf} B   Lcs {Lc:4d} k{k}       maker {o['sharpe_maker']:+.2f} p {o['p_null']:.3f} corrW1 {o['corr_w1']:+.2f} cooc {o['tail_cooc']:4.1f} [{time.time()-t0:.0f}s]", flush=True)
        # ---- A arm + D (beta-hedged on C of the same L_reg), sharing null draws ----
        for Lr in L_REG:
            for Lc in L_CS:
                for k in KS:
                    warm = max(60, G.bars_of(Lr), G.bars_of(Lc))
                    P = pos_A(G, SC[Lc], RG[Lr], k, warm)
                    b_mk, b_g, b_tk = G.daily(P, MAKER), G.daily(P, 0.0), G.daily(P, TAKER)
                    cD = Cser[Lr]
                    dA = b_mk[b_mk.index >= STAT0]; dC = cD.reindex(dA.index).fillna(0.0)
                    d_mk, beta = beta_hedge(dA, dC)
                    d_g, _ = beta_hedge(b_g[b_g.index >= STAT0], dC); d_tk, _ = beta_hedge(b_tk[b_tk.index >= STAT0], dC)
                    nullA = np.empty(N_NULL); nullD = np.empty(N_NULL)
                    for d in range(N_NULL):
                        Pn = np.column_stack([np.roll(P[:, s], int(rng.integers(30, G.T - 30))) for s in range(9)])
                        bn = G.daily(Pn, MAKER); bn = bn[bn.index >= STAT0]
                        nullA[d] = sharpe(bn, 365)
                        dn, _ = beta_hedge(bn, dC.reindex(bn.index).fillna(0.0)); nullD[d] = sharpe(dn, 365)
                    oA = stats(G, b_mk, b_g, b_tk, P, w1a, nullA, dict(syms_pos=loo_syms(G, P, b_mk)))
                    rows.append(dict(tf=tf, arm="A", L_reg=Lr, L_cs=Lc, k=k, n_arms_family=12, **oA))
                    oD = stats(G, d_mk, d_g, d_tk, P, w1a, nullD, dict(syms_pos=loo_syms(G, P, b_mk, hedge=dC), beta_on_C=beta))
                    rows.append(dict(tf=tf, arm="D", L_reg=Lr, L_cs=Lc, k=k, n_arms_family=12, **oD))
                    print(f"  {tf} A   Lreg{Lr:4d} Lcs{Lc:4d} k{k} maker {oA['sharpe_maker']:+.2f} p {oA['p_null']:.3f} corrW1 {oA['corr_w1']:+.2f} cooc {oA['tail_cooc']:4.1f} | D {oD['sharpe_maker']:+.2f} p {oD['p_null']:.3f} beta {beta:+.2f} corrW1 {oD['corr_w1']:+.2f} [{time.time()-t0:.0f}s]", flush=True)
        del G
    D = pd.DataFrame(rows)
    D["alpha_family"] = 0.05 / D.n_arms_family
    D["econ_gate"] = (D.sharpe_maker > 0.5) & (D.p_null < D.alpha_family) & (D.years_pos >= 4) & (D.syms_pos >= 6)
    D["indep_gate"] = D.econ_gate & (D.corr_w1 < 0.3) & (D.tail_cooc < 2.0)
    D["redundant"] = D.econ_gate & ~D.indep_gate
    D.to_csv(REP / "rl1_p6_csregime.tsv", sep="\t", index=False, float_format="%.4f")
    print(f"cells {len(D)} econ {int(D.econ_gate.sum())} indep {int(D.indep_gate.sum())} redundant {int(D.redundant.sum())}")
    print("tsv written")


if __name__ == "__main__":
    main()
