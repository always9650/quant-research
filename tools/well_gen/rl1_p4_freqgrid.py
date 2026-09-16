"""rulelib_htf1 P4 — kline_freq x lookback-hours grid (spec: design.md §P4, pre-registered). U9 1min Close -> {1min,15m,1h,4h,1D}.
Arms per freq: TSMOM L=42h/168h/672h (H=1 bar), TSMOM L=168 bars (diagonal), MACD fixed (12,26,9) zero/cross, MACD scaled-to-168h zero/cross.
Accounting / shift null / W1 independence as P1. Writes reports/rl1_p4_freqgrid.{tsv,md,png}. Zero RL / training / frozen read (dev < 2024-12-11)."""
from __future__ import annotations
import sys, time, os
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import w1_daily, UNIVERSE9, REP, MAKER, TAKER, DEV_END, ROOT   # noqa: E402
from tools.well_gen.wf1_run import sharpe                                                       # noqa: E402
from tools.well_gen.rl1_p2_macd import macd                                                     # noqa: E402

SEED = 20260916; N_NULL = 400; STAT0 = pd.Timestamp("2020-01-01")
FREQS = {"1min": ("1min", 1 / 60), "15m": ("15min", 0.25), "1h": ("1h", 1.0), "4h": ("4h", 4.0), "1D": ("1D", 24.0)}
L_HOURS = [42, 168, 672]
CACHE = Path(os.environ.get("RL1_SCRATCH", "/private/tmp/claude-501/-Users-user-Documents-RLHF-Quant/2b9efad3-a57b-44d8-8e99-d097cc3565d3/scratchpad")) / "p4_close"


def load_close_1min(sym):
    CACHE.mkdir(parents=True, exist_ok=True); f = CACHE / f"{sym}.npz"
    if f.exists():
        z = np.load(f); return pd.Series(z["c"], index=pd.to_datetime(z["t"]))
    a = np.load(ROOT / "Datas" / f"{sym}_1min_OHLCV.npy", allow_pickle=True)
    s = pd.Series(a[:, 4].astype(float), index=pd.to_datetime(a[:, 0])).dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]; s = s[s.index < DEV_END]
    np.savez(f, c=s.to_numpy(), t=s.index.to_numpy()); return s


def resample_close(s1, pdfreq):
    return s1 if pdfreq == "1min" else s1.resample(pdfreq, label="left", closed="left").last().dropna()


def tsmom_pos(C, Lb):
    n = len(C); r = np.zeros(n); r[Lb:] = C[Lb:] / C[:-Lb] - 1.0
    pos = np.sign(r); pos[:max(Lb, 60)] = 0.0; return pos


def macd_pos(C, arm, k):
    f, s, g = max(2, round(12 * k)), max(3, round(26 * k)), max(2, round(9 * k))
    dif, hist = macd(C, f, s, g)
    pos = np.sign(dif) if arm == "zero" else np.sign(hist)
    pos = np.nan_to_num(pos); pos[:max(60, 3 * s)] = 0.0; return pos, (f, s, g)


class Sym:
    """per-symbol precompute: returns, day index (for fast daily basket), stat mask."""
    def __init__(self, c: pd.Series):
        self.C = c.to_numpy(float); self.r = np.concatenate([[0.0], self.C[1:] / self.C[:-1] - 1.0])
        days = c.index.floor("D"); self.day_keys, self.day_idx = np.unique(days.to_numpy(), return_inverse=True)
        self.nday = len(self.day_keys); self.stat = np.asarray(c.index >= STAT0)

    def daily(self, pos, cost):
        p_lag = np.concatenate([[0.0], pos[:-1]]); legs = np.abs(np.diff(np.concatenate([[0.0], pos])))
        net = p_lag * self.r - legs * cost
        return pd.Series(np.bincount(self.day_idx, weights=net, minlength=self.nday), index=self.day_keys)


def basket(per):
    return pd.concat(per, axis=1).mean(axis=1).sort_index()


def run_cell(S, pos, rng, w1a):
    per_mk = {s: S[s].daily(pos[s], MAKER) for s in S}; per_g = {s: S[s].daily(pos[s], 0.0) for s in S}; per_tk = {s: S[s].daily(pos[s], TAKER) for s in S}
    b_mk, b_g, b_tk = basket(per_mk), basket(per_g), basket(per_tk); m = b_mk.index >= STAT0
    out = dict(sharpe_gross=sharpe(b_g[m], 365), sharpe_maker=sharpe(b_mk[m], 365), sharpe_taker=sharpe(b_tk[m], 365), ann_maker_pct=float(b_mk[m].mean() * 365 * 100), ann_gross_pct=float(b_g[m].mean() * 365 * 100))
    ysh = b_mk[m].groupby(b_mk[m].index.year).apply(lambda x: sharpe(x, 365))
    sy = pd.Series({s: per_mk[s][per_mk[s].index >= STAT0].mean() for s in S})
    out.update(min_year_sharpe=float(ysh.min()), years_pos=int((ysh > 0).sum()), syms_pos=int((sy > 0).sum()),
               exposure=float(np.mean([np.abs(pos[s][S[s].stat]).mean() for s in S])),
               legs_per_year=float(np.mean([np.abs(np.diff(pos[s][S[s].stat])).sum() / max(1, S[s].stat.sum()) * (365 * 24 / BAR_H[0]) for s in S])))
    null = np.empty(N_NULL)
    for d in range(N_NULL):
        per_n = {s: S[s].daily(np.roll(pos[s], int(rng.integers(30, len(pos[s]) - 30))), MAKER) for s in S}
        bn = basket(per_n); null[d] = sharpe(bn[bn.index >= STAT0], 365)
    out.update(null_p95=float(np.percentile(null, 95)), p_null=float((null >= out["sharpe_maker"]).mean()))
    al = b_mk[m].reindex(w1a.index).dropna(); wa = w1a.reindex(al.index)
    q = 0.05; wb = wa <= wa.quantile(q); cb = al <= al.quantile(q)
    out.update(corr_w1=float(np.corrcoef(al, wa)[0, 1]), tail_cooc=float((wb & cb).sum() / max(1, wb.sum()) / q), yearly=" ".join(f"{y}:{v:+.2f}" for y, v in ysh.items()))
    return out


BAR_H = [4.0]


def main():
    t0 = time.time(); REP.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    w1 = w1_daily(); w1 = w1[w1.index >= STAT0]; w1a = w1.copy(); w1a.index = w1a.index + pd.Timedelta(days=1)
    c1 = {s: load_close_1min(s) for s in UNIVERSE9}; print(f"1min loaded [{time.time()-t0:.0f}s]", flush=True)
    rows = []
    for fq, (pdfreq, bar_h) in FREQS.items():
        BAR_H[0] = bar_h
        S = {s: Sym(resample_close(c1[s], pdfreq)) for s in UNIVERSE9}
        arms = [("TSMOM", f"L={h}h", dict(Lb=int(round(h / bar_h)))) for h in L_HOURS] + [("TSMOM_diag", "L=168bars", dict(Lb=168))]
        arms += [("MACD_fixed", f"{a}(12,26,9)", dict(arm=a, k=1.0)) for a in ("zero", "cross")]
        arms += [("MACD_scaled", f"{a}->168h", dict(arm=a, k=(168 / (28.6 * bar_h)) if a == "zero" else (168 / (9 * bar_h)))) for a in ("zero", "cross")]
        for fam, name, kw in arms:
            if fam.startswith("TSMOM"):
                pos = {s: tsmom_pos(S[s].C, kw["Lb"]) for s in UNIVERSE9}; param = f"Lb={kw['Lb']} ({kw['Lb']*bar_h:.1f}h)"
            else:
                pos = {}
                for s in UNIVERSE9:
                    pos[s], fsg = macd_pos(S[s].C, kw["arm"], kw["k"])
                Lstar = (28.6 if kw["arm"] == "zero" else 9) * kw["k"] * bar_h; param = f"{fsg} (L*~{Lstar:.0f}h)"
            o = run_cell(S, pos, rng, w1a)
            rows.append(dict(freq=fq, bar_h=bar_h, family=fam, arm=name, param=param, **o))
            print(f"{fq:4s} {fam:11s} {name:14s} {param:26s} gross {o['sharpe_gross']:+.2f} maker {o['sharpe_maker']:+.2f} taker {o['sharpe_taker']:+.2f} legs {o['legs_per_year']:7.0f} p {o['p_null']:.3f} yrs {o['years_pos']}/5 syms {o['syms_pos']} minYr {o['min_year_sharpe']:+.2f} corrW1 {o['corr_w1']:+.2f} cooc {o['tail_cooc']:4.1f} [{time.time()-t0:.0f}s]", flush=True)
        del S
    D = pd.DataFrame(rows); D["alpha_family"] = 0.05 / 8
    D["econ_gate"] = (D.sharpe_maker > 0.5) & (D.p_null < D.alpha_family) & (D.years_pos >= 4) & (D.syms_pos >= 6)
    D.to_csv(REP / "rl1_p4_freqgrid.tsv", sep="\t", index=False, float_format="%.4f"); print("tsv written")


if __name__ == "__main__":
    main()
