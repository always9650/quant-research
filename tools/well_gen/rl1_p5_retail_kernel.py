"""rulelib_htf1 P5 — conventional-parameter kernel hypothesis: RSI(14) / Bollinger(20,2) across {1min,15m,1h,4h,1D} (spec design.md §P5, pre-registered).
Arms: rsi_trend(14)=sign(RSI-50); rsi_mr(14) 30/70 enter, 50 exit; boll_trend(20)=sign(C-SMA20); boll_breakout(20,2) band break / mid exit; boll_mr(20,2) (P1);
plus rsi_trend / boll_trend / boll_breakout with n scaled so that L* = 168h (scale factor estimated at 4h by sign-agreement with sign(r_L)).
Reuses P4 accounting (run_cell). Writes reports/rl1_p5_retail_kernel.{tsv,md,png}. Zero RL / training / frozen read."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tools.well_gen.rl1_p4_freqgrid as p4                                                    # noqa: E402
from tools.well_gen.rl1_p4_freqgrid import load_close_1min, resample_close, Sym, run_cell, FREQS, STAT0, UNIVERSE9, REP   # noqa: E402
from tools.well_gen.rl1_common import w1_daily                                                 # noqa: E402

SEED = 20260916


def rsi(C, n):
    d = np.diff(C, prepend=C[0]); up = pd.Series(np.where(d > 0, d, 0.0)); dn = pd.Series(np.where(d < 0, -d, 0.0))
    au = up.ewm(alpha=1 / n, adjust=False).mean().to_numpy(); ad = dn.ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    return 100 - 100 / (1 + au / np.maximum(ad, 1e-12))


def sma_sd(C, n):
    s = pd.Series(C); return s.rolling(n).mean().to_numpy(), s.rolling(n).std().to_numpy()


def state_machine(enter_long, enter_short, exit_long, exit_short):
    n = len(enter_long); pos = np.zeros(n); st = 0.0
    for i in range(n):
        if st == 0.0:
            if enter_long[i]: st = 1.0
            elif enter_short[i]: st = -1.0
        elif st == 1.0:
            if enter_short[i]: st = -1.0
            elif exit_long[i]: st = 0.0
        else:
            if enter_long[i]: st = 1.0
            elif exit_short[i]: st = 0.0
        pos[i] = st
    return pos


def positions(C, arm, n):
    if arm == "rsi_trend":
        pos = np.sign(rsi(C, n) - 50.0)
    elif arm == "rsi_mr":
        r = rsi(C, n); pos = state_machine(r < 30, r > 70, r >= 50, r <= 50)
    elif arm == "boll_trend":
        ma, _ = sma_sd(C, n); pos = np.sign(np.nan_to_num(C - ma))
    elif arm == "boll_breakout":
        ma, sd = sma_sd(C, n); up, lo = ma + 2 * sd, ma - 2 * sd
        pos = state_machine(C > up, C < lo, C < ma, C > ma)
    elif arm == "boll_mr":
        ma, sd = sma_sd(C, n); z = np.nan_to_num((C - ma) / sd)
        pos = state_machine(z < -2, z > 2, np.abs(z) < 0.5, np.abs(z) < 0.5)
    else:
        raise ValueError(arm)
    pos = np.nan_to_num(np.asarray(pos, float)); pos[:max(60, 3 * n)] = 0.0; return pos


def eq_hours(S, pos, bar_h, max_bars):
    grid = np.unique(np.round(np.geomspace(2, max_bars, 60)).astype(int)); best = (np.nan, -1.0)
    for Lb in grid:
        agr = []
        for s in S:
            C = S[s].C; n = len(C); r = np.full(n, np.nan); r[Lb:] = C[Lb:] / C[:-Lb] - 1.0
            m = S[s].stat & (pos[s] != 0) & np.isfinite(r)
            if m.sum() > 100: agr.append(float((np.sign(r[m]) == pos[s][m]).mean()))
        a = float(np.mean(agr)) if agr else 0.0
        if a > best[1]: best = (Lb * bar_h, a)
    return best


def main():
    t0 = time.time(); REP.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    w1 = w1_daily(); w1 = w1[w1.index >= STAT0]; w1a = w1.copy(); w1a.index = w1a.index + pd.Timedelta(days=1)
    c1 = {s: load_close_1min(s) for s in UNIVERSE9}; print(f"1min loaded [{time.time()-t0:.0f}s]", flush=True)
    # stage 1: scale factors at 4h (L*_h = c * n * bar_h)
    S4 = {s: Sym(resample_close(c1[s], "4h")) for s in UNIVERSE9}
    cfac = {}
    for arm, n in (("rsi_trend", 14), ("boll_trend", 20)):
        pos = {s: positions(S4[s].C, arm, n) for s in UNIVERSE9}; Lh, agr = eq_hours(S4, pos, 4.0, 1080)
        cfac[arm] = Lh / (n * 4.0); print(f"scale@4h {arm}({n}): L*={Lh:.0f}h agree={agr:.2f} c={cfac[arm]:.2f}", flush=True)
    cfac["boll_breakout"] = cfac["boll_trend"]
    rows = []
    for fq, (pdfreq, bar_h) in FREQS.items():
        p4.BAR_H[0] = bar_h
        S = S4 if fq == "4h" else {s: Sym(resample_close(c1[s], pdfreq)) for s in UNIVERSE9}
        max_bars = int(min(1080 * 4 / bar_h, 60000))
        arms = [("fixed", "rsi_trend", 14), ("fixed", "rsi_mr", 14), ("fixed", "boll_trend", 20), ("fixed", "boll_breakout", 20), ("fixed", "boll_mr", 20)]
        arms += [("scaled168h", a, max(3, int(round(168 / (cfac[a] * bar_h))))) for a in ("rsi_trend", "boll_trend", "boll_breakout")]
        for fam, arm, n in arms:
            pos = {s: positions(S[s].C, arm, n) for s in UNIVERSE9}
            Lh, agr = eq_hours(S, pos, bar_h, max_bars) if arm in ("rsi_trend", "boll_trend", "boll_breakout") else (np.nan, np.nan)
            o = run_cell(S, pos, rng, w1a)
            rows.append(dict(freq=fq, bar_h=bar_h, family=fam, arm=arm, n=n, eq_hours=Lh, eq_agree=agr, **o))
            print(f"{fq:4s} {fam:10s} {arm:14s} n={n:5d} L*={Lh if np.isfinite(Lh) else 0:6.0f}h gross {o['sharpe_gross']:+.2f} maker {o['sharpe_maker']:+.2f} taker {o['sharpe_taker']:+.2f} legs {o['legs_per_year']:7.0f} expo {o['exposure']:.2f} p {o['p_null']:.3f} yrs {o['years_pos']}/5 syms {o['syms_pos']} minYr {o['min_year_sharpe']:+.2f} corrW1 {o['corr_w1']:+.2f} cooc {o['tail_cooc']:4.1f} [{time.time()-t0:.0f}s]", flush=True)
        if fq != "4h": del S
    D = pd.DataFrame(rows); D["alpha_family"] = 0.05 / 8
    D["econ_gate"] = (D.sharpe_maker > 0.5) & (D.p_null < D.alpha_family) & (D.years_pos >= 4) & (D.syms_pos >= 6)
    D["indep_gate"] = D.econ_gate & (D.corr_w1 < 0.5) & (D.tail_cooc < 2.0)
    D.to_csv(REP / "rl1_p5_retail_kernel.tsv", sep="\t", index=False, float_format="%.4f"); print("tsv written")


if __name__ == "__main__":
    main()
