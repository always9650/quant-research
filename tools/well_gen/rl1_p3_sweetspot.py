"""rulelib_htf1 P3 — lookback (hours) x Sharpe sweet-spot sweep, TSMOM vs MACD family on the same 4h U9 replay (dev < 2024-12-11, stats 2020-24).
TSMOM: sig = sign(r_L) with L in hours, rebalance every bar (H=4h) and W1-style every 24h (H=24h, bar-index phase 0).
MACD: (12k, 26k, 9k) scaled by k; arms zero = sign(DIF), cross = sign(DIF-DEA), gated = cross only on the same side of the zero line.
Each MACD cell is mapped to an equivalent TSMOM lookback L* (hours) = argmax_L agreement(sign(pos), sign(r_L)) so both families share the hour axis.
Same accounting / shift null (400) / W1 independence (ts+1 alignment) as P1/P2. Writes reports/rl1_p3_sweetspot.{tsv,md,png}. Zero RL / training / frozen read."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.rl1_common import load_4h, pnl, w1_daily, UNIVERSE9, REP, MAKER, TAKER          # noqa: E402
from tools.well_gen.rl1_p1_replay import basket, sh, N_NULL                                            # noqa: E402
from tools.well_gen.rl1_p2_macd import macd                                                            # noqa: E402

SEED = 20260916; BAR_H = 4; STAT0 = "2020-01-01"
TS_HOURS = [24, 48, 72, 96, 120, 168, 240, 336, 480, 720, 1008, 1440, 2160]
KS = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12]
EQ_L_BARS = np.unique(np.round(np.geomspace(2, 1080, 70)).astype(int))     # 8h .. 4320h


def tsmom_pos(C, L_bars, H_bars):
    n = len(C); r = np.full(n, np.nan); r[L_bars:] = C[L_bars:] / C[:-L_bars] - 1.0
    sig = np.sign(np.nan_to_num(r)); sig[:L_bars] = 0
    if H_bars > 1:
        idx = np.arange(n) - (np.arange(n) % H_bars); sig = sig[idx]
    sig[:60] = 0.0
    return sig


def macd_pos(C, arm, k):
    f, s, g = max(2, round(12 * k)), max(3, round(26 * k)), max(2, round(9 * k))
    dif, hist = macd(C, f, s, g)
    pos = {"zero": np.sign(dif), "cross": np.sign(hist), "gated": np.where(np.sign(dif) == np.sign(hist), np.sign(dif), 0.0)}[arm]
    pos = np.nan_to_num(np.asarray(pos, float)); pos[:60] = 0.0
    return pos, (f, s, g)


def holding_hours(pos):
    active = pos != 0; prev = np.concatenate([[0.0], pos[:-1]])
    entries = int((active & (pos != prev)).sum())
    return float(active.sum() * BAR_H / entries) if entries else np.nan


def equiv_L(pos_by_sym, C_by_sym, mask_by_sym):
    best = None
    for Lb in EQ_L_BARS:
        agr = []
        for s in UNIVERSE9:
            C = C_by_sym[s]; n = len(C); r = np.full(n, np.nan); r[Lb:] = C[Lb:] / C[:-Lb] - 1.0
            m = mask_by_sym[s] & (pos_by_sym[s] != 0) & np.isfinite(r)
            if m.sum() > 100:
                agr.append(float((np.sign(r[m]) == pos_by_sym[s][m]).mean()))
        a = float(np.mean(agr))
        if best is None or a > best[1]:
            best = (int(Lb) * BAR_H, a)
    return best


def main():
    t0 = time.time(); REP.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    raw = {s: load_4h(s) for s in UNIVERSE9}; C = {s: raw[s].c.to_numpy(float) for s in UNIVERSE9}
    stat = {s: np.asarray(raw[s].index >= STAT0) for s in UNIVERSE9}
    w1 = w1_daily(); w1s = w1[w1.index >= STAT0]; w1_sh = sh(w1s, "4h")
    cells = [("TSMOM_H4", h, None) for h in TS_HOURS] + [("TSMOM_H24", h, None) for h in TS_HOURS] + [(f"MACD_{a}", None, k) for a in ("zero", "cross", "gated") for k in KS]
    rows = []
    for fam, hours, k in cells:
        if fam.startswith("TSMOM"):
            H = 1 if fam == "TSMOM_H4" else 6
            pos = {s: tsmom_pos(C[s], hours // BAR_H, H) for s in UNIVERSE9}; param = f"L={hours}h H={H*BAR_H}h"; eq_h, eq_agr = hours, np.nan
        else:
            arm = fam.split("_")[1]
            pos = {}; 
            for s in UNIVERSE9:
                pos[s], fsg = macd_pos(C[s], arm, k)
            param = f"k={k} ({fsg[0]},{fsg[1]},{fsg[2]})"; eq_h, eq_agr = equiv_L(pos, C, stat)
        per_mk = {s: pnl(raw[s], pos[s], MAKER) for s in UNIVERSE9}; per_g = {s: pnl(raw[s], pos[s], 0.0) for s in UNIVERSE9}; per_tk = {s: pnl(raw[s], pos[s], TAKER) for s in UNIVERSE9}
        b_mk = basket(per_mk, "4h"); b_g = basket(per_g, "4h"); b_tk = basket(per_tk, "4h"); m = b_mk.index >= STAT0
        s_mk, s_g, s_tk = sh(b_mk[m], "4h"), sh(b_g[m], "4h"), sh(b_tk[m], "4h")
        ysh = b_mk[m].groupby(b_mk[m].index.year).apply(lambda x: sh(x, "4h"))
        expo = float(np.mean([np.abs(pos[s][stat[s]]).mean() for s in UNIVERSE9]))
        legs = float(np.mean([np.abs(np.diff(pos[s][stat[s]])).sum() / stat[s].sum() * 365 * 6 for s in UNIVERSE9]))
        hold = float(np.nanmean([holding_hours(pos[s][stat[s]]) for s in UNIVERSE9]))
        null = np.empty(N_NULL)
        for d in range(N_NULL):
            per_n = {s: pnl(raw[s], np.roll(pos[s], int(rng.integers(30, len(pos[s]) - 30))), MAKER) for s in UNIVERSE9}
            bn = basket(per_n, "4h"); null[d] = sh(bn[bn.index >= STAT0], "4h")
        p = float((null >= s_mk).mean())
        w1a = w1s.copy(); w1a.index = w1a.index + pd.Timedelta(days=1)
        al = b_mk[m].reindex(w1a.index).dropna(); wa = w1a.reindex(al.index)
        corr = float(np.corrcoef(al, wa)[0, 1]); q = 0.05; wb = wa <= wa.quantile(q); cb = al <= al.quantile(q)
        co = float((wb & cb).sum() / max(1, wb.sum()) / q)
        rows.append(dict(family=fam, param=param, hours=eq_h, eq_agree=eq_agr, sharpe_gross=s_g, sharpe_maker=s_mk, sharpe_taker=s_tk, ann_maker_pct=float(b_mk[m].mean() * 365 * 100),
                         exposure=expo, legs_per_year=legs, hold_hours=hold, null_p95=float(np.percentile(null, 95)), p_null=p, min_year_sharpe=float(ysh.min()), years_pos=int((ysh > 0).sum()),
                         corr_w1=corr, tail_cooc=co, yearly=" ".join(f"{y}:{v:+.2f}" for y, v in ysh.items())))
        print(f"{fam:11s} {param:22s} hrs {eq_h:5d} agr {eq_agr if np.isfinite(eq_agr) else 0:.2f} maker {s_mk:+.2f} taker {s_tk:+.2f} legs {legs:6.0f} hold {hold:6.0f}h p {p:.3f} minYr {ysh.min():+.2f} corrW1 {corr:+.2f} cooc {co:4.1f} [{time.time()-t0:.0f}s]", flush=True)
    D = pd.DataFrame(rows); D.to_csv(REP / "rl1_p3_sweetspot.tsv", sep="\t", index=False, float_format="%.4f")
    print(f"W1 (wg1 maker daily, 2020-24) Sharpe {w1_sh:+.3f}")
    plot(D, w1_sh)


def plot(D, w1_sh):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"TSMOM_H4": "#2a78d6", "TSMOM_H24": "#2a78d6", "MACD_zero": "#eb6834", "MACD_cross": "#1baf7a", "MACD_gated": "#eda100"}
    lab = {"TSMOM_H4": "TSMOM sign(r_L), rebalance 4h", "TSMOM_H24": "TSMOM sign(r_L), rebalance 24h (W1 clock)", "MACD_zero": "MACD zero-line sign(DIF)", "MACD_cross": "MACD cross sign(DIF−DEA)", "MACD_gated": "MACD zero-gated cross (article rule)"}
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True, facecolor="#fcfcfb")
    for ax, y, yl in ((axes[0], "sharpe_maker", "maker Sharpe (2020–24, U9 basket)"), (axes[1], "min_year_sharpe", "worst single-year Sharpe (2020–24)")):
        ax.set_facecolor("#fcfcfb")
        for fam in col:
            d = D[D.family == fam].sort_values("hours")
            ax.plot(d.hours, d[y], color=col[fam], lw=2, ls="--" if fam == "TSMOM_H24" else "-", marker="o" if fam != "TSMOM_H24" else "s", ms=5, label=lab[fam])
        if y == "sharpe_maker":
            ax.axhline(w1_sh, color="#52514e", lw=1, ls=":"); ax.text(1000, w1_sh + 0.03, f"W1 live recipe (dev) {w1_sh:+.2f}", color="#52514e", fontsize=9)
        ax.axhline(0, color="#c3c2b7", lw=0.8); ax.axvline(168, color="#c3c2b7", lw=0.8); ax.set_ylabel(yl); ax.grid(alpha=0.25, which="both"); ax.set_xscale("log")
    axes[1].set_xlabel("lookback in hours (MACD: equivalent L* = argmax agreement with sign(r_L))")
    axes[1].set_xticks([24, 48, 72, 168, 336, 720, 1440, 2160]); axes[1].set_xticklabels(["24h", "48h", "72h", "168h", "336h", "720h", "1440h", "2160h"])
    axes[0].legend(fontsize=8, loc="lower right"); axes[0].set_title("Lookback × Sharpe sweet spot — TSMOM vs MACD family (4h U9, maker 2 bps)", fontsize=11)
    fig.tight_layout(); fig.savefig(REP / "rl1_p3_sweetspot.png", dpi=130); print("png written")


if __name__ == "__main__":
    main()
