"""well_swing1 P3 — independence from W1 + stacking (spec design.md P3; frozen 3168ebb).
  * cell daily P&L = mark-to-market per 4h bar, summed by the bar's close day (accrual day) from P2 `daily_mtm.tsv`
  * W1 daily = rl1_common.w1_daily (segment net, keyed by decision day) shifted +1 day (accrual day, L-RL1-01); lag scan −2..+2 reported
  * gate: corr < 0.5 ∧ worst-5 % day co-occurrence < 2× ; stacking = W1 + cell vol-parity equal weight, ΔSharpe vs W1 alone,
    paired 7-day block bootstrap (1000) CI95 must exclude 0
  * runs on the gated cells of P2 (arm F / H); if none passed, the best 3 base cells + arm H are reported as RECORD ONLY (not a gate reading)
Usage: python tools/well_gen/wsw1_p3_indep.py --track main|u8"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsw1_common as W
from tools.well_gen.rl1_common import w1_daily          # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--track", default="main"); ap.add_argument("--n_boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--universe", default="all", help="all = U9 equal-weight cell book; btc_eth = BTC/ETH-only cell book (reads dailyonly/daily_mtm_bysym.tsv)")
A = ap.parse_args(); rng = np.random.default_rng(A.seed); OUT = W.REP / f"p2_{A.track}"; LOG = []
def log(s=""):
    print(s, flush=True); LOG.append(s)

G = pd.read_csv(OUT / "gate.tsv", sep="\t"); Gb = G[G.variant == "base"]
Hf = pd.read_csv(OUT / "armH_folds.tsv", sep="\t"); Hb = Hf[Hf.variant == "base"]
h_gate = int((Hb.net_c > Hb.null_p95).sum()) >= 2 and (Hb.net_btc.sum() + Hb.net_eth.sum()) > 0
gated = [f"F_{int(r.t)}_{int(r.n)}" for _, r in Gb[Gb.gate].iterrows()] + (["H"] if h_gate else [])
record_only = len(gated) == 0
cells = gated if gated else [f"F_{int(r.t)}_{int(r.n)}" for _, r in Gb.sort_values("net_c", ascending=False).head(3).iterrows()] + ["H"]
if A.universe == "all":
    D = pd.read_csv(OUT / "daily_mtm.tsv", sep="\t", index_col=0, parse_dates=True)
else:
    B = pd.read_csv(OUT / "dailyonly" / "daily_mtm_bysym.tsv", sep="\t", index_col=0, parse_dates=True)
    D = pd.DataFrame({k: B[[f"{k}|BTCUSDT", f"{k}|ETHUSDT"]].mean(1) for k in sorted({c.split("|")[0] for c in B.columns})})
w1 = w1_daily(); w1.index = pd.DatetimeIndex(w1.index)
SUF = "" if A.universe == "all" else "_btc_eth"

def sharpe(x): return float(x.mean() / x.std() * np.sqrt(365)) if x.std() > 0 else np.nan
def block_boot_delta(a, b, n, block=7):
    """paired 7-day block bootstrap of ΔSharpe(stack − W1) on aligned daily series a (W1) and b (stack)."""
    idx = np.arange(len(a)); nb = int(np.ceil(len(a) / block)); out = []
    for _ in range(n):
        st = rng.integers(0, max(len(a) - block, 1), nb); ii = np.concatenate([idx[s:s + block] for s in st])[:len(a)]
        out.append(sharpe(b.iloc[ii]) - sharpe(a.iloc[ii]))
    return np.array(out)

log(f"# well_swing1 P3 — 對 W1 獨立性 + 疊加（track `{A.track}`，cell 宇宙 = {'U9 等權' if A.universe == 'all' else 'BTC / ETH 等權（與 P2 gate 讀數同宇宙）'}；W1 = U9 dev 配方）\n")
log(f"{'**RECORD ONLY**：P2 無格子過 gate（臂 F 0/15、臂 H 不過）→ 本表為 base 最佳 3 格 + 臂 H 的記錄件讀數，不構成獨立 gate。' if record_only else f'P2 過 gate：{gated}'}\n")
log("W1 日損益歸屬 ts+1 日（L-RL1-01）；cell 日損益 = 逐 4h bar MTM 依 bar 收盤日加總；共現 = W1 最差 5% 日中 cell 亦落自身最差 5% 的比例 / 0.05。\n")
rows = []
for cname in cells:
    s = D[cname]; s = s[(s.index >= W.STAT_START)]
    res = {}
    for lag in (-2, -1, 0, 1, 2):
        wl = w1.copy(); wl.index = wl.index + pd.Timedelta(days=lag); j = pd.concat([wl, s], axis=1, keys=["w1", "c"], join="inner").dropna()
        res[lag] = float(j.w1.corr(j.c)) if len(j) > 50 and j.c.std() > 0 else np.nan
    wl = w1.copy(); wl.index = wl.index + pd.Timedelta(days=1); j = pd.concat([wl, s], axis=1, keys=["w1", "c"], join="inner").dropna()
    active = j[j.c != 0]; corr = res[1]
    wb = j.w1 <= j.w1.quantile(0.05); cb = j.c <= j.c.quantile(0.05); cooc = float((j.c[wb] <= j.c.quantile(0.05)).mean() / 0.05) if wb.sum() else np.nan
    # stacking: vol-parity equal weight
    vw, vc = j.w1.std(), j.c.std(); stack = 0.5 * j.w1 / vw + 0.5 * j.c / vc if vc > 0 else j.w1 / vw
    w1n = j.w1 / vw; ds = sharpe(stack) - sharpe(w1n); boot = block_boot_delta(w1n, stack, A.n_boot) if vc > 0 else np.array([np.nan])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    yr = (j.c.groupby(j.c.index.year).sum() * 1e4).round(0)
    rows.append(dict(cell=cname, n_days=len(j), active_days=int((j.c != 0).sum()), sharpe_cell=sharpe(j.c), sharpe_w1=sharpe(j.w1), yearly_bps=" ".join(f"{y}:{v:+.0f}" for y, v in yr.items()),
                     years_pos=f"{int((yr > 0).sum())}/{len(yr)}", corr_ts1=corr, corr_lag0=res[0],
                     corr_scan=" ".join(f"{k:+d}:{v:+.2f}" for k, v in res.items()), tail_cooc=cooc, dsharpe_stack=ds, ci_lo=lo, ci_hi=hi,
                     indep_gate=bool((corr < 0.5) and (cooc < 2.0)) if np.isfinite(corr) and np.isfinite(cooc) else False, stack_gate=bool(lo > 0)))
R = pd.DataFrame(rows); R["record_only"] = record_only; R.to_csv(OUT / f"p3_indep{SUF}.tsv", sep="\t", index=False)
log(W.md(R[["cell", "n_days", "active_days", "sharpe_cell", "sharpe_w1", "yearly_bps", "years_pos", "corr_ts1", "corr_lag0", "corr_scan", "tail_cooc", "dsharpe_stack", "ci_lo", "ci_hi", "indep_gate", "stack_gate"]], nd=3)); log("")
if record_only:
    log("→ 記錄件：上述 indep / stack 欄位**不是** gate 讀數（cell 本身未過 P2 經濟 gate）；保留供 P4 裁決表「冗餘 / 獨立」欄的方向性參考。")
else:
    ok = R[R.indep_gate & R.stack_gate]
    log(f"→ 同時過獨立 gate 與疊加 bootstrap 的格子：**{len(ok)}/{len(R)}**" + (f"（{ok.cell.tolist()} → R-WSW1-01 候選，記錄件，live 進入由用戶裁決）" if len(ok) else ""))
(OUT / f"p3_report{SUF}.md").write_text("\n".join(LOG) + "\n"); print("written", OUT / f"p3_report{SUF}.md")
