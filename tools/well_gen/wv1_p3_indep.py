"""well_vol1 P3 — independence from W1 + stacking (spec design.md P3; frozen 3b67bf0).
  * cell daily P&L = prediction-gate bracket book (BTC / ETH equal weight, unit notional per bracket, 1-min MTM at UTC midnight) from P2
    reports/cache/p2_daily_{arm}.parquet, valid folds concatenated (2021-01-01 → DEV_END)
  * W1 daily = rl1_common.w1_daily (segment net keyed by decision day) shifted +1 day (accrual day, L-RL1-01); lag scan −2..+2 reported
  * gate: corr < 0.5 ∧ W1 worst-5 % day co-occurrence < 2× ; stacking = W1 + cell vol-parity equal weight, ΔSharpe vs W1 alone,
    paired 7-day block bootstrap (1000) CI95 must exclude 0
  * runs on the Gate-P2 cells; if none passed, the best 3 cells by pred BTC+ETH net (all arms) are reported as RECORD ONLY
Usage: python tools/well_gen/wv1_p3_indep.py [--n_boot 1000] [--seed 0]"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wv1_common as V
from tools.well_gen.rl1_common import w1_daily          # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--n_boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args(); rng = np.random.default_rng(A.seed); OUT = V.REP / "p2"; LOG = []
def log(s=""):
    print(s, flush=True); LOG.append(s)
arms = [a for a in ("4h", "H1", "H1n") if (OUT / f"gate_{a}.tsv").exists()]
G = pd.concat([pd.read_csv(OUT / f"gate_{a}.tsv", sep="\t") for a in arms], ignore_index=True)
gated = G[G.gate]; record_only = len(gated) == 0
cells = gated if len(gated) else G.assign(be=G.pred_btc + G.pred_eth).sort_values("be", ascending=False).head(3)
w1 = w1_daily(); w1.index = pd.DatetimeIndex(w1.index)
def daily_cell(arm, t, k, q, gate="pred"):
    D = pd.read_parquet(V.CACHE / f"p2_daily_{arm}.parquet"); cols = [c for c in D.columns if c.startswith(f"{t}|{k}|{q}|{gate}|f")]
    s = D[cols].sum(1) if len(cols) else pd.Series(dtype=float); s = s[(s.index >= V.FOLD_CUTS[0]) & (s.index < V.DEV_END)]; return s

log(f"# well_vol1 P3 — 對 W1 獨立性 + 疊加（spec {V.SPEC}）\n")
log(f"{'**RECORD ONLY**：P2 無格子過 Gate-P2 → 本表為 pred gate BTC+ETH 淨最高 3 格的記錄件讀數，不構成獨立 gate。' if record_only else f'P2 過 gate：{[(r.arm, r.t, r.k, r.q) for _, r in gated.iterrows()]}'}\n")
log("W1 日損益歸屬 ts+1 日（L-RL1-01）；cell 日損益 = pred gate bracket book（BTC / ETH 等權，1-min MTM 於 UTC 午夜分帳）；共現 = W1 最差 5% 日中 cell 亦落自身最差 5% 的比例 / 0.05。\n")
rows = []
for _, r in cells.iterrows():
    s = daily_cell(r.arm, r.t, r.k, r.q); res = {}
    if len(s) < 50: continue
    for lag in (-2, -1, 0, 1, 2):
        wl = w1.copy(); wl.index = wl.index + pd.Timedelta(days=lag); j = pd.concat([wl, s], axis=1, keys=["w1", "c"], join="inner").dropna()
        res[lag] = float(j.w1.corr(j.c)) if len(j) > 50 and j.c.std() > 0 else np.nan
    wl = w1.copy(); wl.index = wl.index + pd.Timedelta(days=1); j = pd.concat([wl, s], axis=1, keys=["w1", "c"], join="inner").dropna(); corr = res[1]
    wb = j.w1 <= j.w1.quantile(0.05); cooc = float((j.c[wb] <= j.c.quantile(0.05)).mean() / 0.05) if wb.sum() else np.nan
    vw, vc = j.w1.std(), j.c.std(); stack = 0.5 * j.w1 / vw + 0.5 * j.c / vc if vc > 0 else j.w1 / vw; w1n = j.w1 / vw
    ds = V.sharpe_daily(stack) - V.sharpe_daily(w1n); boot = V.block_boot_delta(w1n, stack, rng, A.n_boot) if vc > 0 else np.array([np.nan]); lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    yr = (j.c.groupby(j.c.index.year).sum() * 1e4).round(0)
    rows.append(dict(arm=r.arm, t=r.t, k=r.k, q=r.q, n_days=len(j), active_days=int((j.c != 0).sum()), sharpe_cell=V.sharpe_daily(j.c), sharpe_w1=V.sharpe_daily(j.w1), yearly_bps=" ".join(f"{y}:{v:+.0f}" for y, v in yr.items()),
                     years_pos=f"{int((yr > 0).sum())}/{len(yr)}", corr_ts1=corr, corr_lag0=res[0], corr_scan=" ".join(f"{k_:+d}:{v:+.2f}" for k_, v in res.items()), tail_cooc=cooc, dsharpe_stack=ds, ci_lo=lo, ci_hi=hi,
                     indep_gate=bool((corr < 0.5) and (cooc < 2.0)) if np.isfinite(corr) and np.isfinite(cooc) else False, stack_gate=bool(lo > 0)))
R = pd.DataFrame(rows); R["record_only"] = record_only; R.to_csv(OUT / "p3_indep.tsv", sep="\t", index=False)
log(V.md(R[["arm", "t", "k", "q", "n_days", "active_days", "sharpe_cell", "sharpe_w1", "yearly_bps", "years_pos", "corr_ts1", "corr_lag0", "corr_scan", "tail_cooc", "dsharpe_stack", "ci_lo", "ci_hi", "indep_gate", "stack_gate"]], nd=3)); log("")
if record_only: log("→ 記錄件：上述 indep / stack 欄位**不是** gate 讀數（cell 本身未過 Gate-P2）；保留供 P4 裁決表「冗餘 / 獨立」欄的方向性參考。")
else:
    ok = R[R.indep_gate & R.stack_gate]; log(f"→ 同時過獨立 gate 與疊加 bootstrap 的格子：**{len(ok)}/{len(R)}**" + (f"（{[(r.arm, r.t, r.k, r.q) for _, r in ok.iterrows()]} → R-WV1-01 候選，記錄件，live 進入由用戶裁決）" if len(ok) else ""))
(V.REP / "wv1_p3_indep.md").write_text("\n".join(LOG) + "\n"); print("written")
