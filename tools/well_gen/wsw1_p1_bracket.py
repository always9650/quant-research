"""well_swing1 P1 — unconditional bracket baseline (zero model): 25 cells (t × n) × U9 × every dev bar >= 2020-01-01.
  * per cell: net P&L per bracket in c units (own taker cost; maker 2 bps/leg secondary), trigger rate, win / stop / expiry shares,
    mean holding bars, yearly / symbol replication, daily-Sharpe of the pooled unit-notional book
  * one-directional control: the same bar, only the sig168 (sign C_i − C_{i−42}) side armed → price of "no directional view"
  * supplementary track u8 (unit = 8c, declared in P0, non-preregistered) reported in a separate table
Usage: python tools/well_gen/wsw1_p1_bracket.py"""
from __future__ import annotations
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsw1_common as W

W.REP.mkdir(parents=True, exist_ok=True); LOG = []
def log(s=""):
    print(s, flush=True); LOG.append(s)
YEARS = [2020, 2021, 2022, 2023, 2024]
SUPP = int(np.load(W.REP / "wsw1_p0_supp_mult.npy")[0]) if (W.REP / "wsw1_p0_supp_mult.npy").exists() else 8

SYM = {s: W.build_symbol(s) for s in W.U9}
def sig168(C):
    lc = np.log(C); out = np.zeros(len(C), int); out[W.L168:] = np.sign(lc[W.L168:] - lc[:-W.L168]).astype(int); return out

def run_track(unit_mult: float, tag: str):
    c = W.C_RT * unit_mult; rows = []; daily = {}
    for s in W.U9:
        b = SYM[s]["bars"]; O, H, L, C = (b[k].to_numpy(float) for k in "ohlc"); N = len(C)
        sc = W.bracket_scan(O, H, L, C, c=c) if unit_mult == 1 else W.bracket_scan(O, H, L, C, c=c)
        sc_dir = W.bracket_scan(O, H, L, C, c=c, side=sig168(C))
        m0 = (b.close_time >= W.STAT_START).to_numpy(); years = b.close_time.dt.year.to_numpy(); day = b.close_time.dt.floor("D").to_numpy()
        for t_h, tb in W.T_BARS.items():
            for n in W.LEVELS:
                for variant, scan in (("bracket", sc), ("oneway", sc_dir)):
                    for cost_name, cost in (("taker", W.COST_LEG[s]), ("maker", W.MAKER)):
                        pnl, ent, ek, ex, kind = W.bracket_pnl(scan, C, tb, n, cost, c=c)
                        m = m0 & ((np.arange(N) + tb) < N)
                        for yr in ["all"] + YEARS:
                            my = m if yr == "all" else (m & (years == yr))
                            if my.sum() < 50: continue
                            e = my & ent
                            r = dict(track=tag, sym=s, variant=variant, cost=cost_name, t=t_h, n=n, year=yr, n_bars=int(my.sum()), n_trades=int(e.sum()), trig=float(e.sum() / my.sum()),
                                     net_c=float(np.nanmean(pnl[e])) if e.any() else np.nan, net_bps=float(np.nanmean(pnl[e]) * c * 1e4) if e.any() else np.nan,
                                     win=float((kind[e] == 1).mean()) if e.any() else np.nan, stop=float((kind[e] == 2).mean()) if e.any() else np.nan,
                                     expiry=float((kind[e] == 3).mean()) if e.any() else np.nan, hold_bars=float((ek[e] - scan["entry_k"][e]).mean()) if e.any() else np.nan,
                                     sum_c=float(np.nansum(pnl[e])))
                            rows.append(r)
                        if cost_name == "taker":
                            pb, _ = W.per_bar_pnl(scan, C, tb, n, cost, m, c=c)
                            daily[(variant, t_h, n, s)] = pd.Series(pb, index=day).groupby(level=0).sum()
    return pd.DataFrame(rows), daily

def summarise(df, daily, tag):
    out = []
    for variant in ("bracket", "oneway"):
        for cost in ("taker", "maker"):
            for t_h in W.HORIZONS_H:
                for n in W.LEVELS:
                    q = df[(df.variant == variant) & (df.cost == cost) & (df.t == t_h) & (df.n == n)]
                    a = q[q.year == "all"]; y = q[q.year != "all"]
                    pooled = float(a.sum_c.sum() / max(a.n_trades.sum(), 1))
                    be = a[a.sym.isin(["BTCUSDT", "ETHUSDT"])]; be_net = float(be.sum_c.sum() / max(be.n_trades.sum(), 1))
                    yr = y.groupby("year").sum_c.sum(); years_pos = int((yr > 0).sum()); syms_pos = int((a.sum_c > 0).sum())
                    r = dict(track=tag, variant=variant, cost=cost, t=t_h, n=n, n_trades=int(a.n_trades.sum()), trig=float(a.trig.mean()), net_c=pooled, net_c_btc_eth=be_net,
                             win=float(a.win.mean()), stop=float(a.stop.mean()), expiry=float(a.expiry.mean()), hold_bars=float(a.hold_bars.mean()), years_pos=f"{years_pos}/{len(yr)}", syms_pos=f"{syms_pos}/9",
                             net_c_btc=float(a[a.sym == "BTCUSDT"].net_c.iloc[0]) if (a.sym == "BTCUSDT").any() else np.nan, net_c_eth=float(a[a.sym == "ETHUSDT"].net_c.iloc[0]) if (a.sym == "ETHUSDT").any() else np.nan)
                    if cost == "taker":
                        ds = [daily[(variant, t_h, n, s)] for s in W.U9 if (variant, t_h, n, s) in daily]
                        D = pd.concat(ds, axis=1).fillna(0.0).mean(1); D = D[D.index >= W.STAT_START]
                        r["sharpe_daily"] = float(D.mean() / D.std() * np.sqrt(365)) if D.std() > 0 else np.nan
                    out.append(r)
    return pd.DataFrame(out)

t0 = time.time()
log("# well_swing1 P1 — 無條件 bracket 基線（零模型）+ 單向對照\n")
log(f"U9 × 全 dev bar（dec_time ≥ {W.STAT_START.date()}，視界尾端 ≤ {W.DEV_END.date()}）；主軌 c = 14 bps；成本 = 每幣自身 taker（P0 §5）/ maker 2 bps 副報；net_c = 每筆 bracket 平均淨損益（c 單位）；"
    "sharpe_daily = 全 bar 掛單的 unit-notional book 逐日損益（U9 等權）年化 Sharpe；單向對照 = 同 bar 只掛 sig168 方向那一側。\n")
res = []; summ = []
for mult, tag in ((1, "main"), (SUPP, f"u{SUPP}")):
    df, daily = run_track(mult, tag); res.append(df); sm = summarise(df, daily, tag); summ.append(sm)
    log(f"## 軌 `{tag}`（單位 {14 * mult} bps）\n")
    for variant in ("bracket", "oneway"):
        q = sm[(sm.variant == variant) & (sm.cost == "taker")]
        log(f"### {variant} · taker · 25 格（U9 pooled；net_c 以 {'c' if mult == 1 else 'u'} 為單位）\n")
        log(W.md(q[["t", "n", "n_trades", "trig", "net_c", "net_c_btc", "net_c_eth", "win", "stop", "expiry", "hold_bars", "years_pos", "syms_pos", "sharpe_daily"]], nd=3)); log("")
    qm = sm[(sm.variant == "bracket") & (sm.cost == "maker")]
    log("### bracket · maker 2 bps（副報）\n"); log(W.md(qm[["t", "n", "n_trades", "net_c", "net_c_btc", "net_c_eth", "win", "years_pos", "syms_pos"]], nd=3)); log("")
    pos_cells = sm[(sm.variant == "bracket") & (sm.cost == "taker") & (sm.net_c_btc_eth > 0)]
    log(f"- taker bracket 格於 BTC/ETH pooled 淨 > 0：**{len(pos_cells)}/25**" + (f"（{[(int(r.t), int(r.n), round(r.net_c_btc_eth, 3)) for _, r in pos_cells.iterrows()]}）" if len(pos_cells) else ""))
    yp = sm[(sm.variant == "bracket") & (sm.cost == "taker") & (sm.net_c > 0) & (sm.years_pos.str.split("/").str[0].astype(int) >= 4)]
    log(f"- taker bracket 格 U9 pooled 淨 > 0 且年 ≥ 4/5（P2 需以「超過無條件」計增量者）：**{len(yp)}/25**" + (f"（{[(int(r.t), int(r.n)) for _, r in yp.iterrows()]}）" if len(yp) else ""))
    n12 = sm[(sm.variant == "bracket") & (sm.cost == "taker") & (sm.n.isin([1, 2]))]
    log(f"- n=1 / n=2 格（構造上 n=2 贏為零、n=1 不可交易）淨 < 0 於全部 10 格：**{int((n12.net_c < 0).sum())}/10**；逐幣全負：{int((res[-1][(res[-1].variant == 'bracket') & (res[-1].cost == 'taker') & (res[-1].n.isin([1, 2])) & (res[-1].year == 'all')].net_c < 0).sum())}/{len(res[-1][(res[-1].variant == 'bracket') & (res[-1].cost == 'taker') & (res[-1].n.isin([1, 2])) & (res[-1].year == 'all')])}")
    ow = sm[(sm.cost == "taker")].pivot_table(index=["t", "n"], columns="variant", values="net_c").reset_index(); ow["oneway_minus_bracket"] = ow.oneway - ow.bracket
    log(f"- 單向對照 − bracket（net_c 差，15 個可交易格 n∈{{3,5,8}} 的中位）：**{ow[ow.n.isin([3, 5, 8])].oneway_minus_bracket.median():+.3f}**；單向淨 > 0 格數 {int((ow.oneway > 0).sum())}/25\n")
pd.concat(res).to_csv(W.REP / "wsw1_p1_cells.tsv", sep="\t", index=False); pd.concat(summ).to_csv(W.REP / "wsw1_p1_summary.tsv", sep="\t", index=False)
log(f"耗時 {time.time() - t0:.0f} s。")
(W.REP / "wsw1_p1_bracket.md").write_text("\n".join(LOG) + "\n"); print("written")
