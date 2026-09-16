"""well_vol1 P1 — unconditional short-vol reverse bracket (zero model; spec design.md P1; frozen 3b67bf0).
  * arms: "4h" (4h clock, g from 4h range, t ∈ {4, 24}h), "H1" (1h clock, g from 4h range, t = 4h), "H1n" (1h clock, g from 1h range, t ∈ {1, 4}h)
  * cells: k ∈ {0.5, 1.0, 1.5} × t × s ∈ {2 (main), 1 (sensitivity)} × U9 × every dev decision bar (dec_time >= 2020-01-01, + 24h <= DEV_END)
  * engine: wv1_common.bracket_1min (OCO, strict 1-min crossing fills, TP back to C maker, stop s·g taker, expiry taker, stop-first ties)
  * per cell: fill rate, TP / stop / expiry shares, mean holding minutes, gross bps, net maker bps (own cost), adverse-selection bps,
    yearly / symbol replication, unit-notional daily book Sharpe (U9 equal weight and BTC / ETH equal weight)
  * controls: (a) surrogate re-run 200 = year-wise 7-day block bootstrap of clock bars, bracket judged with clock-bar H/L accounting
    (pessimistic: no TP on the entry bar), g recomputed on the surrogate; the same clock-bar accounting on the real path gives the bias
    (real 1-min − real bar-accounting) used to correct the surrogate before comparing to the 1-min reading; the optimistic bar accounting
    (TP allowed on the entry bar) is reported alongside as the second bias bound; (b) 1-min vs bar accounting difference; (c) one-sided
    control = only the limit that fades sig168 (sell limit when the 168h trend is up) armed → price of "no directional view"
  * H1n P2-opening rule (frozen): any (k, t, s = 2) cell with gross > 0 for BTC and for ETH separately → H1n enters P2
Writes reports/wv1_p1_bracket.md, wv1_p1_cells.tsv, wv1_p1_summary.tsv, wv1_p1_surr.tsv and per-(arm, sym) outcome caches reports/cache/p1_{arm}_{sym}.npz (used by P2).
Usage: python tools/well_gen/wv1_p1_bracket.py [--arms 4h,H1,H1n] [--n_surr 200] [--seed 0]"""
from __future__ import annotations
import argparse, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wv1_common as V

ap = argparse.ArgumentParser(); ap.add_argument("--arms", default="4h,H1,H1n"); ap.add_argument("--n_surr", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args(); rng = np.random.default_rng(A.seed); V.REP.mkdir(parents=True, exist_ok=True); V.CACHE.mkdir(parents=True, exist_ok=True)
ARMS = A.arms.split(","); LOG = []; t0 = time.time()
def log(s=""):
    print(s, flush=True); LOG.append(s)

def cells_of(arm): return [(k, t, s) for k in V.K_LIST for t in V.ARMS[arm]["t_h"] for s in V.S_LIST]
def key(k, t, s): return f"k{k}_t{t}_s{s}"

def sig168_at(sym, dec_time):
    b = V.load_bars(sym, "4h"); lc = np.log(b.c.to_numpy()); sg = np.zeros(len(lc)); sg[42:] = np.sign(lc[42:] - lc[:-42])
    ser = pd.Series(sg, index=b.close_time.to_numpy()); j = np.searchsorted(ser.index.to_numpy(), dec_time.to_numpy(), side="right") - 1
    out = np.zeros(len(dec_time)); ok = j >= 0; out[ok] = ser.to_numpy()[j[ok]]; return out.astype(int)

def g_on_bars(bars_idx: pd.DatetimeIndex, H, L, C, clock: str, g_clock: str, k: float):
    """trailing-median range on the g-clock, evaluated PIT at every clock bar close, from (possibly surrogate) clock bars."""
    if clock == g_clock:
        return k * pd.Series((H - L) / C).rolling(V.TRAIL[g_clock], min_periods=V.TRAIL[g_clock]).median().to_numpy()
    # clock 1h, g-clock 4h: aggregate to 4h groups by open time floor, range of each complete group / its last close, rolling median of 42, PIT at the group close
    grp = bars_idx.floor("4h"); df = pd.DataFrame({"g": grp, "h": H, "l": L, "c": C, "ts": bars_idx})
    agg = df.groupby("g").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("h", "size"), last_ts=("ts", "max"))
    agg = agg[agg.n == 4]; med = ((agg.h - agg.l) / agg.c).rolling(42, min_periods=42).median()
    avail = (agg.last_ts + pd.Timedelta(hours=1)).to_numpy()                      # group complete at the close of its last 1h bar
    close_t = (bars_idx + pd.Timedelta(hours=1)).to_numpy(); j = np.searchsorted(avail, close_t, side="right") - 1
    out = np.full(len(bars_idx), np.nan); ok = j >= 0; out[ok] = med.to_numpy()[j[ok]]; return k * out

FR = {c: V.build_clock(c) for c in sorted({V.ARMS[a]["clock"] for a in ARMS})}
CELLS = []; SUMM = []; SURR = []; H1N_OPEN = {}
log(f"# well_vol1 P1 — 無條件短 vol 反向 bracket（零模型；spec {V.SPEC}）\n")
log(f"U9 × 全 dev 決策 bar（dec_time ≥ {V.STAT_START.date()}、+24h ≤ {V.DEV_END.date()}）；OCO 雙向限價 C(1 ± g)，g = k × trailing 42 根中位 range/C（g-時鐘）；TP 回 C（maker）、停損距進場 s·g（taker）、到期 1-min close（taker）；"
    f"成本 = 每幣自身（BTC/ETH maker 2 / taker 7 bps；其餘 + ws1 slip）；1-min 穿越成交（strict）；替身 {A.n_surr} 條 / 幣（逐年 7 日 block，clock-bar 會計 + 偏誤校正）。\n")
for arm in ARMS:
    clock, gclk = V.ARMS[arm]["clock"], V.ARMS[arm]["g_clock"]; d_all = FR[clock]; bm = V.BAR_MIN[clock]; blk = int(7 * 24 * 60 / bm)
    log(f"## 臂 `{arm}`（時鐘 {clock}、g 時鐘 {gclk}、t ∈ {V.ARMS[arm]['t_h']}h）\n")
    daily = {}
    for s in V.U9:
        d = d_all[d_all.sym == s]; p = V.path_1min(s); dec_min = d.dec_min.to_numpy(); C = d.C.to_numpy(); dt = pd.DatetimeIndex(d.dec_time); rows = d.row.to_numpy()
        years = d.year.to_numpy(); cost = V.COST[s]; side = -sig168_at(s, dt)                     # fade the 168h trend
        b = V.load_bars(s, clock); O, H, L, Cb = (b[k].to_numpy(float) for k in "ohlc")
        cache = {"row": rows, "dec_min": dec_min}
        # surrogate paths (bar accounting) — generated once per symbol, shared by all cells
        surr_bars = [V.block_bootstrap_bars(b, rng, blk) for _ in range(A.n_surr)]
        for (k, t_h, sc) in cells_of(arm):
            g = g_on_bars(b.index, H, L, Cb, clock, gclk, k)[rows]; tmin = t_h * 60; tb = int(t_h * 60 / bm)
            res = V.bracket_1min(p, dec_min, C, g, tmin, float(sc)); net = V.net_of(res, cost["maker"], cost["taker"]); f = res["pos"] != 0
            for kk in ("pos", "kind", "gross", "adverse_bps", "entry_i", "exit_i", "hold_min", "E"): cache[f"{key(k, t_h, sc)}_{kk}"] = res[kk]
            cache[f"{key(k, t_h, sc)}_g"] = g
            dp = V.daily_pnl(p, res, net); daily[(k, t_h, sc, s)] = dp
            for yr in ["all"] + V.YEARS:
                m = np.ones(len(d), bool) if yr == "all" else years == yr
                if m.sum() < 50: continue
                e = m & f
                CELLS.append(dict(arm=arm, sym=s, k=k, t=t_h, s=sc, year=yr, n_bars=int(m.sum()), n_fill=int(e.sum()), fill=float(e.mean() / max(m.mean(), 1e-9)) if m.any() else np.nan,
                                  gross_bps=float(np.nanmean(res["gross"][e]) * 1e4) if e.any() else np.nan, net_bps=float(np.nanmean(net[e]) * 1e4) if e.any() else np.nan, sum_net=float(np.nansum(net[e])),
                                  tp=float((res["kind"][e] == 1).mean()) if e.any() else np.nan, stop=float((res["kind"][e] == 2).mean()) if e.any() else np.nan, expiry=float((res["kind"][e] == 3).mean()) if e.any() else np.nan,
                                  hold_min=float(np.nanmean(res["hold_min"][e])) if e.any() else np.nan, adverse_bps=float(np.nanmean(res["adverse_bps"][e])) if e.any() else np.nan,
                                  long_share=float((res["pos"][e] == 1).mean()) if e.any() else np.nan, g_bps=float(np.nanmedian(g[m]) * 1e4)))
            # one-sided control (s = 2 only) and bar accounting / surrogates (s = 2 only)
            if sc == 2:
                r1 = V.bracket_1min(p, dec_min, C, g, tmin, 2.0, side=side); n1 = V.net_of(r1, cost["maker"], cost["taker"]); f1 = r1["pos"] != 0
                CELLS.append(dict(arm=arm, sym=s, k=k, t=t_h, s="oneway", year="all", n_bars=len(d), n_fill=int(f1.sum()), fill=float(f1.mean()), gross_bps=float(np.nanmean(r1["gross"][f1]) * 1e4) if f1.any() else np.nan,
                                  net_bps=float(np.nanmean(n1[f1]) * 1e4) if f1.any() else np.nan, sum_net=float(np.nansum(n1[f1])), tp=float((r1["kind"][f1] == 1).mean()) if f1.any() else np.nan,
                                  stop=float((r1["kind"][f1] == 2).mean()) if f1.any() else np.nan, expiry=float((r1["kind"][f1] == 3).mean()) if f1.any() else np.nan, hold_min=np.nan,
                                  adverse_bps=float(np.nanmean(r1["adverse_bps"][f1])) if f1.any() else np.nan, long_share=float((r1["pos"][f1] == 1).mean()) if f1.any() else np.nan, g_bps=np.nan))
                g_full = g_on_bars(b.index, H, L, Cb, clock, gclk, k)
                acct = {}
                for mode in ("none", "same_bar"):
                    rb = V.bracket_bars(O, H, L, Cb, g_full, tb, 2.0, entry_tp=mode); nb_ = V.net_of(rb, cost["maker"], cost["taker"])[rows]; fb = rb["pos"][rows] != 0
                    acct[mode] = (float(np.nanmean(nb_[fb]) * 1e4) if fb.any() else np.nan, float(fb.mean()))
                real_1m = float(np.nanmean(net[f]) * 1e4) if f.any() else np.nan
                sv = []
                for (Os, Hs, Ls, Cs) in surr_bars:
                    gs = g_on_bars(b.index, Hs, Ls, Cs, clock, gclk, k); rb = V.bracket_bars(Os, Hs, Ls, Cs, gs, tb, 2.0, entry_tp="none")
                    nb_ = V.net_of(rb, cost["maker"], cost["taker"])[rows]; fb = rb["pos"][rows] != 0; sv.append(float(np.nanmean(nb_[fb]) * 1e4) if fb.any() else np.nan)
                sv = np.array(sv); bias = real_1m - acct["none"][0]
                SURR.append(dict(arm=arm, sym=s, k=k, t=t_h, real_1min=real_1m, real_bar_pess=acct["none"][0], real_bar_opt=acct["same_bar"][0], fill_1min=float(f.mean()), fill_bar=acct["none"][1],
                                 bias_pess=bias, bias_opt=real_1m - acct["same_bar"][0], surr_p50=float(np.nanmedian(sv)), surr_p95=float(np.nanquantile(sv, 0.95)), surr_p05=float(np.nanquantile(sv, 0.05)),
                                 surr_corr_p95=float(np.nanquantile(sv, 0.95)) + bias, surr_corr_p50=float(np.nanmedian(sv)) + bias, beats_surr=bool(real_1m > float(np.nanquantile(sv, 0.95)) + bias),
                                 p_surr=float(np.nanmean(sv + bias >= real_1m))))
        np.savez(V.CACHE / f"p1_{arm}_{s}.npz", **cache)
        log(f"  [{arm} {s}] done ({time.time() - t0:.0f}s)")
    # ── summary per cell ──
    CE = pd.DataFrame([r for r in CELLS if r["arm"] == arm])
    for (k, t_h, sc) in cells_of(arm) + [(k, t, "oneway") for k in V.K_LIST for t in V.ARMS[arm]["t_h"]]:
        a = CE[(CE.k == k) & (CE.t == t_h) & (CE.s == sc) & (CE.year == "all")]; y = CE[(CE.k == k) & (CE.t == t_h) & (CE.s == sc) & (CE.year != "all")]
        pooled = float(a.sum_net.sum() / max(a.n_fill.sum(), 1) * 1e4); be = a[a.sym.isin(V.BE)]; be_net = float(be.sum_net.sum() / max(be.n_fill.sum(), 1) * 1e4)
        yr = y.groupby("year").sum_net.sum() if len(y) else pd.Series(dtype=float)
        r = dict(arm=arm, k=k, t=t_h, s=sc, n_fill=int(a.n_fill.sum()), fill=float(a.fill.mean()), gross_bps=float((a.gross_bps * a.n_fill).sum() / max(a.n_fill.sum(), 1)), net_bps=pooled, net_bps_btc_eth=be_net,
                 net_btc=float(a[a.sym == "BTCUSDT"].net_bps.iloc[0]), net_eth=float(a[a.sym == "ETHUSDT"].net_bps.iloc[0]), gross_btc=float(a[a.sym == "BTCUSDT"].gross_bps.iloc[0]), gross_eth=float(a[a.sym == "ETHUSDT"].gross_bps.iloc[0]),
                 tp=float(a.tp.mean()), stop=float(a.stop.mean()), expiry=float(a.expiry.mean()), hold_min=float(a.hold_min.mean()), adverse_bps=float(a.adverse_bps.mean()), long_share=float(a.long_share.mean()),
                 years_pos=f"{int((yr > 0).sum())}/{len(yr)}" if len(yr) else "-", syms_pos=f"{int((a.sum_net > 0).sum())}/9")
        if sc != "oneway":
            ds = [daily[(k, t_h, sc, s)] for s in V.U9]; D = pd.concat(ds, axis=1).fillna(0.0); D = D[D.index >= V.STAT_START]
            r["sharpe_u9"] = V.sharpe_daily(D.mean(1)); r["sharpe_btc_eth"] = V.sharpe_daily(D[[0, 1]].mean(1))
        SUMM.append(r)
    SM = pd.DataFrame([r for r in SUMM if r["arm"] == arm])
    log(f"### 12 格（s = 2 主 / s = 1 靈敏度）· U9 pooled（net_bps = 每筆成交 bracket 平均淨損益，maker 端、自身成本；BTC / ETH 另列）\n")
    log(V.md(SM[SM.s != "oneway"][["k", "t", "s", "n_fill", "fill", "gross_bps", "net_bps", "net_bps_btc_eth", "gross_btc", "net_btc", "gross_eth", "net_eth", "tp", "stop", "expiry", "hold_min", "adverse_bps", "long_share", "years_pos", "syms_pos", "sharpe_u9", "sharpe_btc_eth"]], nd=2)); log("")
    log("### 單側對照（只掛 fade-sig168 那一側；s = 2）\n")
    ow = SM[SM.s == "oneway"][["k", "t", "n_fill", "fill", "gross_bps", "net_bps", "net_btc", "net_eth", "tp", "stop", "expiry", "adverse_bps", "years_pos", "syms_pos"]]
    log(V.md(ow, nd=2));
    j = SM[(SM.s == 2)][["k", "t", "net_bps"]].merge(SM[SM.s == "oneway"][["k", "t", "net_bps"]], on=["k", "t"], suffixes=("_bracket", "_oneway")); j["oneway_minus_bracket"] = j.net_bps_oneway - j.net_bps_bracket
    log(f"\n→ 單側 − bracket（net_bps，格中位）：**{j.oneway_minus_bracket.median():+.2f}**；單側淨 > 0 格數 {int((ow.net_bps > 0).sum())}/{len(ow)}\n")
    SR = pd.DataFrame([r for r in SURR if r["arm"] == arm])
    log("### 替身重跑（clock-bar 會計、逐年 7 日 block、200 條）與會計偏誤（BTC / ETH；其餘見 tsv）\n")
    sr = SR[SR.sym.isin(V.BE)][["sym", "k", "t", "fill_1min", "fill_bar", "real_1min", "real_bar_pess", "real_bar_opt", "bias_pess", "bias_opt", "surr_p50", "surr_p95", "surr_corr_p50", "surr_corr_p95", "beats_surr", "p_surr"]]
    log(V.md(sr, nd=2)); log("")
    agg = SR.groupby(["k", "t"]).agg(real_1min=("real_1min", "mean"), bar_pess=("real_bar_pess", "mean"), bar_opt=("real_bar_opt", "mean"), surr_corr_p50=("surr_corr_p50", "mean"), beats=("beats_surr", "sum")).reset_index()
    log("U9 平均（beats = 真實 1-min > 偏誤校正後替身 p95 的幣數 /9）：\n"); log(V.md(agg, nd=2)); log("")
    # verdicts
    main = SM[(SM.s == 2)]; pos_be = main[(main.net_btc > 0) & (main.net_eth > 0)]; pos_pool = main[(main.net_bps > 0) & (main.years_pos.str.split("/").str[0].astype(int) >= 4)]
    log(f"- s = 2 格於 BTC 與 ETH **各自**淨 > 0：**{len(pos_be)}/{len(main)}**" + (f"（{[(r.k, r.t) for _, r in pos_be.iterrows()]}）" if len(pos_be) else ""))
    log(f"- s = 2 格 U9 pooled 淨 > 0 且年 ≥ 4/5（P2 增量以「超過無條件」計者）：**{len(pos_pool)}/{len(main)}**" + (f"（{[(r.k, r.t) for _, r in pos_pool.iterrows()]}）" if len(pos_pool) else ""))
    gross_pos = main[(main.gross_btc > 0) & (main.gross_eth > 0)]
    log(f"- s = 2 格於 BTC 與 ETH 各自 **gross > 0**：**{len(gross_pos)}/{len(main)}**" + (f"（{[(r.k, r.t) for _, r in gross_pos.iterrows()]}）" if len(gross_pos) else ""))
    if arm == "H1n":
        H1N_OPEN["open"] = len(gross_pos) > 0; H1N_OPEN["cells"] = [(r.k, r.t) for _, r in gross_pos.iterrows()]
        log(f"- **H1n P2 開啟條件**（任一 (k, t, s=2) 格於 BTC 與 ETH 各自 gross > 0）：{'**成立 → H1n 進 P2**' if H1N_OPEN['open'] else '**不成立 → H1n 於 P1 收口，只留記錄件**'}")
    log("")
pd.DataFrame(CELLS).to_csv(V.REP / "wv1_p1_cells.tsv", sep="\t", index=False); pd.DataFrame(SUMM).to_csv(V.REP / "wv1_p1_summary.tsv", sep="\t", index=False); pd.DataFrame(SURR).to_csv(V.REP / "wv1_p1_surr.tsv", sep="\t", index=False)
if H1N_OPEN: (V.CACHE / "h1n_open.txt").write_text(str(H1N_OPEN["open"]))
log("## 判定\n")
SMa = pd.DataFrame(SUMM)
log(f"- 凍結預測 P-4：gross 正（4h 負自相關 + 限價回歸）、net maker 負於 k ≤ 1.0 全格、k = 1.5 成交率 < 30%、逆選擇 −3～−8 bps → 逐項見上表；**P-8** 4h 會計 vs 1-min 差於 k = 0.5 最大 → 見替身表 bias 欄。")
log(f"- 4h 主臂 s=2 六格 net_bps（U9 pooled）：{[(r.k, r.t, round(r.net_bps, 2)) for _, r in SMa[(SMa.arm == '4h') & (SMa.s == 2)].iterrows()]}")
log(f"\n耗時 {time.time() - t0:.0f} s。")
(V.REP / "wv1_p1_bracket.md").write_text("\n".join(LOG) + "\n"); print("written")
