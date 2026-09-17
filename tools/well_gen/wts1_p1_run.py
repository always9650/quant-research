"""well_trendsess1 P1 — 36 gate cells + contrasts + N1 (trend placebo) + N2 (session-label rotation) + W1 independence.
Spec: autoresearch/well_trendsess1/design.md (frozen d5d2a36). Writes reports/wts1_p1_trendsess.md / .tsv and wts1_results.tsv."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wts1_common import *          # noqa: F401,F403,E402
from tools.well_gen.rl1_common import w1_daily    # noqa: E402

N_NULL = int(__import__("os").environ.get("WTS1_NNULL", 400))
GATE_TRENDS = ("T168", "Tagree")
ALPHA = {"donch": 0.05 / 8, "zz": 0.05 / 8, "sess_open": 0.05 / 2}


# ─────────────────────────── fast basket machinery ───────────────────────────
class Basket:
    """Trades -> (day, sym) flat index; alive mask; Sharpe of the cross-symbol mean of per-symbol daily sums."""
    def __init__(self, day: np.ndarray, sym_idx: np.ndarray, alive: np.ndarray, day0: int):
        self.nd, self.ns = alive.shape; self.alive = alive; self.day0 = day0
        self.flat = (day - day0) * self.ns + sym_idx
        self.n_alive = alive.sum(1)
        self.valid = self.n_alive > 0
    def daily(self, net: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        w = net if mask is None else net * mask
        M = np.bincount(self.flat, weights=w, minlength=self.nd * self.ns).reshape(self.nd, self.ns)
        return (M * self.alive).sum(1)[self.valid] / self.n_alive[self.valid]
    def sharpe(self, net, mask=None) -> float:
        return sharpe(self.daily(net, mask))
    def days(self) -> np.ndarray:
        return (np.arange(self.nd) + self.day0)[self.valid]


def build():
    tabs, sos, Tmin, cmaps = [], [], {}, {}
    for sym in UNIVERSE9:
        p = load_1min(sym); tr = trend_per_minute(sym, p["m"]); cmap, day0 = session_class_map(p)
        df = trade_table(sym, p, tr, cmap, day0); so = sess_open_table(sym, p, tr, cmap, day0)
        tabs.append(df); sos.append(so)
        Tmin[sym] = {t: tr[t].astype(np.int8) for t in TRENDS}; cmaps[sym] = (cmap, day0, p["m"])
        print(f"  {sym}: trades {len(df)}, sess_open runs {len(so)}", flush=True)
    return pd.concat(tabs, ignore_index=True), pd.concat(sos, ignore_index=True), Tmin, cmaps


def alive_matrix(cmaps, d0, d1):
    nd = d1 - d0 + 1; A = np.zeros((nd, len(UNIVERSE9)), bool)
    for j, s in enumerate(UNIVERSE9):
        cmap, day0, m = cmaps[s]; first = max(int(m[0] // 1440), int(STAT_START.value // 86_400_000_000_000)); last = int(m[-1] // 1440)
        A[max(first - d0, 0):last - d0 + 1, j] = True
    return A


def main():
    t0 = time.time(); print("build tables ...", flush=True)
    df, so, Tmin, cmaps = build()
    d0 = int(STAT_START.value // 86_400_000_000_000); d1 = int(max(df.day.max(), so.day.max()))
    alive = alive_matrix(cmaps, d0, d1); sym_ix = {s: j for j, s in enumerate(UNIVERSE9)}
    df["sym_ix"] = df.sym.map(sym_ix); so["sym_ix"] = so.sym.map(sym_ix)
    rng = np.random.default_rng(20260917)

    # ── per-symbol shift draws for N1 (minutes) and N2 (hours), shared across cells ──
    n_min = {s: len(cmaps[s][2]) for s in UNIVERSE9}
    K1 = {s: rng.integers(30 * 1440, n_min[s] - 30 * 1440, size=N_NULL) for s in UNIVERSE9}
    R2 = {s: rng.integers(1, 24, size=N_NULL) for s in UNIVERSE9}

    def T_draw(tab: pd.DataFrame, trend: str, i: int) -> np.ndarray:
        out = np.zeros(len(tab), np.int8)
        for s in UNIVERSE9:
            k = (tab.sym == s).to_numpy()
            if not k.any(): continue
            e0 = tab.e0.to_numpy()[k]; n = n_min[s]
            out[k] = Tmin[s][trend][(e0 - K1[s][i]) % n]
        return out

    def cls_draw(tab: pd.DataFrame, i: int) -> np.ndarray:
        out = np.full(len(tab), -1, np.int8)
        for s in UNIVERSE9:
            k = (tab.sym == s).to_numpy()
            if not k.any(): continue
            cmap, day0, _ = cmaps[s]
            out[k] = cmap[tab.day.to_numpy()[k] - day0, (tab.hour.to_numpy()[k] + R2[s][i]) % 24]
        return out

    # ── W1 reference (maker, ts+1 day alignment) ──
    w1 = w1_daily(); w1.index = pd.DatetimeIndex(w1.index) + pd.Timedelta(days=1)
    w1_day = pd.Series(w1.to_numpy(), index=(w1.index.asi8 // 86_400_000_000_000))
    w1_day = w1_day[(w1_day.index >= d0) & (w1_day.index <= d1)]

    rows, cells_daily = [], {}
    # ═══════════ rule sources ═══════════
    for src in SRCS:
        for exit_ in EXITS + (MFE,):
            W = W60 if exit_ == "he_W60" else W300
            col = {"he_W60": "he", "he_W300": "he", "tp1_W300": "tp1", "tp2_W300": "tp2", MFE: "mfe"}[exit_]
            t = df[(df.src == src) & (df.W == W)].reset_index(drop=True)
            gross = t[col].to_numpy(float); B = Basket(t.day.to_numpy(), t.sym_ix.to_numpy(), alive, d0)
            d = t.d.to_numpy(); cls = t.cls.to_numpy()
            CD = [cls_draw(t, i) for i in range(N_NULL)] if exit_ != MFE else None
            for trend in TRENDS:
                T = t[trend].to_numpy()
                TD = [T_draw(t, trend, i) for i in range(N_NULL)] if exit_ != MFE else None
                with_m = (d == T) & (T != 0); against_m = (d == -T) & (T != 0)
                for cname, cmask in (("hot", cls == 0), ("cold", cls == 1), ("mid", cls == 2), ("all", np.ones(len(t), bool))):
                    for side, sm in (("with", with_m), ("against", against_m)):
                        mk = sm & cmask
                        st = cell_stats(t[mk], col, pd.DataFrame(alive, index=np.arange(d0, d1 + 1), columns=UNIVERSE9)) if mk.sum() >= 20 else dict(n=int(mk.sum()))
                        st.pop("_daily_taker", None)
                        rec = dict(src=src, exit=exit_, trend=trend, cls=cname, side=side, **st)
                        if exit_ != MFE and side == "with" and mk.sum() >= 20:
                            net_t = gross - 2 * TAKER; net_g = gross
                            # N1: trend placebo -> re-select the with-trend subset; stat = taker Sharpe (and with-against gross Δ)
                            sh_act = B.sharpe(net_t, mk); d_act = B.sharpe(net_g, mk) - (B.sharpe(net_g, against_m & cmask) if (against_m & cmask).sum() >= 20 else np.nan)
                            null_sh = np.empty(N_NULL); null_d = np.empty(N_NULL)
                            for i in range(N_NULL):
                                Ti = TD[i]; wm = (d == Ti) & (Ti != 0) & cmask; am = (d == -Ti) & (Ti != 0) & cmask
                                null_sh[i] = B.sharpe(net_t, wm); null_d[i] = B.sharpe(net_g, wm) - B.sharpe(net_g, am)
                            rec.update(p_N1=float(np.mean(null_sh >= sh_act)), N1_p95=float(np.nanpercentile(null_sh, 95)),
                                       d_with_against_gross=float(d_act), p_N1_delta=float(np.mean(null_d >= d_act)), N1_delta_p95=float(np.nanpercentile(null_d, 95)))
                            # against-trend cell taker Sharpe for the table
                            rec["sh_taker_against"] = B.sharpe(net_t, against_m & cmask) if (against_m & cmask).sum() >= 20 else np.nan
                            # W1 independence (taker daily of the cell)
                            db = pd.Series(B.daily(net_t, mk), index=B.days())
                            j = db.index.intersection(w1_day.index); a, b = db.loc[j], w1_day.loc[j]
                            rec["corr_W1"] = float(np.corrcoef(a, b)[0, 1]) if len(j) > 30 else np.nan
                            q = np.nanpercentile(b, 5); worst = b <= q
                            rec["cooc_5pct"] = float((a[worst] <= np.nanpercentile(a, 5)).mean() / 0.05) if worst.sum() > 5 else np.nan
                            # overlay: W1 (maker, fraction of notional) + cell (bps -> fraction) equal notional
                            rec["overlay_dSharpe"] = float(sharpe(b + a / 1e4) - sharpe(b)) if len(j) > 30 else np.nan
                            cells_daily[(src, exit_, trend, cname)] = db
                        rows.append(rec)
                # N2: hot - cold Δ taker Sharpe on the with-trend subset, null = per-symbol rotation of the hour -> class map
                if exit_ != MFE and trend in GATE_TRENDS:
                    net_t = gross - 2 * TAKER
                    d_act = B.sharpe(net_t, with_m & (cls == 0)) - B.sharpe(net_t, with_m & (cls == 1))
                    g_act = B.sharpe(gross, with_m & (cls == 0)) - B.sharpe(gross, with_m & (cls == 1))
                    null = np.empty(N_NULL); nullg = np.empty(N_NULL)
                    for i in range(N_NULL):
                        ci = CD[i]; h_, c_ = with_m & (ci == 0), with_m & (ci == 1)
                        null[i] = B.sharpe(net_t, h_) - B.sharpe(net_t, c_); nullg[i] = B.sharpe(gross, h_) - B.sharpe(gross, c_)
                    rows.append(dict(src=src, exit=exit_, trend=trend, cls="hot-cold", side="with", n=int(with_m.sum()), sh_taker=float(d_act),
                                     p_N2=float(np.mean(null >= d_act)), p_N2_two=float(np.mean(np.abs(null) >= abs(d_act))), N2_p95=float(np.nanpercentile(null, 95)), N2_p05=float(np.nanpercentile(null, 5)),
                                     d_gross=float(g_act), p_N2_gross_two=float(np.mean(np.abs(nullg) >= abs(g_act))), N2g_p05=float(np.nanpercentile(nullg, 5)), N2g_p95=float(np.nanpercentile(nullg, 95))))
            print(f"  {src} {exit_} done {time.time() - t0:.0f}s", flush=True)

    # ═══════════ sess_open ═══════════
    for trend in TRENDS:
        t = so[so.trend == trend].reset_index(drop=True)
        raw = (t.he / t.d).to_numpy(float)                       # undirected run return (bps)
        B = Basket(t.day.to_numpy(), t.sym_ix.to_numpy(), alive, d0); cls = t.cls.to_numpy(); d = t.d.to_numpy()
        for cname, cmask in (("hot", cls == 0), ("cold", cls == 1)):
            st = cell_stats(t[cmask], "he", pd.DataFrame(alive, index=np.arange(d0, d1 + 1), columns=UNIVERSE9)); st.pop("_daily_taker", None)
            rec = dict(src="sess_open", exit="run_end", trend=trend, cls=cname, side="with", runs_per_day=float(cmask.sum() / alive.sum()), len_min_med=float(t.len_min[cmask].median()), **st)
            net_t = d * raw - 2 * TAKER; sh_act = B.sharpe(net_t, cmask)
            null = np.empty(N_NULL)
            for i in range(N_NULL):
                Ti = T_draw(t, trend, i).astype(float); null[i] = B.sharpe(Ti * raw - 2 * TAKER, cmask & (Ti != 0))
            rec.update(p_N1=float(np.mean(null >= sh_act)), N1_p95=float(np.nanpercentile(null, 95)))
            db = pd.Series(B.daily(net_t, cmask), index=B.days()); j = db.index.intersection(w1_day.index); a, b = db.loc[j], w1_day.loc[j]
            rec["corr_W1"] = float(np.corrcoef(a, b)[0, 1]); q = np.nanpercentile(b, 5); worst = b <= q
            rec["cooc_5pct"] = float((a[worst] <= np.nanpercentile(a, 5)).mean() / 0.05); rec["overlay_dSharpe"] = float(sharpe(b + a / 1e4) - sharpe(b))
            rows.append(rec)
        if trend in GATE_TRENDS:
            net_t = d * raw - 2 * TAKER; d_act = B.sharpe(net_t, cls == 0) - B.sharpe(net_t, cls == 1); null = np.empty(N_NULL)
            for i in range(N_NULL):
                ci = cls_draw(t, i); null[i] = B.sharpe(net_t, ci == 0) - B.sharpe(net_t, ci == 1)
            rows.append(dict(src="sess_open", exit="run_end", trend=trend, cls="hot-cold", side="with", n=len(t), sh_taker=float(d_act),
                             p_N2=float(np.mean(null >= d_act)), p_N2_two=float(np.mean(np.abs(null) >= abs(d_act))), N2_p95=float(np.nanpercentile(null, 95)), N2_p05=float(np.nanpercentile(null, 5))))
    print(f"  sess_open done {time.time() - t0:.0f}s", flush=True)

    # ═══════════ references: all-day 4h hold of T168 (taker on flips) and W1 maker ═══════════
    ref = []
    for trend in GATE_TRENDS:
        nets = {}
        for s in UNIVERSE9:
            a = np.load(ROOT / "Datas" / "universal" / f"{s}_4hour.npy"); om = a[:, 0].astype(np.int64) // 60; C = a[:, 4].astype(float)
            o = np.argsort(om); om, C = om[o], C[o]; n = len(C)
            t168 = np.zeros(n); t720 = np.zeros(n); t168[L168:] = np.sign(C[L168:] - C[:-L168]); t720[L720:] = np.sign(C[L720:] - C[:-L720])
            T = t168 if trend == "T168" else np.where(t168 == t720, t168, 0.0)
            r = np.concatenate([[0.0], np.diff(np.log(C))]) * 1e4; p_lag = np.concatenate([[0.0], T[:-1]]); legs = np.abs(np.diff(np.concatenate([[0.0], T])))
            net = p_lag * r - legs * TAKER; day = (om + 240) // 1440
            k = (day >= d0) & (day <= d1); nets[s] = pd.Series(net[k]).groupby(day[k]).sum()
        panel = pd.DataFrame(nets).reindex(np.arange(d0, d1 + 1)); A = pd.DataFrame(alive, index=np.arange(d0, d1 + 1), columns=UNIVERSE9)
        db = panel.where(A).mean(axis=1).dropna()
        ref.append(dict(ref=f"allday_{trend}_4h_taker", sh=sharpe(db), bps_day=float(db.mean())))
    ref.append(dict(ref="W1_maker(wg1, ts+1)", sh=sharpe(w1_day * 1e4), bps_day=float(w1_day.mean() * 1e4)))
    ref = pd.DataFrame(ref)

    res = pd.DataFrame(rows)
    res.to_csv(REP / "wts1_p1_cells.tsv", sep="\t", index=False)
    write_report(res, ref, time.time() - t0)


def write_report(res: pd.DataFrame, ref: pd.DataFrame, secs: float):
    g = res[(res.side == "with") & (res.cls.isin(["hot", "cold"])) & (res.trend.isin(GATE_TRENDS)) & (res.exit != MFE)].copy()
    g["alpha"] = g.src.map(ALPHA)
    g["econ"] = (g.sh_taker > 0.5) & (g.p_N1 < g.alpha) & (g.years_pos >= 4) & (g.syms_pos >= 6)
    g["indep"] = g.econ & (g.corr_W1 < 0.5) & (g.cooc_5pct < 2.0)
    g["be_leg"] = g.gross_bps / 2.0                     # break-even cost per leg (bps)
    n_gate = len(g); n_econ = int(g.econ.sum()); n_indep = int(g.indep.sum())
    cols = ["src", "exit", "trend", "cls", "n", "gross_bps", "be_leg", "net_taker_bps", "hit", "sh_gross", "sh_maker", "sh_taker", "sh_taker_against", "d_with_against_gross", "p_N1", "p_N1_delta", "years_pos", "syms_pos", "corr_W1", "cooc_5pct", "overlay_dSharpe", "econ"]
    # prediction checks
    he = g[g.exit.isin(["he_W60", "he_W300"])]
    p1 = int((he.sh_taker <= 0.5).sum()); p1n = len(he)
    he60_neg = int((g[g.exit == "he_W60"].net_taker_bps < 0).sum()); he60n = len(g[g.exit == "he_W60"])
    p2 = int((he.d_with_against_gross > 0).sum()); p2_sig = int((g.p_N1_delta < g.alpha).sum())
    hc = res[(res.cls == "hot-cold") & (res.trend.isin(GATE_TRENDS))]
    p3_in = int(((hc.sh_taker <= hc.N2_p95) & (hc.sh_taker >= hc.N2_p05)).sum()); p3n = len(hc)
    cold_ge_hot = int((hc.sh_taker < 0).sum())
    mfe = res[(res.exit == MFE) & (res.side == "with") & (res.cls == "all")]
    tp = g[g.exit.isin(["tp1_W300", "tp2_W300"])]; he3 = g[g.exit == "he_W300"].set_index(["src", "trend", "cls"]).sh_taker
    tp_vs_he = tp.apply(lambda r: r.sh_taker - he3.get((r.src, r.trend, r.cls), np.nan), axis=1)
    so = res[(res.src == "sess_open") & (res.cls.isin(["hot", "cold"])) & (res.trend.isin(GATE_TRENDS))]
    allday = ref.set_index("ref").sh
    rep_layer = res[((res.side == "against") | (res.cls.isin(["mid", "all"])) | (res.trend == "T720")) & (res.exit != MFE) & (res.cls != "hot-cold") & (res.src != "sess_open")]
    L = ["# P1 — 趨勢 × 冷 / 熱時段 × 6b he / mfe 順勢 replay（well_trendsess1）", "",
         f"spec design.md（凍結 d5d2a36）。U9 1-min，統計窗 2020-01-01 → 2024-12-10；N1 / N2 各 {N_NULL} 抽；gate 成本 taker 7 bps/leg（maker 併報）。執行 {secs / 60:.1f} min。", "",
         f"## 結論一行：gate cells **econ {n_econ}/{n_gate}、indep {n_indep}/{n_gate}、立案 {n_indep}/{n_gate}**", "",
         "## 參照", md(ref), "",
         "## Gate cells（順勢子集；T ∈ {T168, Tagree} × src × exit × {hot, cold}）",
         md(g[cols].sort_values(["src", "exit", "trend", "cls"]), 3), "",
         "`sh_taker_against` = 同 cell 逆勢子集的 taker Sharpe；`d_with_against_gross` = 順勢 − 逆勢 gross Sharpe（N1 分佈給 `p_N1_delta`）；`be_leg` = 損益兩平的每腿成本（gross / 2，bps）；`corr_W1` / `cooc_5pct` 對 W1 日損益（ts+1 日）；`overlay_dSharpe` = 等額疊加 W1 的 ΔSharpe。", "",
         "## hot − cold Δ taker Sharpe（順勢子集）與 N2 時段標籤旋轉 null", md(hc[["src", "exit", "trend", "n", "sh_taker", "N2_p05", "N2_p95", "p_N2_two", "d_gross", "N2g_p05", "N2g_p95", "p_N2_gross_two"]].rename(columns={"sh_taker": "d_taker"}), 3), "",
         "## mfe_W300 天花板（未來定義、不進 gate）與 capture", md(mfe[["src", "trend", "n", "gross_bps", "sh_gross", "hit"]], 3), "",
         "## sess_open（時段內順勢持有；每個連續 hot / cold 小時區塊一筆、兩腿）",
         md(res[(res.src == "sess_open")][["trend", "cls", "n", "runs_per_day", "len_min_med", "gross_bps", "net_taker_bps", "sh_gross", "sh_maker", "sh_taker", "p_N1", "years_pos", "syms_pos", "corr_W1", "cooc_5pct", "overlay_dSharpe", "p_N2_two"]], 3), "",
         "## 報告層：mid / all-day 與逆勢、T720", md(rep_layer[["src", "exit", "trend", "cls", "side", "n", "gross_bps", "net_taker_bps", "sh_gross", "sh_taker"]].sort_values(["src", "exit", "trend", "cls", "side"]), 3), "",
         "## 預測對照", 
         f"- **P-1** he cells taker Sharpe ≤ 0.5：**{p1}/{p1n}**（預測 ≥ 15/16）；he_W60 每筆 taker 淨值 < 0：**{he60_neg}/{he60n}**；he_W300 gross/筆 = {g[g.exit == 'he_W300'].gross_bps.min():.1f}～{g[g.exit == 'he_W300'].gross_bps.max():.1f} bps。",
         f"- **P-2** 順勢 − 逆勢 Δ gross Sharpe > 0：he cells **{p2}/{len(he)}**（預測 ≥ 12/16）、全 gate cells {int((g.d_with_against_gross > 0).sum())}/{n_gate}；Δ 過 α 的 cell **{p2_sig}/{n_gate}**（預測 ≤ 4/32）。",
         f"- **P-3** hot − cold Δ 落 N2 [p05, p95] 內：**{p3_in}/{p3n}**（預測 ≥ 30/36 的對應口徑）；Δ < 0（cold 側較高）：{cold_ge_hot}/{p3n}；因時段分層過 econ 的 cell：{n_econ}。",
         f"- **P-4** mfe 天花板 gross/筆 {mfe.gross_bps.min():.0f}～{mfe.gross_bps.max():.0f} bps（預測 ≥ 40）；tp capture = tp gross / mfe gross 見下；tp − he_W300 taker ΔSharpe 中位 **{tp_vs_he.median():+.3f}**（預測 ≤ 0），> 0 的 cell {int((tp_vs_he > 0).sum())}/{len(tp)}。",
         f"- **P-5** sess_open taker Sharpe：{', '.join(f'{r.trend}/{r.cls} {r.sh_taker:+.2f}' for r in so.itertuples())}；all-day 4h taker：T168 {allday.get('allday_T168_4h_taker', np.nan):+.2f}、Tagree {allday.get('allday_Tagree_4h_taker', np.nan):+.2f}；W1 maker {allday.iloc[-1]:+.2f}。",
         f"- **P-6** 立案 {n_indep}/{n_gate}。", ""]
    # capture table
    cap = []
    for src in SRCS:
        for trend in GATE_TRENDS:
            base = res[(res.exit == MFE) & (res.side == "with") & (res.cls == "all") & (res.src == src) & (res.trend == trend)].gross_bps
            for ex in ("he_W300", "tp1_W300", "tp2_W300"):
                r = res[(res.exit == ex) & (res.side == "with") & (res.cls == "all") & (res.src == src) & (res.trend == trend)]
                if len(r) and len(base): cap.append(dict(src=src, trend=trend, exit=ex, gross_bps=float(r.gross_bps.iloc[0]), mfe_bps=float(base.iloc[0]), capture=float(r.gross_bps.iloc[0] / base.iloc[0])))
    L += ["### capture（all-day 順勢子集；gross / mfe gross）", md(pd.DataFrame(cap), 3), ""]
    (REP / "wts1_p1_trendsess.md").write_text("\n".join(L))
    # campaign TSV (§0.2 schema)
    best = g.sort_values("sh_taker", ascending=False).iloc[0]
    tsv = REP.parent / "wts1_results.tsv"
    pd.DataFrame([dict(trial="wts1_p1", project_name="well_trendsess1", sharpe=round(float(best.sh_taker), 3), sortino="", cagr="", max_dd="", win_rate=round(float(best.hit), 3),
                       total_trades=int(g.n.sum()), decision=("GateFail" if n_indep == 0 else "Go"), report_link="reports/wts1_p1_trendsess.md",
                       note=f"econ {n_econ}/{n_gate} indep {n_indep}/{n_gate}; best cell {best.src}/{best.exit}/{best.trend}/{best.cls}")]).to_csv(tsv, sep="\t", index=False)
    print(f"econ {n_econ}/{n_gate} indep {n_indep}/{n_gate}; report -> {REP / 'wts1_p1_trendsess.md'}")


if __name__ == "__main__":
    main()
