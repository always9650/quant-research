"""well_vol1 P2 — gated short-vol reverse bracket, three gates in one frame (spec design.md P2 / Q5 / Q6; frozen 3b67bf0).
  * cells: arm ∈ {4h, H1, H1n (only if the P1 opening rule fired)} × (k, t, s = 2) × q ∈ {0.7, 0.8, 0.9}
  * prediction gate: best L2 variant per fold (L2 / L2+1m / L2+ivrv chosen by calibration-slice AUC, fixed on valid) → calibrated P(y_rng = 0)
    >= cal-slice quantile q; q = 0.9 uses the MSP band [p90, p99] (top 1 % dropped)
  * state gate (level-matched control): per fold × symbol the SAME number of valid bars, lowest trailing RV_168h (state_rv) / lowest last-bar range (state_rng)
  * HAR gate: same counts, lowest HAR-full predicted log RV
  * N0 gate: prediction gate rebuilt from the L2+N0 model → noise anchor = |net(N0 gate) − net(prediction gate)|
  * null: 300 draws of the same counts of random valid bars per fold × symbol (no vol matching — vol is the signal under test)
  * Gate-P2 (cell × q): pred net maker BTC > 0 and ETH > 0 in >= 2/3 folds ∧ pred BTC+ETH > random p95 in >= 2/3 folds ∧ ΔSharpe(pred − state_rv)
    paired 7-day block bootstrap (1000) CI95 excludes 0 ∧ (pred − state_rv) > anchor ∧ years >= 3/4 ∧ q-axis monotone (adjacent q same sign)
  * LOSO (BTC, ETH) for passing cells; cost sensitivity maker 3 / taker 10 (report only); H1 vs 4h same-(k, t) difference
Reads reports/cache/{frame,p0_pred,p0_cal}_{clock}.parquet and p1_{arm}_{sym}.npz. Writes reports/wv1_p2_gate.md, reports/p2/*.tsv, reports/cache/p2_daily_{arm}.parquet.
Usage: python tools/well_gen/wv1_p2_gate.py [--arms 4h,H1,auto] [--n_null 300] [--n_boot 1000] [--seed 0]"""
from __future__ import annotations
import argparse, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wv1_common as V

ap = argparse.ArgumentParser(); ap.add_argument("--arms", default="4h,H1,auto"); ap.add_argument("--n_null", type=int, default=300); ap.add_argument("--n_boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no_loso", action="store_true")
A = ap.parse_args(); rng = np.random.default_rng(A.seed); OUT = V.REP / "p2"; OUT.mkdir(parents=True, exist_ok=True)
ARMS = [a for a in A.arms.split(",") if a != "auto"]
if "auto" in A.arms.split(","):
    fh = V.CACHE / "h1n_open.txt"
    if fh.exists() and fh.read_text().strip() == "True": ARMS.append("H1n")
LOG = []; t0 = time.time()
def log(s=""):
    print(s, flush=True); LOG.append(s)
GATES = ["pred", "N0", "state_rv", "state_rng", "har"]; VARS = ["L2", "L2+1m", "L2+ivrv"]

log(f"# well_vol1 P2 — 三 gate 同框（spec {V.SPEC}）\n")
log(f"臂 {ARMS}（H1n 依 P1 開啟條件 {'開' if 'H1n' in ARMS else '關'}）；q ∈ {V.Q_LIST}（q=0.9 套 MSP 帶 p90–p99）；狀態 gate = 同折同幣同數量最低 rv168 / 最低上一 bar range；HAR gate = 同數量最低 HAR-full ŷ；"
    f"N0 gate = L2+N0 模型同構；隨機 null {A.n_null} 抽；paired 7 日 block bootstrap {A.n_boot}；成本 maker 端自身成本（BTC/ETH 2/7 bps）；s = 2 主。\n")

ROWS = []; DAILY = {}; CHOSEN = []; LOSO = []; COSTS = []
for arm in ARMS:
    clock = V.ARMS[arm]["clock"]; d = V.build_clock(clock); FE = V.l2_feature_sets(d, V.T_H[clock][0], clock)
    PRED = pd.read_parquet(V.CACHE / f"p0_pred_{clock}.parquet"); CALD = pd.read_parquet(V.CACHE / f"p0_cal_{clock}.parquet"); FOLDS = V.fold_masks(d.dec_time)
    sym = d.sym.to_numpy(); year = d.year.to_numpy(); rv168 = d.rv168.to_numpy(); prng = d.prev_range.to_numpy()
    # P1 caches aligned to d rows
    CELL = {}                                                   # (k, t) -> dict of per-row arrays over all d rows
    for s in V.U9:
        z = np.load(V.CACHE / f"p1_{arm}_{s}.npz"); ii = np.where(sym == s)[0]; assert np.array_equal(z["row"], d.row.to_numpy()[ii]), f"cache misaligned {arm} {s}"
        for k in V.K_LIST:
            for t_h in V.ARMS[arm]["t_h"]:
                key = f"k{k}_t{t_h}_s2"; c = CELL.setdefault((k, t_h), {kk: np.full(len(d), np.nan) for kk in ("pos", "kind", "gross", "entry_i", "exit_i", "E", "net", "net_c2")})
                res = {kk: z[f"{key}_{kk}"] for kk in ("pos", "kind", "gross", "entry_i", "exit_i", "E")}
                for kk in res: c[kk][ii] = res[kk]
                c["net"][ii] = V.net_of(res, V.COST[s]["maker"], V.COST[s]["taker"]); c["net_c2"][ii] = V.net_of(res, V.COST[s]["maker"] + 1e-4, V.COST[s]["taker"] + 3e-4)
    for c in CELL.values():
        for kk in ("net", "net_c2"): c[kk] = np.nan_to_num(c[kk], nan=0.0)
        c["pos"] = np.nan_to_num(c["pos"], nan=0).astype(int); c["kind"] = np.nan_to_num(c["kind"], nan=0).astype(int); c["entry_i"] = np.nan_to_num(c["entry_i"], nan=-1).astype(int); c["exit_i"] = np.nan_to_num(c["exit_i"], nan=-1).astype(int)
    def daily_of(cell, sel, syms=V.BE):
        """BTC/ETH (or U9) equal-weight daily book of the brackets placed on rows `sel` (unit notional per bracket)."""
        c = CELL[cell]; ser = []
        for s in syms:
            r = sel[sym[sel] == s]
            if len(r) == 0: ser.append(pd.Series(dtype=float)); continue
            res = {kk: c[kk][r] for kk in ("pos", "kind", "gross", "entry_i", "exit_i", "E")}; ser.append(V.daily_pnl(V.path_1min(s), res, c["net"][r]))
        D = pd.concat(ser, axis=1).fillna(0.0) if any(len(x) for x in ser) else pd.DataFrame()
        return D.mean(1) if len(D) else pd.Series(dtype=float)
    def econ(cell, sel):
        c = CELL[cell]; n = c["net"][sel]; sy = sym[sel]; f = c["pos"][sel] != 0
        return dict(n_sel=len(sel), n_fill=int(f.sum()), net_btc=float(n[sy == "BTCUSDT"].sum() * 1e4), net_eth=float(n[sy == "ETHUSDT"].sum() * 1e4), net_u9=float(n.sum() * 1e4),
                    mean_fill_bps=float(n[f].mean() * 1e4) if f.any() else np.nan, net_btc_eth_c2=float(c["net_c2"][sel][np.isin(sy, V.BE)].sum() * 1e4),
                    yr=" ".join(f"{y}:{n[(year[sel] == y) & np.isin(sy, V.BE)].sum() * 1e4:+.0f}" for y in (2021, 2022, 2023, 2024)),
                    years_pos=int(sum((n[(year[sel] == y) & np.isin(sy, V.BE)].sum() > 0) for y in (2021, 2022, 2023, 2024))))
    for t_h in V.ARMS[arm]["t_h"]:
        for f, (tr, va, cut, end) in enumerate(FOLDS):
            vi = np.where(va)[0]
            # variant choice on the calibration slice
            aucs = {}
            for v in VARS:
                cq = CALD[(CALD.t == t_h) & (CALD.fold == f) & (CALD.variant == v)]; m = np.isfinite(cq.p1) & np.isfinite(cq.y_rng)
                aucs[v] = float(roc_auc_score(cq.y_rng[m].astype(int), cq.p1[m])) if m.sum() > 100 and 0 < cq.y_rng[m].mean() < 1 else np.nan
            best = max(aucs, key=lambda v: (np.nan_to_num(aucs[v], nan=-1))); CHOSEN.append(dict(arm=arm, t=t_h, fold=f, best=best, **{f"auc_cal_{v}": aucs[v] for v in VARS}))
            def p_low_of(v):
                pq = PRED[(PRED.t == t_h) & (PRED.fold == f) & (PRED.variant == v)]; arr = np.full(len(d), np.nan); arr[pq.row.to_numpy()] = 1 - pq.p1.to_numpy()
                cq = CALD[(CALD.t == t_h) & (CALD.fold == f) & (CALD.variant == v)]; return arr, (1 - cq.p1.to_numpy())
            pl, pl_cal = p_low_of(best); pn, pn_cal = p_low_of("N0")
            hq = PRED[(PRED.t == t_h) & (PRED.fold == f) & (PRED.variant == "HAR-full")]; har = np.full(len(d), np.nan); har[hq.row.to_numpy()] = hq.yhat.to_numpy()
            base = vi[np.isfinite(pl[vi]) & np.isfinite(pn[vi]) & np.isfinite(har[vi]) & np.isfinite(rv168[vi]) & np.isfinite(prng[vi])]
            for q in V.Q_LIST:
                thr = np.nanquantile(pl_cal, q); sel_pred = base[pl[base] >= thr]
                if q == 0.9: sel_pred = sel_pred[pl[sel_pred] <= np.nanquantile(pl_cal, 0.99)]
                thr_n = np.nanquantile(pn_cal, q); sel_n0 = base[pn[base] >= thr_n]
                if q == 0.9: sel_n0 = sel_n0[pn[sel_n0] <= np.nanquantile(pn_cal, 0.99)]
                # level-matched selections: same count per symbol
                sels = {"pred": sel_pred, "N0": sel_n0, "state_rv": [], "state_rng": [], "har": []}; null_idx = {s: None for s in V.U9}
                for s in V.U9:
                    pool = base[sym[base] == s]; n_s = int((sym[sel_pred] == s).sum())
                    if n_s == 0 or len(pool) == 0: continue
                    sels["state_rv"].append(pool[np.argsort(rv168[pool])[:n_s]]); sels["state_rng"].append(pool[np.argsort(prng[pool])[:n_s]]); sels["har"].append(pool[np.argsort(har[pool])[:n_s]])
                    null_idx[s] = pool[np.argsort(rng.random((A.n_null, len(pool))), axis=1)[:, :min(n_s, len(pool))]]
                for g in ("state_rv", "state_rng", "har"): sels[g] = np.concatenate(sels[g]) if sels[g] else np.array([], int)
                for (k, tt) in CELL:
                    if tt != t_h: continue
                    c = CELL[(k, tt)]; nets = {}
                    # random null sums (BTC+ETH pooled and per coin, U9 pooled)
                    nb = np.zeros(A.n_null); ne = np.zeros(A.n_null); nu = np.zeros(A.n_null)
                    for s in V.U9:
                        if null_idx[s] is None: continue
                        v_ = c["net"][null_idx[s]].sum(1) * 1e4; nu += v_
                        if s == "BTCUSDT": nb += v_
                        if s == "ETHUSDT": ne += v_
                    for g in GATES:
                        e = econ((k, tt), sels[g]); e.update(arm=arm, t=t_h, k=k, q=q, fold=f, gate=g, best=best, null95_btc_eth=float(np.quantile(nb + ne, 0.95)), null50_btc_eth=float(np.median(nb + ne)),
                                 null95_btc=float(np.quantile(nb, 0.95)), null95_eth=float(np.quantile(ne, 0.95)), null95_u9=float(np.quantile(nu, 0.95)), p_null=float(((nb + ne) >= e["net_btc"] + e["net_eth"]).mean()))
                        uncond = c["net"][base][np.isin(sym[base], V.BE)]; e["uncond_mean_bps"] = float(uncond.mean() * 1e4); e["sel_mean_bps"] = float(c["net"][sels[g]][np.isin(sym[sels[g]], V.BE)].mean() * 1e4) if len(sels[g]) else np.nan
                        ROWS.append(e); DAILY[(arm, t_h, k, q, g, f)] = daily_of((k, tt), sels[g])
                        if g == "pred": DAILY[(arm, t_h, k, q, "pred_u9", f)] = daily_of((k, tt), sels[g], syms=V.U9)
            log(f"  [{arm} t={t_h}h fold{f}] best {best} ({time.time() - t0:.0f}s)")
    # ── gate table per (t, k, q) ──
    R = pd.DataFrame([r for r in ROWS if r["arm"] == arm]); R.to_csv(OUT / f"folds_{arm}.tsv", sep="\t", index=False)
    G = []
    for t_h in V.ARMS[arm]["t_h"]:
        for k in V.K_LIST:
            for q in V.Q_LIST:
                def rr(g): return R[(R.t == t_h) & (R.k == k) & (R.q == q) & (R.gate == g)].sort_values("fold")
                P_, S_, N_, H_, R2 = rr("pred"), rr("state_rv"), rr("N0"), rr("har"), rr("state_rng")
                be_p = (P_.net_btc + P_.net_eth).to_numpy(); be_s = (S_.net_btc + S_.net_eth).to_numpy(); be_n = (N_.net_btc + N_.net_eth).to_numpy(); be_h = (H_.net_btc + H_.net_eth).to_numpy(); be_r = (R2.net_btc + R2.net_eth).to_numpy()
                btc_pos = int((P_.net_btc > 0).sum()); eth_pos = int((P_.net_eth > 0).sum()); null_pass = int((be_p > P_.null95_btc_eth.to_numpy()).sum())
                # paired bootstrap ΔSharpe(pred − state_rv) on the concatenated valid-fold daily books (BTC/ETH EW)
                dp = pd.concat([DAILY[(arm, t_h, k, q, "pred", f)] for f in range(3)]); ds = pd.concat([DAILY[(arm, t_h, k, q, "state_rv", f)] for f in range(3)])
                j = pd.concat([dp, ds], axis=1, keys=["p", "s"]).fillna(0.0).sort_index(); j = j[(j.index >= V.FOLD_CUTS[0]) & (j.index < V.DEV_END)]
                if len(j) > 50 and j.p.std() > 0 and j.s.std() > 0:
                    boot = V.block_boot_delta(j.s, j.p, rng, A.n_boot); lo, hi = np.nanpercentile(boot, [2.5, 97.5]); ds_ = V.sharpe_daily(j.p) - V.sharpe_daily(j.s); sh_p, sh_s = V.sharpe_daily(j.p), V.sharpe_daily(j.s)
                else: lo, hi, ds_, sh_p, sh_s = np.nan, np.nan, np.nan, np.nan, np.nan
                inc = float(be_p.sum() - be_s.sum()); anchor = float(abs(be_n.sum() - be_p.sum()))
                yrs = P_.years_pos.iloc[0] if len(P_) else 0
                # yearly on pooled folds: recompute from yr strings
                ysum = {}
                for _, r_ in P_.iterrows():
                    for tok in r_.yr.split(): y_, v_ = tok.split(":"); ysum[y_] = ysum.get(y_, 0.0) + float(v_)
                years_pos = int(sum(v > 0 for v in ysum.values()))
                G.append(dict(arm=arm, t=t_h, k=k, q=q, best=",".join(P_.best.tolist()), n_sel=int(P_.n_sel.sum()), n_fill=int(P_.n_fill.sum()), pred_btc=float(P_.net_btc.sum()), pred_eth=float(P_.net_eth.sum()), pred_u9=float(P_.net_u9.sum()),
                              btc_pos=btc_pos, eth_pos=eth_pos, null_pass=null_pass, p_null_med=float(P_.p_null.median()), state_rv_be=float(be_s.sum()), state_rng_be=float(be_r.sum()), har_be=float(be_h.sum()), N0_be=float(be_n.sum()),
                              inc_pred_minus_state=inc, anchor=anchor, sharpe_pred=sh_p, sharpe_state=sh_s, dsharpe=ds_, ci_lo=lo, ci_hi=hi, years_pos=years_pos, yearly=" ".join(f"{y}:{v:+.0f}" for y, v in sorted(ysum.items())),
                              state_null_pass=int((be_s > S_.null95_btc_eth.to_numpy()).sum()), state_btc_pos=int((S_.net_btc > 0).sum()), state_eth_pos=int((S_.net_eth > 0).sum()),
                              har_null_pass=int((be_h > H_.null95_btc_eth.to_numpy()).sum()), pred_c2=float(P_.net_btc_eth_c2.sum()), uncond_mean=float(P_.uncond_mean_bps.mean()), sel_mean=float(P_.sel_mean_bps.mean())))
    G = pd.DataFrame(G)
    # q-axis monotone rule and final gate
    def mono(row):
        same = G[(G.t == row.t) & (G.k == row.k)]; sgn = np.sign(row.pred_btc + row.pred_eth); adj = same[(same.q - row.q).abs().between(0.05, 0.15)]
        return bool(((np.sign(adj.pred_btc + adj.pred_eth) == sgn) & (sgn != 0)).any())
    G["q_mono"] = G.apply(mono, axis=1)
    G["gate"] = (G.btc_pos >= 2) & (G.eth_pos >= 2) & (G.null_pass >= 2) & (G.ci_lo > 0) & (G.inc_pred_minus_state > G.anchor) & (G.years_pos >= 3) & G.q_mono
    G["state_beats_random"] = (G.state_null_pass >= 2) & (G.state_btc_pos >= 2) & (G.state_eth_pos >= 2)
    G.to_csv(OUT / f"gate_{arm}.tsv", sep="\t", index=False)
    log(f"## 臂 `{arm}`（時鐘 {V.ARMS[arm]['clock']}；net = 三折 valid 合計 bps（unit notional per bracket，BTC / ETH 各自；u9 = 九幣 pooled）；null95 = 同數量隨機 bar（BTC+ETH）；inc = pred − state_rv（BTC+ETH）；anchor = |N0 gate − pred|）\n")
    log(V.md(G[["t", "k", "q", "best", "n_sel", "n_fill", "pred_btc", "pred_eth", "pred_u9", "btc_pos", "eth_pos", "null_pass", "state_rv_be", "state_rng_be", "har_be", "N0_be", "inc_pred_minus_state", "anchor", "sharpe_pred", "sharpe_state", "dsharpe", "ci_lo", "ci_hi", "years_pos", "q_mono", "gate"]], nd=1)); log("")
    log(f"→ 臂 `{arm}` 過 Gate-P2：**{int(G.gate.sum())}/{len(G)}**" + (f"（{[(r.t, r.k, r.q) for _, r in G[G.gate].iterrows()]}）" if G.gate.any() else "") +
        f"；狀態 gate（rv168）單獨勝隨機 ∧ BTC/ETH 各 ≥ 2/3 折 > 0：{int(G.state_beats_random.sum())}/{len(G)}；HAR gate > null p95 ≥ 2/3 折：{int((G.har_null_pass >= 2).sum())}/{len(G)}；"
        f"pred 逐折 BTC+ETH > null p95 ≥ 2/3 折：{int((G.null_pass >= 2).sum())}/{len(G)}")
    log(f"- 逐年（BTC+ETH pred gate，bps）：" + "; ".join(f"({r.t},{r.k},{r.q}) {r.yearly}" for _, r in G.iterrows()) )
    log(f"- 成本敏感度（maker 3 / taker 10 bps，pred BTC+ETH 合計）：" + "; ".join(f"({r.t},{r.k},{r.q}) {r.pred_btc + r.pred_eth:+.0f}→{r.pred_c2:+.0f}" for _, r in G.iterrows()))
    log(f"- 選中 bar 平均 vs 無條件平均（BTC/ETH，bps/bar，三折均）：" + "; ".join(f"({r.t},{r.k},{r.q}) {r.sel_mean:+.2f} vs {r.uncond_mean:+.2f}" for _, r in G.iterrows())); log("")
    CH = pd.DataFrame([c for c in CHOSEN if c["arm"] == arm]); log("變體選擇（cal-slice AUC）：\n"); log(V.md(CH, nd=4)); log("")
    # ── LOSO for passing cells ──
    if not A.no_loso and G.gate.any():
        log("### LOSO（訓練剔除該幣、valid 只該幣；pred gate 重建；> 該幣隨機 null p95 的折數）\n")
        for _, r in G[G.gate].iterrows():
            for hold in V.BE:
                passes = 0; nets = []
                for f, (tr, va, cut, end) in enumerate(FOLDS):
                    best = r.best.split(",")[f]; X = d[FE[best]].to_numpy(np.float32); y = d[f"y_rng_{r.t}"].to_numpy(); y_rv = d[f"y_rv_{r.t}"].to_numpy()
                    ok = np.isfinite(y) & np.isfinite(y_rv); trm = tr & ok & (sym != hold); vam = va & ok & (sym == hold)
                    pred_fn, p_cal = V.fit_clf(X[trm], y[trm].astype(int), seed=f)
                    if pred_fn is None: continue
                    pl_ = 1 - pred_fn(X[vam]); plc = 1 - p_cal; thr = np.nanquantile(plc, r.q); vi_ = np.where(vam)[0]; sel = vi_[pl_ >= thr]
                    if r.q == 0.9: sel = sel[(1 - pred_fn(X[sel])) <= np.nanquantile(plc, 0.99)]
                    c = CELL[(r.k, r.t)]; net = float(c["net"][sel].sum() * 1e4); pool = vi_
                    nl = c["net"][pool[np.argsort(rng.random((A.n_null, len(pool))), axis=1)[:, :min(len(sel), len(pool))]]].sum(1) * 1e4 if len(sel) else np.zeros(A.n_null)
                    passes += int(net > np.quantile(nl, 0.95)); nets.append(round(net, 0))
                LOSO.append(dict(arm=arm, t=r.t, k=r.k, q=r.q, hold=hold, nets=str(nets), folds_pass=passes, loso_ok=passes >= 2))
        LO = pd.DataFrame([x for x in LOSO if x["arm"] == arm]); log(V.md(LO, nd=1)); log("")
    pd.DataFrame({f"{t}|{k}|{q}|{g}|f{f}": v for (a, t, k, q, g, f), v in DAILY.items() if a == arm}).to_parquet(V.CACHE / f"p2_daily_{arm}.parquet")
# ── H1 vs 4h ──
if "4h" in ARMS and "H1" in ARMS:
    g4 = pd.read_csv(OUT / "gate_4h.tsv", sep="\t"); gh = pd.read_csv(OUT / "gate_H1.tsv", sep="\t")
    j = g4[g4.t == 4][["k", "q", "pred_btc", "pred_eth", "sharpe_pred", "n_fill"]].merge(gh[gh.t == 4][["k", "q", "pred_btc", "pred_eth", "sharpe_pred", "n_fill"]], on=["k", "q"], suffixes=("_4h", "_H1"))
    j["d_net_be"] = (j.pred_btc_H1 + j.pred_eth_H1) - (j.pred_btc_4h + j.pred_eth_4h); j["d_sharpe"] = j.sharpe_pred_H1 - j.sharpe_pred_4h
    log("## 時鐘臂讀數：H1 − 4h（同 (k, t=4h)，pred gate BTC+ETH 淨與 Sharpe 差）\n"); log(V.md(j, nd=2)); log("")
    log(f"→ H1 net 高於 4h 的格數 {int((j.d_net_be > 0).sum())}/{len(j)}；Sharpe 高於 4h {int((j.d_sharpe > 0).sum())}/{len(j)}（P-6 後半：經濟面 1h 較差）\n")
# ── verdict ──
Gall = pd.concat([pd.read_csv(OUT / f"gate_{a}.tsv", sep="\t") for a in ARMS]); n_gate = int(Gall.gate.sum())
lo_ok = pd.DataFrame(LOSO); n_loso = int(lo_ok.groupby(["arm", "t", "k", "q"]).loso_ok.all().sum()) if len(lo_ok) else 0
log("## 判定\n")
log(f"- Gate-P2 過格數（所有臂 × cell × q）：**{n_gate}/{len(Gall)}**；其中 LOSO（BTC、ETH 皆 ≥ 2/3 折 > null p95）存活：{n_loso}")
log(f"- 狀態 gate 單獨勝隨機（BTC/ETH 各 ≥ 2/3 折 > 0 ∧ BTC+ETH > null p95 ≥ 2/3 折）：{int(Gall.state_beats_random.sum())}/{len(Gall)}；pred gate 勝隨機 ≥ 2/3 折：{int((Gall.null_pass >= 2).sum())}/{len(Gall)}")
log(f"- → **{'GateFail@P2（整口井 kill；P3 不開，只留記錄件）' if n_gate == 0 else 'P3 獨立性（' + str(n_gate) + ' 格）'}**")
log(f"\n耗時 {time.time() - t0:.0f} s。")
(V.REP / "wv1_p2_gate.md").write_text("\n".join(LOG) + "\n"); print("written")
