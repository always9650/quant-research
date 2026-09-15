"""well_swing1 P2 — learnability + economic gate (spec design.md P2; frozen 3168ebb).
  * 25 heads P(S_t >= n) (Frank–Hall cumulative binaries, monotone by cummin) × 3 WF folds × feature variants
      base = pyramid(51) + symbol one-hot ; N0 = base + 6 iid gaussian cols (noise anchor) ; S / P / SP = base + block(s) ; paired_t = [2t,8t] layer mask
  * readout: HGB (wg8/probe_three_arm hgb) on the chronologically first 85 % of train rows, uniqueness sample weights, binary temperature
    on the last 15 % (calibration slice); thresholds (arm F top-decile, arm H) are set on that calibration slice
  * arm F: per cell (t, n) — bracket on valid rows with calibrated p >= train-cal top-decile; net in c units at each symbol's own taker cost
  * arm H: per bar E_t = max_n [p_n (n−2) − (p_1 − p_n)·3] over n ∈ {3,5,8}; argmax_t; trade if E > 0 and E >= cal top-decile
  * null: surrogate 300 = same symbol / fold / count, vol-matched (trailing RV_168h terciles from the fold-train) random decision bars;
    label-shuffle null 20 (AUC / mi_lb) for the base variant; noise anchor = |reading(N0) − reading(base)|
  * gate (cell): net > surrogate p95 in >= 2/3 folds ∧ BTC & ETH pooled > 0 ∧ excess over unconditional > 0 ∧ (net − p95) > noise anchor
  * LOSO (BTC / ETH), BTC 1-min execution re-check (Datas/wsat1_cache/BTCUSDT_1min.npz via s6m_engine.load_1min) for gated / best cells
Usage: python tools/well_gen/wsw1_p2_probe.py --track main|u8 [--variants base,N0,S,P,SP] [--n_surr 300] [--n_shuffle 20] [--skip_P]"""
from __future__ import annotations
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsw1_common as W
from tools.xasset_daily.probe_three_arm import hgb, mi_lb          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--track", default="main"); ap.add_argument("--variants", default="base,N0,S,P,SP"); ap.add_argument("--n_surr", type=int, default=300)
ap.add_argument("--n_shuffle", type=int, default=20); ap.add_argument("--skip_P", action="store_true"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no_paired", action="store_true"); ap.add_argument("--no_loso", action="store_true")
ap.add_argument("--daily_only", action="store_true", help="base variant only, light nulls; writes per-symbol daily MTM into p2_<track>/dailyonly/ (selections are deterministic = identical to the full run)")
A = ap.parse_args(); rng = np.random.default_rng(A.seed)
if A.daily_only:
    A.variants, A.n_shuffle, A.no_paired, A.no_loso, A.n_surr = "base", 0, True, True, 10
MULT = 1 if A.track == "main" else int(A.track[1:]); c = W.C_RT * MULT
OUT = W.REP / f"p2_{A.track}" / ("dailyonly" if A.daily_only else ""); OUT.mkdir(parents=True, exist_ok=True)
VARIANTS = [v for v in A.variants.split(",") if not (A.skip_P and v in ("P", "SP"))]
TRADE_N = [3, 5, 8]; LOG = []
def log(s=""):
    print(s, flush=True); LOG.append(s)
t0 = time.time()

# ═══════════════════════════ dataset ═══════════════════════════
SYM = {}; frames = []; PNL = {}                                    # PNL[(sym)][(t,n)] = per-bar pnl_c array (own taker cost)
for s in W.U9:
    d = W.build_symbol(s); b = d["bars"]; O, H, L, C = (b[k].to_numpy(float) for k in "ohlc")
    sc = d["scan"] if MULT == 1 else W.bracket_scan(O, H, L, C, c=c); d["scan"] = sc; SYM[s] = d
    lab = d["lab"].copy(); N = len(C)
    for t_h, tb in W.T_BARS.items():
        S, Dt = W.labels_from_scan(sc, tb); fits = (np.arange(N) + tb) < N
        lab[f"S_{t_h}"] = np.where(fits, S, -1); lab[f"D_{t_h}"] = np.where(fits, Dt, 0)
        lab[f"resolve_{t_h}"] = np.where((sc["stop_k"] > 0) & (sc["stop_k"] <= tb), sc["stop_k"], tb)
        for n in W.LEVELS:
            pnl, ent, ek, ex, kind = W.bracket_pnl(sc, C, tb, n, W.COST_LEG[s], c=c)
            lab[f"pnl_{t_h}_{n}"] = np.where(ent, pnl, 0.0); lab[f"ent_{t_h}_{n}"] = ent
    X = W.pyramid(s, lab.index); lab["row"] = np.arange(N); frames.append(pd.concat([lab, X], axis=1))
# block S needs all symbols' closes → second pass
Cs = {k: v["bars"].c for k, v in SYM.items()}
for i, s in enumerate(W.U9):
    d = SYM[s]; Sb = W.block_S(Cs, s, frames[i].index, d["states"]); Pb = W.block_P(d["states"], d["bars"].index, frames[i].index)
    frames[i] = pd.concat([frames[i], Sb, Pb], axis=1)
    for t_h, tb in W.T_BARS.items():
        frames[i][f"w_{t_h}"] = W.uniqueness_weights(np.array([s] * len(frames[i])), frames[i][f"resolve_{t_h}"].to_numpy(), tb)
DF = pd.concat(frames, ignore_index=True)
PYR = [k for k in W.pyramid("BTCUSDT", frames[0].index[:5]).columns]
DF = DF[(DF.dec_time >= W.STAT_START) & DF[PYR].notna().all(1)].sort_values(["dec_time", "sym"]).reset_index(drop=True)
for s in W.U9: DF[f"oh_{s}"] = (DF.sym == s).astype(float)
nz = np.random.default_rng(12345).standard_normal((len(DF), W.N_NOISE))
for j in range(W.N_NOISE): DF[f"N0_{j}"] = nz[:, j]
S_COLS = [k for k in DF.columns if k.startswith("S_") and not k[2:].isdigit()]; P_COLS = [k for k in DF.columns if k.startswith("P_")]
OH = [f"oh_{s}" for s in W.U9]; NOISE = [f"N0_{j}" for j in range(W.N_NOISE)]
DF[S_COLS + P_COLS] = DF[S_COLS + P_COLS].fillna(0.0)
FEATS = {"base": PYR + OH, "N0": PYR + OH + NOISE, "S": PYR + OH + S_COLS, "P": PYR + OH + P_COLS, "SP": PYR + OH + S_COLS + P_COLS}
for t_h in W.HORIZONS_H: FEATS[f"paired_{t_h}"] = W.paired_cols(PYR, t_h) + OH
FOLDS = W.fold_masks(DF.dec_time)
log(f"# well_swing1 P2 — 可學性 + 經濟 gate（track `{A.track}`，單位 {14 * MULT} bps）\n")
log(f"rows {len(DF)}（U9 pooled，完整金字塔列，dec_time ≥ {W.STAT_START.date()}）；特徵 base {len(FEATS['base'])} / S +{len(S_COLS)} / P +{len(P_COLS)} / N0 +{W.N_NOISE}；折 = {[(str(cu.date()), str(en.date()), int(tr.sum()), int(va.sum())) for tr, va, cu, en in FOLDS]}；replicas 替身 {A.n_surr}、shuffle {A.n_shuffle}；variants {VARIANTS}\n")

# ═══════════════════════════ readout ═══════════════════════════
def fit_head(Xtr, ytr, wtr, seed=0, fast=False):
    """HGB on first 85 % (chronological), binary temperature on the last 15 %. Returns (predict_fn, p_cal) or (None, None) if degenerate."""
    n = len(ytr); cut = int(n * 0.85); fi, ci = np.arange(cut), np.arange(cut, n)
    if ytr[fi].sum() < 50 or (1 - ytr[fi]).sum() < 50 or len(ci) < 100: return None, None
    clf = hgb(seed, fast).fit(Xtr[fi], ytr[fi], sample_weight=wtr[fi])
    def raw(X): return np.clip(clf.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    lp = np.log(raw(Xtr[ci]) / (1 - raw(Xtr[ci]))); yc = ytr[ci]
    taus = np.exp(np.linspace(np.log(0.5), np.log(20.0), 25))
    def ll(tau): return log_loss(yc, 1 / (1 + np.exp(-lp / tau)), labels=[0, 1]) if 0 < yc.mean() < 1 else 9.0
    tau = taus[int(np.argmin([ll(t) for t in taus]))]
    pred = lambda X: 1 / (1 + np.exp(-np.log(raw(X) / (1 - raw(X))) / tau))
    return pred, pred(Xtr[ci])

def train_variant(cols, fold, seed=0, fast=False, shuffle_seed=None):
    """→ dict per t: 'p_va' (n_va, 5 levels, monotone), 'p_cal' (n_cal, 5), 'auc' {n: auc}, 'mi' {n: mi_lb}, 'viol' monotone-violation rate, 'dir_auc'."""
    tr, va, cut, end = FOLDS[fold]; Xtr, Xva = DF.loc[tr, cols].to_numpy(np.float32), DF.loc[va, cols].to_numpy(np.float32); out = {}
    for t_h in W.HORIZONS_H:
        S_tr, S_va = DF.loc[tr, f"S_{t_h}"].to_numpy(), DF.loc[va, f"S_{t_h}"].to_numpy(); ok_tr = S_tr >= 0; w = DF.loc[tr, f"w_{t_h}"].to_numpy()
        Xt, St, wt = Xtr[ok_tr], S_tr[ok_tr], w[ok_tr]
        if shuffle_seed is not None: St = np.random.default_rng(shuffle_seed).permutation(St)
        P_va = np.zeros((len(va.nonzero()[0]), len(W.LEVELS))); P_cal = None; auc = {}; mi = {}
        for j, n in enumerate(W.LEVELS):
            y = (St >= n).astype(int); pred, pc = fit_head(Xt, y, wt, seed, fast)
            if pred is None:
                base = float(y.mean()); P_va[:, j] = base; pc = np.full(len(St) - int(len(St) * 0.85), base); auc[n] = np.nan; mi[n] = np.nan
            else:
                P_va[:, j] = pred(Xva); ok_va = S_va >= 0; yv = (S_va[ok_va] >= n).astype(int)
                auc[n] = float(roc_auc_score(yv, P_va[ok_va, j])) if 0 < yv.mean() < 1 else np.nan
                pv = np.stack([1 - P_va[ok_va, j], P_va[ok_va, j]], 1); mi[n] = float(mi_lb(yv, pv, [0, 1])) if 0 < yv.mean() < 1 else np.nan
            P_cal = pc[:, None] if P_cal is None else np.concatenate([P_cal, pc[:, None]], 1)
        viol = float((np.diff(P_va, axis=1) > 1e-9).mean())
        P_va = np.minimum.accumulate(P_va, axis=1); P_cal = np.minimum.accumulate(P_cal, axis=1)
        # direction head P(D=+1 | S>=1) — block-S readout only
        D_tr, D_va = DF.loc[tr, f"D_{t_h}"].to_numpy()[ok_tr], DF.loc[va, f"D_{t_h}"].to_numpy(); md_ = St >= 1
        dir_auc = np.nan
        if md_.sum() > 500:
            predd, _ = fit_head(Xt[md_], (D_tr[md_] == 1).astype(int), wt[md_], seed, fast)
            if predd is not None:
                mv = (S_va >= 1); yv = (D_va[mv] == 1).astype(int); dir_auc = float(roc_auc_score(yv, predd(Xva[mv]))) if 0 < yv.mean() < 1 else np.nan
        out[t_h] = dict(p_va=P_va, p_cal=P_cal, auc=auc, mi=mi, viol=viol, dir_auc=dir_auc)
    return out

# ═══════════════════════════ economics ═══════════════════════════
def vol_groups(fold):
    """valid-row groups per (sym, rv168 tercile), tercile cutoffs from the fold-train rows of the same symbol."""
    tr, va, _, _ = FOLDS[fold]; g = {}
    for s in W.U9:
        q = np.nanquantile(DF.loc[tr & (DF.sym == s), "rv168"], [1 / 3, 2 / 3]) if (tr & (DF.sym == s)).sum() > 100 else np.array([np.nan, np.nan])
        vi = np.where(va & (DF.sym == s).to_numpy())[0]
        terc = np.digitize(DF.rv168.to_numpy()[vi], q) if np.isfinite(q).all() else np.zeros(len(vi), int)
        for k in range(3): g[(s, k)] = vi[terc == k]
    return g

def surrogate_sums(groups, sel_rows, pnl_col_by_row, n_draw):
    """sel_rows: selected global row indices; pnl_col_by_row: dict row -> column name (arm H) or a single column (arm F).
    Returns (n_draw,) sums of the null draws (same counts per (sym, terc), vol-matched random rows) and per-symbol dict."""
    sums = np.zeros(n_draw); per_sym = {s: np.zeros(n_draw) for s in W.U9}
    sel_set = np.asarray(sel_rows)
    for (s, k), pool in groups.items():
        if len(pool) == 0: continue
        inpool = np.isin(sel_set, pool); kk = int(inpool.sum())
        if kk == 0: continue
        cols = [pnl_col_by_row[r] for r in sel_set[inpool]] if isinstance(pnl_col_by_row, dict) else None
        pick = np.argsort(rng.random((n_draw, len(pool))), axis=1)[:, :min(kk, len(pool))]; rows = pool[pick]
        if cols is None:
            v = DF[pnl_col_by_row].to_numpy()[rows].sum(1)
        else:
            M = np.stack([DF[cn].to_numpy()[rows[:, q]] for q, cn in enumerate(cols[:rows.shape[1]])], 1); v = M.sum(1)
        sums += v; per_sym[s] += v
    return sums, per_sym

def arm_F(res, fold, groups, n_surr):
    """per cell: selection = valid rows with p_n >= cal top decile. Returns rows list (one per cell) and selections dict."""
    tr, va, cut, end = FOLDS[fold]; vi = np.where(va)[0]; rows = []; sels = {}
    for t_h in W.HORIZONS_H:
        r = res[t_h]
        for j, n in enumerate(W.LEVELS):
            if n not in TRADE_N: continue
            thr = float(np.quantile(r["p_cal"][:, j], 0.9)); pick = r["p_va"][:, j] >= thr; sel = vi[pick]; col = f"pnl_{t_h}_{n}"; ent = DF[f"ent_{t_h}_{n}"].to_numpy()
            pnl = DF[col].to_numpy(); tradeable = ent[vi]
            net = float(pnl[sel].sum()); n_tr = int(ent[sel].sum()); uncond = float(pnl[vi][tradeable].mean()) if tradeable.any() else np.nan
            mean_sel = net / max(n_tr, 1); be = np.isin(DF.sym.to_numpy()[sel], ["BTCUSDT", "ETHUSDT"])
            null, per_sym = surrogate_sums(groups, sel, col, n_surr) if len(sel) else (np.zeros(n_surr), {s: np.zeros(n_surr) for s in W.U9})
            sym_net = {s: float(pnl[sel[DF.sym.to_numpy()[sel] == s]].sum()) for s in W.U9}
            rows.append(dict(fold=fold, t=t_h, n=n, thr=thr, n_sel=len(sel), n_trades=n_tr, net_c=net, mean_c=mean_sel, uncond_mean_c=uncond, excess_c=mean_sel - uncond,
                             null_p50=float(np.median(null)), null_p95=float(np.quantile(null, 0.95)), p_null=float((null >= net).mean()),
                             net_btc=sym_net["BTCUSDT"], net_eth=sym_net["ETHUSDT"], null95_btc=float(np.quantile(per_sym["BTCUSDT"], 0.95)), null95_eth=float(np.quantile(per_sym["ETHUSDT"], 0.95)),
                             **{f"net_{s[:3]}": sym_net[s] for s in W.U9 if s not in ("BTCUSDT", "ETHUSDT")}, auc=r["auc"][n], mi=r["mi"][n]))
            sels[(t_h, n)] = sel
    return rows, sels

def arm_H(res, fold, groups, n_surr):
    tr, va, cut, end = FOLDS[fold]; vi = np.where(va)[0]
    def E_of(P):   # P: (rows, 5) monotone; returns (E_best over n, n_best)
        best = np.full(len(P), -np.inf); nb = np.zeros(len(P), int)
        for j, n in enumerate(W.LEVELS):
            if n not in TRADE_N: continue
            e = P[:, j] * (n - 2) - (P[:, 0] - P[:, j]) * 3.0; upd = e > best; best[upd] = e[upd]; nb[upd] = n
        return best, nb
    Ev = np.stack([E_of(res[t]["p_va"])[0] for t in W.HORIZONS_H], 1); Nv = np.stack([E_of(res[t]["p_va"])[1] for t in W.HORIZONS_H], 1)
    Ec = np.stack([E_of(res[t]["p_cal"])[0] for t in W.HORIZONS_H], 1)
    thr = float(np.quantile(Ec.max(1), 0.9)); tb = Ev.argmax(1); Eb = Ev.max(1); pick = (Eb >= thr) & (Eb > 0); sel = vi[pick]
    cols = {int(r): f"pnl_{W.HORIZONS_H[tb[q]]}_{Nv[q, tb[q]]}" for q, r in zip(np.where(pick)[0], sel)}
    pnl_sel = np.array([DF[cols[r]].to_numpy()[r] for r in sel]); net = float(pnl_sel.sum()); n_tr = int(sum(DF[cols[r].replace('pnl', 'ent')].to_numpy()[r] for r in sel))
    null, per_sym = surrogate_sums(groups, sel, cols, n_surr) if len(sel) else (np.zeros(n_surr), {s: np.zeros(n_surr) for s in W.U9})
    syms = DF.sym.to_numpy()[sel]; sym_net = {s: float(pnl_sel[syms == s].sum()) for s in W.U9}
    t_share = {t: float((tb[pick] == i).mean()) if pick.any() else np.nan for i, t in enumerate(W.HORIZONS_H)}
    # comparator: arm-F cell picked on the calibration slice (mean pnl of cal rows above the cell's own top-decile threshold), fixed on valid
    cal_rows = np.where(tr)[0]; cal_rows = cal_rows[int(len(cal_rows) * 0.85):]      # approximate: cal slice = last 15 % of train rows (labels defined subset ≈ same tail)
    best_cell, best_val = None, -np.inf
    for t_h in W.HORIZONS_H:
        for j, n in enumerate(W.LEVELS):
            if n not in TRADE_N: continue
            pc = res[t_h]["p_cal"][:, j]; m = min(len(pc), len(cal_rows)); pcc, cr = pc[-m:], cal_rows[-m:]
            th_ = np.quantile(pcc, 0.9); v = DF[f"pnl_{t_h}_{n}"].to_numpy()[cr[pcc >= th_]].mean() if (pcc >= th_).any() else -np.inf
            if v > best_val: best_val, best_cell = v, (t_h, n)
    return dict(fold=fold, thr=thr, n_sel=len(sel), n_trades=n_tr, net_c=net, mean_c=net / max(n_tr, 1), null_p50=float(np.median(null)), null_p95=float(np.quantile(null, 0.95)), p_null=float((null >= net).mean()),
                net_btc=sym_net["BTCUSDT"], net_eth=sym_net["ETHUSDT"], null95_btc=float(np.quantile(per_sym["BTCUSDT"], 0.95)), null95_eth=float(np.quantile(per_sym["ETHUSDT"], 0.95)),
                t_share=json.dumps({k: round(v, 3) for k, v in t_share.items()}), F_trainpick=str(best_cell)), sel, cols, best_cell

# ═══════════════════════════ main loop over variants × folds ═══════════════════════════
GROUPS = {f: vol_groups(f) for f in range(3)}
F_rows, H_rows, STAT = [], [], []; SEL = {}; HSEL = {}
run_list = VARIANTS + ([f"paired_{t}" for t in W.HORIZONS_H] if not A.no_paired else [])
for var in run_list:
    for f in range(3):
        res = train_variant(FEATS[var], f, seed=f)
        fr, sels = arm_F(res, f, GROUPS[f], A.n_surr); [r.update(variant=var) for r in fr]; F_rows += fr; SEL[(var, f)] = sels
        hr, hsel, hcols, bc = arm_H(res, f, GROUPS[f], A.n_surr); hr["variant"] = var; H_rows.append(hr); HSEL[(var, f)] = (hsel, hcols)
        for t_h in W.HORIZONS_H:
            STAT.append(dict(variant=var, fold=f, t=t_h, viol=res[t_h]["viol"], dir_auc=res[t_h]["dir_auc"], **{f"auc_{n}": res[t_h]["auc"][n] for n in W.LEVELS}, **{f"mi_{n}": res[t_h]["mi"][n] for n in W.LEVELS}))
        log(f"  [{var} fold{f}] armF best net {max(r['net_c'] for r in fr):+.1f}c  armH net {hr['net_c']:+.1f}c (null95 {hr['null_p95']:+.1f})  ({time.time() - t0:.0f}s)")
F = pd.DataFrame(F_rows); Hd = pd.DataFrame(H_rows); ST = pd.DataFrame(STAT)
F.to_csv(OUT / "armF_folds.tsv", sep="\t", index=False); Hd.to_csv(OUT / "armH_folds.tsv", sep="\t", index=False); ST.to_csv(OUT / "stats_folds.tsv", sep="\t", index=False)

# ═══════════════════════════ shuffle null (base) ═══════════════════════════
SH = []
if A.n_shuffle > 0:
    for f in range(3):
        for k in range(A.n_shuffle):
            res = train_variant(FEATS["base"], f, seed=k, fast=True, shuffle_seed=1000 * f + k)
            for t_h in W.HORIZONS_H: SH.append(dict(fold=f, k=k, t=t_h, **{f"auc_{n}": res[t_h]["auc"][n] for n in W.LEVELS}, **{f"mi_{n}": res[t_h]["mi"][n] for n in W.LEVELS}))
        log(f"  [shuffle fold{f}] done ({time.time() - t0:.0f}s)")
    SHd = pd.DataFrame(SH); SHd.to_csv(OUT / "shuffle_null.tsv", sep="\t", index=False)

# ═══════════════════════════ gate table ═══════════════════════════
def gate_table(var):
    out = []
    for t_h in W.HORIZONS_H:
        for n in TRADE_N:
            q = F[(F.variant == var) & (F.t == t_h) & (F.n == n)]; qb = F[(F.variant == "base") & (F.t == t_h) & (F.n == n)]; qn = F[(F.variant == "N0") & (F.t == t_h) & (F.n == n)]
            folds_pass = int((q.net_c > q.null_p95).sum()); be = float(q.net_btc.sum() + q.net_eth.sum()); exc = float(q.excess_c.mean())
            anchor = float(abs(qn.net_c.sum() - qb.net_c.sum())) if len(qn) and len(qb) else np.nan
            margin = float((q.net_c - q.null_p95).sum())
            g = folds_pass >= 2 and be > 0 and exc > 0 and (np.isnan(anchor) or margin > anchor)
            out.append(dict(variant=var, t=t_h, n=n, net_c=float(q.net_c.sum()), n_trades=int(q.n_trades.sum()), mean_c=float(q.net_c.sum() / max(q.n_trades.sum(), 1)), excess_c=exc, folds_pass=f"{folds_pass}/3",
                            p_null_med=float(q.p_null.median()), btc_eth=be, btc=float(q.net_btc.sum()), eth=float(q.net_eth.sum()), margin_vs_p95=margin, anchor=anchor, auc=float(q.auc.mean()), gate=bool(g)))
    return pd.DataFrame(out)
G = pd.concat([gate_table(v) for v in VARIANTS]); G.to_csv(OUT / "gate.tsv", sep="\t", index=False)
Hg = Hd.groupby("variant").agg(net_c=("net_c", "sum"), n_trades=("n_trades", "sum"), folds_pass=("net_c", lambda x: int((x > Hd.loc[x.index, "null_p95"]).sum())), btc=("net_btc", "sum"), eth=("net_eth", "sum"), p_null_med=("p_null", "median")).reset_index()
Hg["gate"] = (Hg.folds_pass >= 2) & (Hg.btc + Hg.eth > 0)

# ═══════════════════════════ LOSO ═══════════════════════════
LO = []
if not A.no_loso:
    for hold in ("BTCUSDT", "ETHUSDT"):
        for f in range(3):
            tr, va, cut, end = FOLDS[f]; tr2 = tr & (DF.sym != hold).to_numpy(); va2 = va & (DF.sym == hold).to_numpy(); FOLDS_bak = FOLDS[f]; FOLDS[f] = (tr2, va2, cut, end)
            g2 = vol_groups(f); res = train_variant(FEATS["base"], f, seed=f); fr, _ = arm_F(res, f, g2, A.n_surr)
            for r in fr: r.update(hold=hold); LO.append(r)
            FOLDS[f] = FOLDS_bak
        log(f"  [LOSO {hold}] done ({time.time() - t0:.0f}s)")
    LOd = pd.DataFrame(LO); LOd.to_csv(OUT / "loso_folds.tsv", sep="\t", index=False)
    LOg = LOd.groupby(["hold", "t", "n"]).apply(lambda q: pd.Series(dict(net_c=q.net_c.sum(), folds_pass=int((q.net_c > q.null_p95).sum()), n_trades=q.n_trades.sum()))).reset_index()

# ═══════════════════════════ BTC 1-min execution re-check (gated cells, else best 3 by base net) ═══════════════════════════
def replay_1min(sel_rows, t_h, n, p1):
    """1-min high/low crossing of the bracket for the selected BTC decision bars; same unfavourable-order rule per minute."""
    m, h, l, cl = p1["m"], p1["h"], p1["l"], p1["c"]; out = []
    def first(mask):
        i = int(np.argmax(mask)); return i if mask[i] else None
    for r in sel_rows:
        dec_min = int(DF.dec_time.iloc[r].value // 60_000_000_000); C0 = float(DF.C.iloc[r]); i0 = np.searchsorted(m, dec_min, side="right"); i1 = np.searchsorted(m, dec_min + t_h * 60, side="right")
        if i1 - i0 < t_h * 60 * 0.9: out.append(np.nan); continue
        hh, ll, cc = h[i0:i1], l[i0:i1], cl[i0:i1]; up, dn = C0 * (1 + c), C0 * (1 - c)
        iu, idn = first(hh >= up), first(ll <= dn)
        if iu is None and idn is None: out.append(0.0); continue
        ie = min(x for x in (iu, idn) if x is not None)
        D = (1 if cc[ie] >= C0 else -1) if iu == idn else (1 if iu == ie else -1); px_e = up if D == 1 else dn
        stop = C0 * (1 - D * c); tgt = C0 * (1 + D * n * c)
        i_stop = first((ll[ie:] <= stop) if D == 1 else (hh[ie:] >= stop)); i_tgt = first((hh[ie:] >= tgt) if D == 1 else (ll[ie:] <= tgt))
        if i_stop is not None and (i_tgt is None or i_stop <= i_tgt): res_ = D * (stop / px_e - 1)       # unfavourable order on ties
        elif i_tgt is not None: res_ = D * (tgt / px_e - 1)
        else: res_ = D * (cc[-1] / px_e - 1)
        out.append(res_ / c - 2 * W.COST_LEG["BTCUSDT"] / c)
    return np.array(out)
EX = []
try:
    from tools.well_gen.s6m_engine import load_1min
    p1 = load_1min("BTCUSDT")
    gb = G[(G.variant == "base")]; cells = [(int(r.t), int(r.n)) for _, r in gb[gb.gate].iterrows()] or [(int(r.t), int(r.n)) for _, r in gb.sort_values("net_c", ascending=False).head(3).iterrows()]
    for (t_h, n) in cells:
        for f in range(3):
            sel = SEL[("base", f)][(t_h, n)]; sel = sel[DF.sym.to_numpy()[sel] == "BTCUSDT"]
            if len(sel) == 0: continue
            v4 = DF[f"pnl_{t_h}_{n}"].to_numpy()[sel]; v1 = replay_1min(sel, t_h, n, p1); ok = np.isfinite(v1)
            EX.append(dict(t=t_h, n=n, fold=f, n_sel=int(ok.sum()), net_4h=float(v4[ok].sum()), net_1min=float(v1[ok].sum()), diff_pct=float(abs(v1[ok].sum() - v4[ok].sum()) / max(abs(v4[ok].sum()), 1e-9) * 100)))
    EXd = pd.DataFrame(EX); EXd.to_csv(OUT / "exec_1min.tsv", sep="\t", index=False)
except Exception as e:
    log(f"  1-min re-check skipped: {e}")

# ═══════════════════════════ report ═══════════════════════════
log("## 1. 統計可學性（base；valid AUC per head，shuffle null p95；mi_lb；單調違反率）\n")
sb = ST[ST.variant == "base"].groupby("t").agg(**{f"auc_{n}": (f"auc_{n}", "mean") for n in W.LEVELS}, **{f"mi_{n}": (f"mi_{n}", "mean") for n in W.LEVELS}, viol=("viol", "mean"), dir_auc=("dir_auc", "mean")).reset_index()
if len(SH):
    shp = SHd.groupby("t").agg(**{f"auc_{n}_null95": (f"auc_{n}", lambda x: np.nanquantile(x, 0.95)) for n in W.LEVELS}).reset_index(); sb = sb.merge(shp, on="t")
log(W.md(sb, nd=3)); log("")
for var in [v for v in VARIANTS if v != "base"]:
    d_ = ST[ST.variant == var].groupby("t")[[f"auc_{n}" for n in TRADE_N] + ["dir_auc"]].mean() - ST[ST.variant == "base"].groupby("t")[[f"auc_{n}" for n in TRADE_N] + ["dir_auc"]].mean()
    log(f"ΔAUC `{var}` − base（n∈{TRADE_N}，dir = P(D=+1|S≥1)）：" + "; ".join(f"t{t}: " + ", ".join(f"{k[4:]}={v:+.3f}" for k, v in row.items()) for t, row in d_.iterrows()))
log("")
log("## 2. 臂 F 經濟 gate（base；15 可交易格；net_c = 三折 valid 前十分位 bracket 淨損益合計（c 單位、每幣自身 taker 成本）；folds_pass = net > 替身 p95 折數；excess = 選中 bar 平均 − 同窗無條件平均；anchor = |N0 − base|）\n")
log(W.md(G[G.variant == "base"][["t", "n", "n_trades", "net_c", "mean_c", "excess_c", "folds_pass", "p_null_med", "btc", "eth", "margin_vs_p95", "anchor", "auc", "gate"]], nd=2)); log("")
log(f"→ base 過 gate：**{int(G[G.variant == 'base'].gate.sum())}/15**")
for var in [v for v in VARIANTS if v != "base"]:
    log(f"→ `{var}` 過 gate：{int(G[G.variant == var].gate.sum())}/15；Δnet_c（{var} − base，15 格合計）{float(G[G.variant == var].net_c.sum() - G[G.variant == 'base'].net_c.sum()):+.1f}")
log("")
log("## 3. 臂 H（視界選擇；一個讀數）\n"); log(W.md(Hg, nd=2)); log("")
log("逐折：\n"); log(W.md(Hd[["variant", "fold", "n_sel", "n_trades", "net_c", "null_p95", "p_null", "net_btc", "net_eth", "t_share", "F_trainpick"]], nd=2)); log("")
hb = Hd[Hd.variant == "base"]
for _, r in hb.iterrows():
    tp = eval(r.F_trainpick) if r.F_trainpick != "None" else None
    if tp: fv = F[(F.variant == "base") & (F.fold == r.fold) & (F.t == tp[0]) & (F.n == tp[1])].net_c.iloc[0]; log(f"- fold{int(r.fold)}: 臂 H {r.net_c:+.1f}c vs 臂 F train-選格 {tp} {fv:+.1f}c → Δ {r.net_c - fv:+.1f}c")
log("")
if not A.no_paired:
    log("## 4. 配對子臂（[2t, 8t] 層 mask vs 全金字塔；ΔAUC 為 n∈{3,5,8} 三頭平均；Δnet 為該 t 三格 net_c 合計差）\n")
    pr = []
    for t_h in W.HORIZONS_H:
        a_p = ST[(ST.variant == f"paired_{t_h}") & (ST.t == t_h)][[f"auc_{n}" for n in TRADE_N]].mean().mean(); a_b = ST[(ST.variant == "base") & (ST.t == t_h)][[f"auc_{n}" for n in TRADE_N]].mean().mean()
        n_p = F[(F.variant == f"paired_{t_h}") & (F.t == t_h)].net_c.sum(); n_b = F[(F.variant == "base") & (F.t == t_h)].net_c.sum()
        pr.append(dict(t=t_h, layers="+".join(W.PAIRED[t_h]), auc_paired=a_p, auc_full=a_b, dauc=a_p - a_b, net_paired=n_p, net_full=n_b, dnet=n_p - n_b, not_worse=bool(a_p >= a_b - 0.002 and n_p >= n_b)))
    PR = pd.DataFrame(pr); log(W.md(PR, nd=3)); log(f"\n→ 配對不劣於全金字塔：**{int(PR.not_worse.sum())}/5**\n")
if not A.no_loso:
    log("## 5. LOSO（訓練剔除該幣、valid 只該幣；base）\n")
    log(W.md(LOg, nd=1)); log("")
if len(EX):
    log("## 6. BTC 1-min 成交複核（過 gate 格；無則 base 最佳 3 格）\n"); log(W.md(EXd, nd=1)); log("")
    ag = EXd.groupby(["t", "n"]).agg(net_4h=("net_4h", "sum"), net_1min=("net_1min", "sum")).reset_index(); ag["diff_pct"] = (ag.net_1min - ag.net_4h).abs() / ag.net_4h.abs().clip(lower=1e-9) * 100
    log(W.md(ag, nd=1)); log("")
n_gate = int(G[G.variant == "base"].gate.sum()); h_gate = bool(Hg[Hg.variant == "base"].gate.iloc[0])
log(f"## 7. 判定\n\n- 臂 F 過 gate {n_gate}/15、臂 H {'過' if h_gate else '不過'} → **{'GateFail@P2（整口井 kill：P3 不開）' if (n_gate == 0 and not h_gate) else '有格子過 gate → P3 獨立性'}**（track `{A.track}`）")
log(f"\n耗時 {time.time() - t0:.0f} s。")
(OUT / "report.md").write_text("\n".join(LOG) + "\n")
# daily MTM series for P3 (base arm F 15 cells + arm H), valid folds concatenated
daily = {}; bysym = {}
for (t_h, n) in [(t, n) for t in W.HORIZONS_H for n in TRADE_N]:
    ser = []
    for s in W.U9:
        d = SYM[s]; C = d["bars"].c.to_numpy(float); sel_all = np.concatenate([SEL[("base", f)][(t_h, n)] for f in range(3)])
        rows = DF.row.to_numpy()[sel_all][DF.sym.to_numpy()[sel_all] == s]; mask = np.zeros(len(C), bool); mask[rows] = True
        pb, _ = W.per_bar_pnl(d["scan"], C, W.T_BARS[t_h], n, W.COST_LEG[s], mask, c=c)
        ser.append(pd.Series(pb, index=d["bars"].close_time.dt.floor("D").to_numpy()).groupby(level=0).sum()); bysym[(f"F_{t_h}_{n}", s)] = ser[-1]
    daily[f"F_{t_h}_{n}"] = pd.concat(ser, axis=1).fillna(0.0).mean(1)
ser = []
for s in W.U9:
    d = SYM[s]; C = d["bars"].c.to_numpy(float); tot = np.zeros(len(C))
    for f in range(3):
        hsel, hcols = HSEL[("base", f)]
        for r in hsel:
            if DF.sym.iloc[r] != s: continue
            _, t_h, n = hcols[int(r)].split("_"); mask = np.zeros(len(C), bool); mask[DF.row.iloc[r]] = True
            pb, _ = W.per_bar_pnl(d["scan"], C, W.T_BARS[int(t_h)], int(n), W.COST_LEG[s], mask, c=c); tot += pb
    ser.append(pd.Series(tot, index=d["bars"].close_time.dt.floor("D").to_numpy()).groupby(level=0).sum()); bysym[("H", s)] = ser[-1]
daily["H"] = pd.concat(ser, axis=1).fillna(0.0).mean(1)
pd.DataFrame(daily).to_csv(OUT / "daily_mtm.tsv", sep="\t")
B = pd.DataFrame(bysym).fillna(0.0); B.columns = [f"{k}|{s}" for k, s in B.columns]; B.to_csv(OUT / "daily_mtm_bysym.tsv", sep="\t")
print("written", OUT / "report.md")
