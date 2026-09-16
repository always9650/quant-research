"""well_vol1 P0 — audit + predictor ladder (spec design.md P0 items 1–6; frozen 3b67bf0).
  1. alignment: 4h vs 1h close at common stamps; 1-min → clock-bar OHLC rebuild; 1-min dev cut assertion; DVOL hourly gap table + PIT assertion
  2. label rebuild: 200 random (sym, bar, t) by an explicit per-minute walk — RV_fwd / range_fwd / bracket(k=1, s=2) outcome bit-equal;
     PIT: 50 random rows — pyramid, HAR lags, DVOL recomputed on data truncated at dec_time
  3. base rates per symbol / year: P(y_rng), RV_fwd quantiles, u level, bracket fill rate (k ∈ {0.5, 1, 1.5}, 1-min engine)
  4. predictor ladder per clock (4h main, 1h arm) × horizon × 3 folds: L0 persistence / L1 HAR(w ∈ SLIDE) + HAR-full / L2 HGB (base, +1m, +ivrv,
     N0 noise anchor, PLANT) / L3 DVOL implied — QLIKE, QLIKE_trim, AUC on pooled U9, BTC, ETH (per fold) and on the DVOL-coverage rows;
     label-shuffle null (20) for L2 base; Gate-P0 / Kill-P0
  5. 1h vs 4h clock comparison at t = 4h
  6. record only: asymmetry index A_t = (MFE − MAE)/(MFE + MAE) cross-tabs vs y_rng and vs the L2 predicted probability
Writes reports/wv1_p0_audit.md, reports/wv1_p0_*.tsv, and reports/cache/p0_pred_{clock}.parquet (calibrated P(y_rng=1), HAR-full ŷ; used by P2).
Usage: python tools/well_gen/wv1_p0_ladder.py [--clocks 4h,1h] [--n_shuffle 20] [--fast] [--seed 0]"""
from __future__ import annotations
import argparse, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wv1_common as V
from tools.xasset_daily.probe_three_arm import hgb                                            # noqa: E402
from tools.feature_diagnostics.dist_stable.act_sizing_probe import qlike, qlike_trim          # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--clocks", default="4h,1h"); ap.add_argument("--n_shuffle", type=int, default=20)
ap.add_argument("--fast", action="store_true"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--force", action="store_true")
A = ap.parse_args(); rng = np.random.default_rng(A.seed); V.REP.mkdir(parents=True, exist_ok=True); V.CACHE.mkdir(parents=True, exist_ok=True)
CLOCKS = A.clocks.split(","); LOG = []; t0 = time.time()
def log(s=""):
    print(s, flush=True); LOG.append(s)
L2_VARIANTS = ["L2", "L2+1m", "L2+ivrv", "N0", "PLANT"]

log(f"# well_vol1 P0 — 審計 + 預測器階梯（spec {V.SPEC}）\n")
log(f"dev < {V.DEV_END.date()}（決策 bar dec_time + 24h ≤ DEV_END）；統計窗自 {V.STAT_START.date()}；時鐘 {CLOCKS}；視界 {V.T_H}；折 = valid 起 {[str(c.date()) for c in V.FOLD_CUTS]}，purge 2 d + embargo 1 d；"
    f"HGB = probe_three_arm.hgb（150 iter / lr 0.06 / 15 leaves / l2 1 / min_leaf 60）+ 85/15 時序切片 temperature 校準（分類）；QLIKE = act_sizing_probe.qlike（變異數尺度，log 目標）\n")

# ═══════════════════════════ 1. alignment / rebuild / DVOL ═══════════════════════════
log("## 1. 資料對齊、1-min 重建、dev 切點、DVOL 缺口與 PIT\n")
rows = []
for s in V.U9:
    p = V.path_1min(s); b4, b1 = V.load_bars(s, "4h"), V.load_bars(s, "1h")
    j = pd.concat([b4.set_index("close_time").c, b1.set_index("close_time").c], axis=1, keys=["c4", "c1"], join="inner"); eq_1h = float((np.abs(j.c4 / j.c1 - 1) < 1e-9).mean())
    def rebuild(b, bm):
        dec = (b.close_time.astype("int64") // 60_000_000_000).to_numpy(); i0, i1 = V._idx(p["m"], dec - bm), V._idx(p["m"], dec)
        full = (i1 - i0) == bm; full &= (dec <= p["m"][-1] + 1)
        ok = np.zeros(len(b), bool); ii = np.where(full)[0]
        for q in ii:
            a, z = i0[q], i1[q]
            ok[q] = (abs(p["o"][a] / b.o.iloc[q] - 1) < 1e-6 and abs(p["h"][a:z].max() / b.h.iloc[q] - 1) < 1e-6 and abs(p["l"][a:z].min() / b.l.iloc[q] - 1) < 1e-6 and abs(p["c"][z - 1] / b.c.iloc[q] - 1) < 1e-6)
        return int(full.sum()), float(ok[full].mean()) if full.any() else np.nan, int((~full & (dec <= p["m"][-1] + 1)).sum())
    n4, eq4, gap4 = rebuild(b4, 240); n1, eq1, gap1 = rebuild(b1, 60)
    last_min = pd.to_datetime(p["m"][-1] * 60, unit="s"); gaps = int((np.diff(p["m"]) > 1).sum()); miss = int((np.diff(p["m"]) - 1).sum())
    rows.append(dict(sym=s, n_1min=len(p["m"]), last_1min=str(last_min), dev_cut_ok=bool(p["m"][-1] < V.DEV_END_MIN), gaps_1min=gaps, missing_min=miss,
                     eq_4h_vs_1h=eq_1h, n4h_full=n4, eq_4h_rebuild=eq4, n4h_incomplete=gap4, n1h_full=n1, eq_1h_rebuild=eq1, n1h_incomplete=gap1))
AL = pd.DataFrame(rows); log(V.md(AL, nd=4)); log("")
log(f"→ 對齊 gate（≥ 0.99）：4h vs 1h Close {'PASS' if (AL.eq_4h_vs_1h >= 0.99).all() else 'FAIL'}；1-min → 4h OHLC 重建 {'PASS' if (AL.eq_4h_rebuild >= 0.99).all() else 'FAIL'}（{AL.eq_4h_rebuild.min():.4f}）；"
    f"1-min → 1h {'PASS' if (AL.eq_1h_rebuild >= 0.99).all() else 'FAIL'}（{AL.eq_1h_rebuild.min():.4f}）；1-min dev 切點 {'PASS' if AL.dev_cut_ok.all() else 'FAIL'}（最後分鐘 < {V.DEV_END.date()}）\n")
dv = pd.read_parquet(V.DVOL_FILE); dvr = []
for cur, g in dv.groupby("cur"):
    g = g.sort_values("ts"); dt = g.ts.diff().dropna(); gd = g[g.ts < V.DEV_END]
    dvr.append(dict(cur=cur, first=str(g.ts.min()), last_dev=str(gd.ts.max()), n_dev=len(gd), gaps_gt_1h=int((dt > pd.Timedelta("1h")).sum()), max_gap=str(dt.max()), dup_ts=int(g.ts.duplicated().sum()),
                    close_min=float(g.close.min()), close_med=float(g.close.median()), close_max=float(g.close.max()), nan=int(g.close.isna().sum())))
DVR = pd.DataFrame(dvr); log("DVOL（Deribit，年化 %，每小時 bar，PIT = bar ts + 1h ≤ dec_time）：\n"); log(V.md(DVR, nd=2)); log("")
DF = {c: V.build_clock(c, force=A.force) for c in CLOCKS}
for c in CLOCKS:
    d = DF[c]; m = np.isfinite(d.dvol.to_numpy()); pub = d.dvol_pub.to_numpy(); dec = d.dec_time.to_numpy()
    lag_h = (dec[m] - pub[m]) / np.timedelta64(1, "h")
    log(f"- 時鐘 {c}：DVOL 覆蓋列 {int(m.sum())}/{len(d)}（BTC {int((m & (d.sym == 'BTCUSDT')).sum())}、ETH {int((m & (d.sym == 'ETHUSDT')).sum())}；其餘七幣 NaN）；PIT 斷言 pub ≤ dec_time：**{int((pub[m] <= dec[m]).sum())}/{int(m.sum())}**；staleness 中位 {np.median(lag_h):.2f} h、最大 {lag_h.max():.2f} h；"
        f"fold0 valid（2021-01-01→2022-04-26）覆蓋起點 {str(pd.Timestamp(dec[m].min()))[:16]}")
log("")

# ═══════════════════════════ 2. label rebuild + PIT ═══════════════════════════
log("## 2. 標籤逐 bit 重建（200 抽）與 PIT 截斷斷言（50 抽）\n")
def walk(p, dec_min, C, g, t_min, s):
    """explicit per-minute reference: RV_fwd, range_fwd (1-min extremes), bracket(k, s) outcome (pos, kind)."""
    m, o, h, l, c = p["m"], p["o"], p["h"], p["l"], p["c"]; i0 = int(np.searchsorted(m, dec_min)); i1 = int(np.searchsorted(m, dec_min + t_min))
    if i1 - i0 < 0.9 * t_min or dec_min + t_min > m[-1] + 1: return np.nan, np.nan, 0, 0
    rv2 = 0.0; hi, lo = -np.inf, np.inf
    for j in range(i0, i1):
        rv2 += (np.log(c[j]) - np.log(c[j - 1])) ** 2; hi = max(hi, h[j]); lo = min(lo, l[j])
    up, dn = C * (1 + g), C * (1 - g); D = 0; ie = -1
    for j in range(i0, i1):
        su, sd = h[j] > up, l[j] < dn
        if su or sd:
            D = (-1 if c[j] >= C else 1) if (su and sd) else (-1 if su else 1); ie = j; break
    if D == 0: return np.sqrt(rv2), (hi - lo) / C, 0, 0
    E = up if D == -1 else dn; stop = E * (1 + s * g) if D == -1 else E * (1 - s * g); kind = 3
    for j in range(ie, i1):
        if (D == -1 and h[j] >= stop) or (D == 1 and l[j] <= stop): kind = 2; break
        if (D == -1 and l[j] < C) or (D == 1 and h[j] > C): kind = 1; break
    return np.sqrt(rv2), (hi - lo) / C, D, kind
ok_rv = ok_rng = ok_br = 0; N_LAB = 200; rng_mis = []
for _ in range(N_LAB):
    c = CLOCKS[rng.integers(len(CLOCKS))]; d = DF[c]; s = V.U9[rng.integers(9)]; q = d.index[(d.sym == s).to_numpy()][rng.integers((d.sym == s).sum())]
    t_h = V.T_H[c][rng.integers(2)]; row = d.loc[q]; p = V.path_1min(s); g = float(row.g_med)
    rv_ref, rng_ref, D_ref, kind_ref = walk(p, int(row.dec_min), float(row.C), g, t_h * 60, 2.0)
    res = V.bracket_1min(p, np.array([row.dec_min]), np.array([row.C]), np.array([g]), t_h * 60, 2.0)
    ok_rv += int(np.isclose(np.log(rv_ref), row[f"y_rv_{t_h}"], equal_nan=True, atol=1e-12)); e_rng = np.isclose(rng_ref, row[f"rng_fwd_{t_h}"], equal_nan=True, rtol=1e-9)
    ok_rng += int(e_rng); ok_br += int(res["pos"][0] == D_ref and res["kind"][0] == kind_ref)
    if not e_rng: rng_mis.append((s, c, t_h, float(rng_ref), float(row[f"rng_fwd_{t_h}"])))
log(f"- RV_fwd（逐分鐘平方和）逐 bit 相等：**{ok_rv}/{N_LAB}**；range_fwd（1-min 極值 vs clock bar H/L）相等：**{ok_rng}/{N_LAB}**{'（不等列：' + str(rng_mis[:3]) + '）' if rng_mis else ''}；bracket(k=1, s=2) 結局（側 × TP/stop/expiry/none）相等：**{ok_br}/{N_LAB}**")
ok_pit = 0; N_PIT = 50; pit_bad = []
for _ in range(N_PIT):
    c = CLOCKS[rng.integers(len(CLOCKS))]; d = DF[c]; s = V.U9[rng.integers(9)]; q = d.index[(d.sym == s).to_numpy()][rng.integers((d.sym == s).sum())]; row = d.loc[q]; dt = row.dec_time
    parts = []
    for tf, Wn in V.W.LAYERS.items():
        bars = V.load_bars(s, tf); bars = bars[bars.close_time <= dt]; parts.append(V.W._layer_feats(bars, pd.DatetimeIndex([dt]), Wn, tf))
    Xt = pd.concat(parts, axis=1).iloc[0]; pyr_ok = bool(np.allclose(row[Xt.index].to_numpy(float), Xt.to_numpy(float), equal_nan=True))
    # trailing block (HAR lags, u, g_med, rv168, prev_range) recomputed from bars with close_time <= dec_time and the 1-min path truncated at dec_time
    p = V.path_1min(s); cut_i = V._idx(p["m"], int(row.dec_min)); pt = {k: p[k][:cut_i] for k in ("m", "o", "h", "l", "c")}
    lr = np.concatenate([[0.0], np.diff(np.log(pt["c"]))]); pt["cs2"] = np.concatenate([[0.0], np.cumsum(lr * lr)]); pt["lr"] = lr
    bt = V.load_bars(s, c); bt = bt[bt.close_time <= dt]; cf = V.clock_frame(s, c, bars=bt, p=pt).iloc[-1]
    tcols = ["prev_range", "g_med", "rv168"] + [k for k in cf.index if k.startswith(("rv_trail_", "x24_", "xw", "u_rv_", "u_"))]
    har_ok = bool(np.allclose(cf[tcols].to_numpy(float), row[tcols].to_numpy(float), equal_nan=True, rtol=1e-9))
    dvv, pub = V.dvol_at(s, pd.DatetimeIndex([dt])); dv_ok = bool((not np.isfinite(dvv[0])) or (pub[0] <= np.datetime64(dt) and np.isclose(dvv[0], row.dvol)))
    ok_pit += int(pyr_ok and har_ok and dv_ok)
    if not (pyr_ok and har_ok and dv_ok): pit_bad.append((s, c, str(dt), pyr_ok, har_ok, dv_ok))
log(f"- PIT 截斷斷言（金字塔 4 層 + trailing 區塊（HAR lag / u / g / rv168 於 bars ≤ dec_time 與 1-min 截斷路徑重算）+ DVOL 取用列 pub ≤ dec_time）：**{ok_pit}/{N_PIT}**" + (f"；失敗列 {pit_bad[:5]}" if pit_bad else "")); log("")

# ═══════════════════════════ 3. base rates ═══════════════════════════
log("## 3. 基率（逐幣逐年見 `wv1_p0_baserate.tsv`）\n")
br = []
for c in CLOCKS:
    d = DF[c]
    for s in V.U9:
        ds = d[d.sym == s]; p = V.path_1min(s)
        fills = {}
        for k in V.K_LIST:
            r = V.bracket_1min(p, ds.dec_min.to_numpy(), ds.C.to_numpy(), k * ds.g_med.to_numpy(), V.T_H[c][-1] * 60, 2.0); fills[k] = (r["pos"] != 0)
        for yr in ["all"] + V.YEARS:
            m = np.ones(len(ds), bool) if yr == "all" else (ds.year == yr).to_numpy()
            if m.sum() < 50: continue
            rr = dict(clock=c, sym=s, year=yr, n=int(m.sum()), g_med_bps=float(np.nanmedian(ds.g_med[m]) * 1e4))
            for t_h in V.T_H[c]:
                rr[f"p_rng_{t_h}"] = float(np.nanmean(ds[f"y_rng_{t_h}"][m])); rr[f"u_{t_h}_bps"] = float(np.nanmedian(ds[f"u_{t_h}"][m]) * 1e4)
                rr[f"rv_{t_h}_med_bps"] = float(np.exp(np.nanmedian(ds[f"y_rv_{t_h}"][m])) * 1e4); rr[f"rv_{t_h}_nan"] = float(ds[f"y_rv_{t_h}"][m].isna().mean())
            for k in V.K_LIST: rr[f"fill_k{k}"] = float(fills[k][m].mean())
            br.append(rr)
BR = pd.DataFrame(br); BR.to_csv(V.REP / "wv1_p0_baserate.tsv", sep="\t", index=False)
for c in CLOCKS:
    q = BR[(BR.clock == c) & (BR.year == "all")]; cols = ["sym", "n", "g_med_bps"] + [x for x in q.columns if x.startswith(("p_rng", "u_", "rv_", "fill_"))]
    log(f"時鐘 {c}（全窗；fill = OCO 任一側於 t = {V.T_H[c][-1]}h 內成交率，1-min 引擎，s = 2）：\n"); log(V.md(q[cols], nd=3)); log("")

# ═══════════════════════════ 4. predictor ladder ═══════════════════════════
def hgb_reg(seed=0, fast=False):
    return HistGradientBoostingRegressor(max_iter=60 if fast else 150, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, min_samples_leaf=60, random_state=seed)
fit_clf = V.fit_clf
def fit_reg(Xtr, ytr, seed=0, fast=False):
    n = len(ytr); cut = int(n * 0.85); reg = hgb_reg(seed, fast).fit(Xtr[:cut], ytr[:cut]); return reg.predict, reg.predict(Xtr[cut:])
def ols(Xtr, ytr, Xte):
    m = np.isfinite(ytr) & np.isfinite(Xtr).all(1); A_ = np.column_stack([np.ones(m.sum()), Xtr[m]]); beta = np.linalg.lstsq(A_, ytr[m], rcond=None)[0]
    out = np.full(len(Xte), np.nan); ok = np.isfinite(Xte).all(1); out[ok] = np.column_stack([np.ones(ok.sum()), Xte[ok]]) @ beta; return out
def metrics(y_rv, yhat, y_rng, score, mask):
    m = mask & np.isfinite(y_rv) & np.isfinite(yhat) & np.isfinite(y_rng) & np.isfinite(score); out = dict(n=int(m.sum()), qlike=np.nan, qlike_trim=np.nan, auc=np.nan)
    if m.sum() < 100: return out
    out["qlike"] = qlike(y_rv[m], yhat[m]); out["qlike_trim"] = qlike_trim(y_rv[m], yhat[m])
    if 0 < y_rng[m].mean() < 1: out["auc"] = float(roc_auc_score(y_rng[m], score[m]))
    return out

LAD = []; PRED = []; CAL = []; SH = []
for c in CLOCKS:
    d = DF[c]; PYR = V.pyramid_cols(d); OH = [f"oh_{s}" for s in V.U9]
    for s in V.U9: d[f"oh_{s}"] = (d.sym == s).astype(float)
    nz = np.random.default_rng(12345).standard_normal((len(d), V.N_NOISE)); NOISE = [f"N0_{j}" for j in range(V.N_NOISE)]
    for j in range(V.N_NOISE): d[f"N0_{j}"] = nz[:, j]
    bm = V.BAR_MIN[c]; bars24 = int(24 * 60 / bm); t_first = V.T_H[c][0]; tb0 = int(t_first * 60 / bm)
    d["ivrv"] = V.iv_log(d.dvol.to_numpy(), 24) - (d[f"x24_{t_first}"].to_numpy() - 0.5 * np.log(tb0 / bars24))
    FOLDS = V.fold_masks(d.dec_time); sym = d.sym.to_numpy(); grp = {"pooled": np.ones(len(d), bool), "BTC": sym == "BTCUSDT", "ETH": sym == "ETHUSDT"}
    for s in V.U9:
        if s not in V.BE: grp[s[:3]] = sym == s
    dv_ok = np.isfinite(d.dvol.to_numpy()); grp["BTC_dv"] = grp["BTC"] & dv_ok; grp["ETH_dv"] = grp["ETH"] & dv_ok
    for t_h in V.T_H[c]:
        y_rv = d[f"y_rv_{t_h}"].to_numpy(); y_rng = d[f"y_rng_{t_h}"].to_numpy(); u_rv = d[f"u_rv_{t_h}"].to_numpy()
        x1 = d[f"rv_trail_{t_h}"].to_numpy(); x24 = d[f"x24_{t_h}"].to_numpy(); XW = {w: d[f"xw{w}_{t_h}"].to_numpy() for w in V.SLIDE}
        plant = y_rv + np.random.default_rng(777).standard_normal(len(d)) * 0.5 * np.nanstd(y_rv[np.isfinite(y_rv)]); d["PLANT"] = plant
        FEATS = {"L2": PYR + OH, "L2+1m": PYR + OH + V.FEATS_1M, "L2+ivrv": PYR + OH + ["ivrv"], "N0": PYR + OH + NOISE, "PLANT": PYR + OH + ["PLANT"]}
        for f, (tr, va, cut, end) in enumerate(FOLDS):
            lab_ok = np.isfinite(y_rv) & np.isfinite(y_rng); trm = tr & lab_ok; vam = va & lab_ok
            preds = {}   # variant -> (yhat_log_rv, score_for_auc)
            preds["L0"] = (x1, x1 - u_rv)
            har_cols = {f"HAR{w}": [x1, x24, XW[w]] for w in V.SLIDE}; har_cols["HAR-full"] = [x1, x24] + [XW[w] for w in V.SLIDE]
            for name, cols in har_cols.items():
                Xh = np.column_stack(cols); yh = np.full(len(d), np.nan); yh[vam] = ols(Xh[trm], y_rv[trm], Xh[vam]); preds[name] = (yh, yh - u_rv)
                if name == "HAR-full":
                    cal_rows = np.where(trm)[0][int(trm.sum() * 0.85):]; yh_cal = ols(Xh[trm], y_rv[trm], Xh[cal_rows])
                    CAL.append(pd.DataFrame(dict(clock=c, t=t_h, fold=f, variant=name, row=cal_rows, p1=np.nan, yhat=yh_cal, y_rng=y_rng[cal_rows], y_rv=y_rv[cal_rows])))
                    PRED.append(pd.DataFrame(dict(clock=c, t=t_h, fold=f, variant=name, row=np.where(vam)[0], p1=np.nan, yhat=yh[vam])))
            for var in L2_VARIANTS:
                X = d[FEATS[var]].to_numpy(np.float32); Xtr, Xva = X[trm], X[vam]
                pr, yr_cal = fit_reg(Xtr, y_rv[trm], seed=f, fast=A.fast); yh = np.full(len(d), np.nan); yh[vam] = pr(Xva)
                pc, p_cal = fit_clf(Xtr, y_rng[trm].astype(int), seed=f, fast=A.fast); p1 = np.full(len(d), np.nan)
                if pc is not None: p1[vam] = pc(Xva)
                preds[var] = (yh, p1)
                PRED.append(pd.DataFrame(dict(clock=c, t=t_h, fold=f, variant=var, row=np.where(vam)[0], p1=p1[vam], yhat=yh[vam])))
                CAL.append(pd.DataFrame(dict(clock=c, t=t_h, fold=f, variant=var, row=cal_rows, p1=p_cal if p_cal is not None else np.full(len(yr_cal), np.nan), yhat=yr_cal, y_rng=y_rng[cal_rows], y_rv=y_rv[cal_rows])))
            yh3 = V.iv_log(d.dvol.to_numpy(), t_h); preds["L3"] = (yh3, yh3 - u_rv)
            # L3c (supplementary, NOT preregistered): DVOL with an OLS level / slope calibration on the fold-train coverage rows (separates the VRP bias from the information)
            yh3c = np.full(len(d), np.nan); m3 = trm & np.isfinite(yh3); yh3c[vam] = ols(yh3[m3][:, None], y_rv[m3], yh3[vam][:, None]) if m3.sum() > 200 else np.nan; preds["L3c"] = (yh3c, yh3c - u_rv)
            common = vam & np.isfinite(preds["L0"][0]) & np.isfinite(preds["HAR-full"][0]) & np.isfinite(preds["HAR240"][0])
            for var, (yh, sc) in preds.items():
                for gname, gm in grp.items():
                    mm = common & gm & (np.isfinite(yh3) if gname.endswith("_dv") else True)
                    LAD.append(dict(clock=c, t=t_h, fold=f, group=gname, variant=var, **metrics(y_rv, yh, y_rng, sc, mm)))
            # label-shuffle null for L2 base (fast)
            for k in range(A.n_shuffle):
                perm = np.random.default_rng(1000 * f + k).permutation(int(trm.sum())); X = d[FEATS["L2"]].to_numpy(np.float32)
                pr, _ = fit_reg(X[trm], y_rv[trm][perm], seed=k, fast=True); pc, _ = fit_clf(X[trm], y_rng[trm].astype(int)[perm], seed=k, fast=True)
                yh = np.full(len(d), np.nan); yh[vam] = pr(X[vam]); p1 = np.full(len(d), np.nan)
                if pc is not None: p1[vam] = pc(X[vam])
                for gname in ("pooled", "BTC", "ETH"):
                    SH.append(dict(clock=c, t=t_h, fold=f, k=k, group=gname, **metrics(y_rv, yh, y_rng, p1, common & grp[gname])))
            log(f"  [{c} t={t_h}h fold{f}] L2 qlike {[r['qlike'] for r in LAD if r['clock'] == c and r['t'] == t_h and r['fold'] == f and r['group'] == 'pooled' and r['variant'] == 'L2'][0]:.4f} "
                f"HAR-full {[r['qlike'] for r in LAD if r['clock'] == c and r['t'] == t_h and r['fold'] == f and r['group'] == 'pooled' and r['variant'] == 'HAR-full'][0]:.4f} "
                f"L0 {[r['qlike'] for r in LAD if r['clock'] == c and r['t'] == t_h and r['fold'] == f and r['group'] == 'pooled' and r['variant'] == 'L0'][0]:.4f}  ({time.time() - t0:.0f}s)")
    pd.concat([x for x in PRED if x.clock.iloc[0] == c]).to_parquet(V.CACHE / f"p0_pred_{c}.parquet"); pd.concat([x for x in CAL if x.clock.iloc[0] == c]).to_parquet(V.CACHE / f"p0_cal_{c}.parquet")
LADd = pd.DataFrame(LAD); LADd.to_csv(V.REP / "wv1_p0_ladder.tsv", sep="\t", index=False); SHd = pd.DataFrame(SH); SHd.to_csv(V.REP / "wv1_p0_shuffle.tsv", sep="\t", index=False)

# ═══════════════════════════ tables + gate ═══════════════════════════
ORDER = ["L0"] + [f"HAR{w}" for w in V.SLIDE] + ["HAR-full", "L2", "L2+1m", "L2+ivrv", "N0", "PLANT", "L3", "L3c"]
def piv(c, t_h, metric, groups):
    q = LADd[(LADd.clock == c) & (LADd.t == t_h) & LADd.group.isin(groups)]
    P = q.pivot_table(index="variant", columns=["group", "fold"], values=metric).reindex(ORDER); P.columns = [f"{g}_f{f}" for g, f in P.columns]; return P.reset_index()
GATE = {}
log("## 4. 預測器階梯（valid；QLIKE 越低越好、AUC 越高越好；同折同列；L3 只在 BTC_dv / ETH_dv 覆蓋列有值，該兩欄的 L0–L2 亦限覆蓋列重算）\n")
log("> 儀器註記：(i) **回歸版噪音錨 |QLIKE(N0) − QLIKE(L2)| 極小（≤ 0.002；除錯跑時曾恰為 0）**——HGB 回歸（無子抽樣、確定性）在 min_leaf 60 / l2 1 下幾乎不選 6 欄 iid 高斯作分裂；分類版錨（AUC）0.000–0.003。Gate-P0(a) 於 QLIKE 面實際由 **BTC / ETH × 3 折符號一致性**決定。(ii) **L3c 為非預登記補充讀數**（DVOL 於 fold-train 覆蓋列 OLS 校準截距 / 斜率），用來把 30 日隱含的風險溢酬偏誤與其資訊分開；不入 gate、只能生 open thread。\n")
for c in CLOCKS:
    for t_h in V.T_H[c]:
        log(f"### 時鐘 {c} · t = {t_h}h\n");
        for metric in ("qlike", "auc"):
            log(f"**{metric.upper()}**（BTC / ETH 逐折、U9 pooled）\n"); log(V.md(piv(c, t_h, metric, ["BTC", "ETH", "pooled"]), nd=4)); log("")
        log(f"**QLIKE / AUC 於 DVOL 覆蓋列**（n 見 tsv；fold0 只覆蓋 2021-03-24 之後）\n"); log(V.md(piv(c, t_h, "qlike", ["BTC_dv", "ETH_dv"]).merge(piv(c, t_h, "auc", ["BTC_dv", "ETH_dv"]), on="variant", suffixes=("_q", "_a")), nd=4)); log("")
        q = LADd[(LADd.clock == c) & (LADd.t == t_h)]
        def val(var, g, f, metric="qlike"):
            r = q[(q.variant == var) & (q.group == g) & (q.fold == f)]; return float(r[metric].iloc[0]) if len(r) else np.nan
        # anchor, deltas
        rows = []
        for g in ("BTC", "ETH", "pooled"):
            for f in range(3):
                anc = abs(val("N0", g, f) - val("L2", g, f)); anc_a = abs(val("N0", g, f, "auc") - val("L2", g, f, "auc"))
                rows.append(dict(group=g, fold=f, anchor_q=anc, anchor_auc=anc_a, d_L2_vs_HARfull=val("HAR-full", g, f) - val("L2", g, f), d_HARfull_vs_L0=val("L0", g, f) - val("HAR-full", g, f),
                                 d_1m=val("L2", g, f) - val("L2+1m", g, f), d_ivrv=val("L2", g, f) - val("L2+ivrv", g, f), d_PLANT=val("L2", g, f) - val("PLANT", g, f),
                                 dauc_L2_vs_HARfull=val("L2", g, f, "auc") - val("HAR-full", g, f, "auc"), dauc_1m=val("L2+1m", g, f, "auc") - val("L2", g, f, "auc"), dauc_ivrv=val("L2+ivrv", g, f, "auc") - val("L2", g, f, "auc"),
                                 shuffle_auc_p95=float(np.nanquantile(SHd[(SHd.clock == c) & (SHd.t == t_h) & (SHd.fold == f) & (SHd.group == g)].auc, 0.95)) if len(SHd) else np.nan,
                                 shuffle_qlike_p05=float(np.nanquantile(SHd[(SHd.clock == c) & (SHd.t == t_h) & (SHd.fold == f) & (SHd.group == g)].qlike, 0.05)) if len(SHd) else np.nan))
        D_ = pd.DataFrame(rows); log("**增量與噪音錨**（ΔQLIKE > 0 = 前者較好；d_L2_vs_HARfull = QLIKE(HAR-full) − QLIKE(L2)；anchor = |N0 − L2|；shuffle = label-shuffle L2 null）\n"); log(V.md(D_, nd=4)); log("")
        # DVOL comparison rows
        dvr = []
        for g in ("BTC_dv", "ETH_dv"):
            for f in range(3):
                dvr.append(dict(group=g, fold=f, n=int(q[(q.variant == "L3") & (q.group == g) & (q.fold == f)].n.iloc[0]), **{f"d_{v}_vs_L3": val("L3", g, f) - val(v, g, f) for v in ("L0", "HAR-full", "L2")},
                                **{f"dauc_{v}_vs_L3": val(v, g, f, "auc") - val("L3", g, f, "auc") for v in ("L0", "HAR-full", "L2")},
                                **{f"d_{v}_vs_L3c(supp)": val("L3c", g, f) - val(v, g, f) for v in ("HAR-full", "L2")}))
        DV_ = pd.DataFrame(dvr); log("**對 L3 DVOL 隱含**（d_X_vs_L3 = QLIKE(L3) − QLIKE(X) > 0 = X 贏市場隱含）\n"); log(V.md(DV_, nd=4)); log("")
        # gate evaluation
        def sign_consistent(col, frame, groups=("BTC", "ETH")):
            v = frame[frame.group.isin(groups)]; return bool((v[col] > 0).all()) or bool((v[col] < 0).all())
        be = D_[D_.group.isin(["BTC", "ETH"])]
        ga = bool((be.d_L2_vs_HARfull > 0).all()) and bool((be.d_L2_vs_HARfull > be.anchor_q).all())
        ga_sign = sign_consistent("d_L2_vs_HARfull", D_)
        gb = {v: sign_consistent(f"d_{v}_vs_L3", DV_, ("BTC_dv", "ETH_dv")) for v in ("L0", "HAR-full", "L2")}
        gb_win = {v: ("贏" if (DV_[f"d_{v}_vs_L3"] > 0).all() else "輸" if (DV_[f"d_{v}_vs_L3"] < 0).all() else "不分") for v in ("L0", "HAR-full", "L2")}
        gc = bool((be.d_PLANT > be.anchor_q).all())
        kill = bool((be.d_L2_vs_HARfull <= be.anchor_q).all()) and bool((be.d_HARfull_vs_L0 <= be.anchor_q).all())
        sub1m = bool((be.d_1m <= be.anchor_q).all()); subiv = bool((be.d_ivrv <= be.anchor_q).all())
        GATE[(c, t_h)] = dict(clock=c, t=t_h, gate_a=ga, gate_a_sign=ga_sign, gate_b=gb, gate_b_win=gb_win, gate_c=gc, kill=kill, sub1m_le_anchor=sub1m, subivrv_le_anchor=subiv,
                              mean_d_L2_HAR_btc=float(be[be.group == "BTC"].d_L2_vs_HARfull.mean()), mean_d_L2_HAR_eth=float(be[be.group == "ETH"].d_L2_vs_HARfull.mean()), mean_anchor=float(be.anchor_q.mean()),
                              mean_d_HAR_L0_btc=float(be[be.group == "BTC"].d_HARfull_vs_L0.mean()), mean_d_HAR_L0_eth=float(be[be.group == "ETH"].d_HARfull_vs_L0.mean()))
        log(f"→ **Gate-P0(a)** L2 對 HAR-full ΔQLIKE > 錨 ∧ BTC/ETH 三折同號：{'PASS' if ga else 'FAIL'}（同號 {ga_sign}；BTC 均 {GATE[(c, t_h)]['mean_d_L2_HAR_btc']:+.4f} / ETH 均 {GATE[(c, t_h)]['mean_d_L2_HAR_eth']:+.4f} vs 錨均 {GATE[(c, t_h)]['mean_anchor']:.4f}）；"
            f"**(b)** 對 L3 三折同號：{ {v: (gb[v], gb_win[v]) for v in gb} }；**(c)** PLANT 可讀（ΔQLIKE > 錨 於 BTC/ETH 全折）：{'PASS' if gc else 'FAIL'}；"
            f"**Kill-P0**（L2 ≤ HAR-full ∧ HAR-full ≤ L0 於 BTC/ETH，以錨為界）：{'**觸發**' if kill else '未觸發'}；子臂 +1m ≤ 錨：{sub1m}、+ivrv ≤ 錨：{subiv}\n")
        # slide_window axis: HAR(w) spread
        hw = q[(q.group.isin(["BTC", "ETH"])) & (q.variant.str.startswith("HAR"))].pivot_table(index="variant", columns="group", values="qlike", aggfunc="mean").reindex([f"HAR{w}" for w in V.SLIDE] + ["HAR-full"])
        log("slide_window 軸（HAR(w) QLIKE 三折均，BTC / ETH）：\n"); log(V.md(hw.reset_index(), nd=4)); log("")
pd.DataFrame([dict(clock=k[0], t=k[1], **{kk: str(vv) for kk, vv in v.items() if kk not in ("clock", "t")}) for k, v in GATE.items()]).to_csv(V.REP / "wv1_p0_gate.tsv", sep="\t", index=False)

# ═══════════════════════════ 5. 1h vs 4h clock at t = 4h ═══════════════════════════
if "4h" in CLOCKS and "1h" in CLOCKS:
    log("## 5. 1h 時鐘臂 vs 4h 時鐘（t = 4h；L2 與 HAR-full 的 AUC / QLIKE 差，1h − 4h；BTC / ETH 逐折）\n")
    rows = []
    for var in ("L0", "HAR-full", "L2"):
        for g in ("BTC", "ETH", "pooled"):
            for f in range(3):
                a = LADd[(LADd.clock == "4h") & (LADd.t == 4) & (LADd.variant == var) & (LADd.group == g) & (LADd.fold == f)].iloc[0]
                b = LADd[(LADd.clock == "1h") & (LADd.t == 4) & (LADd.variant == var) & (LADd.group == g) & (LADd.fold == f)].iloc[0]
                rows.append(dict(variant=var, group=g, fold=f, auc_4h=a.auc, auc_1h=b.auc, dauc=b.auc - a.auc, qlike_4h=a.qlike, qlike_1h=b.qlike, dqlike=a.qlike - b.qlike))
    C5 = pd.DataFrame(rows); log(V.md(C5, nd=4)); log("")
    log(f"→ 1h 時鐘 L2 AUC − 4h（BTC/ETH 六格）：均 {C5[(C5.variant == 'L2') & C5.group.isin(['BTC', 'ETH'])].dauc.mean():+.4f}，正格數 {int((C5[(C5.variant == 'L2') & C5.group.isin(['BTC', 'ETH'])].dauc > 0).sum())}/6（P-6 前半：預測面 1h 較好）\n")

# ═══════════════════════════ 6. asymmetry index (record only) ═══════════════════════════
log("## 6. 記錄件：不對稱指數 A_t = (MFE − MAE)/(MFE + MAE)（4h 時鐘，t 內 clock bar H/L 相對 C；不入 gate）\n")
if "4h" in CLOCKS:
    d = DF["4h"]; b_by = {s: V.load_bars(s, "4h") for s in V.U9}; P0P = pd.concat([x for x in PRED if x.clock.iloc[0] == "4h"])
    for t_h in V.T_H["4h"]:
        tb = int(t_h * 60 / 240); mfe = np.full(len(d), np.nan); mae = np.full(len(d), np.nan)
        for s in V.U9:
            b = b_by[s]; H, L, C = (b[k].to_numpy(float) for k in "hlc"); N = len(C)
            Hf = pd.Series(H[::-1]).rolling(tb, min_periods=tb).max().to_numpy()[::-1]; Lf = pd.Series(L[::-1]).rolling(tb, min_periods=tb).min().to_numpy()[::-1]
            mf = np.full(N, np.nan); ma = np.full(N, np.nan); mf[:N - tb] = Hf[1:N - tb + 1] / C[:N - tb] - 1; ma[:N - tb] = 1 - Lf[1:N - tb + 1] / C[:N - tb]
            rows_s = d.row.to_numpy()[(d.sym == s).to_numpy()]; mfe[(d.sym == s).to_numpy()] = mf[rows_s]; mae[(d.sym == s).to_numpy()] = ma[rows_s]
        A_ = (mfe - mae) / (mfe + mae); y = d[f"y_rng_{t_h}"].to_numpy(); ok = np.isfinite(A_) & np.isfinite(y)
        qa = pd.qcut(A_[ok], 5, labels=False, duplicates="drop"); tab = pd.DataFrame({"A_quintile": qa, "y_rng": y[ok], "absA": np.abs(A_[ok])}).groupby("A_quintile").agg(n=("y_rng", "size"), p_rng=("y_rng", "mean"), mean_absA=("absA", "mean")).reset_index()
        log(f"t = {t_h}h：A 五分位 × P(y_rng = 1)（A 為符號 × 幅度混合物；MSP 規範不作置信度）\n"); log(V.md(tab, nd=3)); log("")
        pp = P0P[(P0P.t == t_h) & (P0P.variant == "L2")]; pa = np.full(len(d), np.nan); pa[pp.row.to_numpy()] = pp.p1.to_numpy(); ok2 = ok & np.isfinite(pa)
        qd = pd.qcut(pa[ok2], 10, labels=False, duplicates="drop"); tab2 = pd.DataFrame({"p_decile": qd, "A": A_[ok2], "absA": np.abs(A_[ok2]), "y": y[ok2]}).groupby("p_decile").agg(n=("A", "size"), mean_A=("A", "mean"), mean_absA=("absA", "mean"), p_rng=("y", "mean")).reset_index()
        log(f"t = {t_h}h：L2 校準 P(y_rng = 1) 十分位 × A（均值、|A| 均值、實際 P(y_rng)）\n"); log(V.md(tab2, nd=3)); log("")
        tab.to_csv(V.REP / f"wv1_p0_asym_{t_h}.tsv", sep="\t", index=False)

# ═══════════════════════════ verdict ═══════════════════════════
log("## 7. P0 判定\n")
for (c, t_h), gv in GATE.items():
    log(f"- 時鐘 {c} t={t_h}h：Gate-P0(a) {'PASS' if gv['gate_a'] else 'FAIL'}、(b) {gv['gate_b_win']}、(c) {'PASS' if gv['gate_c'] else 'FAIL'}、Kill-P0 {'觸發' if gv['kill'] else '未觸發'}")
main_kill = GATE[("4h", 4)]["kill"] if ("4h", 4) in GATE else None; main_c = GATE[("4h", 4)]["gate_c"] if ("4h", 4) in GATE else None
log(f"\n→ 主臂（4h 時鐘 t=4h）：{'**Kill-P0 觸發 → P2 只跑狀態 gate 作記錄件、預測 gate 不跑**' if main_kill else 'Kill-P0 未觸發 → P1 → P2 三 gate 同框'}；儀器 (c) {'可讀' if main_c else '**不可讀 → 全井暫停**'}。")
log("\n凍結預測對照（P0 相關）：P-1（L2 對 HAR-full 落錨內、+1m ≤ 錨、+ivrv ≤ 錨）、P-2（HAR(w) 於 w ≥ 60 相近、HAR-full ≈ 最佳單 w）、P-3（4h 贏 DVOL、24h 輸或不分）、P-6 前半（1h AUC > 4h）、P-8（PLANT 三折可讀）於報告 §4–§5 逐項讀取；判讀寫入 research_tree.md。")
log(f"\n耗時 {time.time() - t0:.0f} s。")
(V.REP / "wv1_p0_audit.md").write_text("\n".join(LOG) + "\n"); print("written", V.REP / "wv1_p0_audit.md")
