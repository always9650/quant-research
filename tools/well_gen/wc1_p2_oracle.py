"""well_clock1 P2 — oracle-conditional decomposition of the "1-min is 90 % noise" claim (spec Q4/Q5).
Hindsight events on the 1-min grid: |log C(t+H)/C(t)| ≥ fold-train q-quantile, onsets = first bar of a run, deduped ≥ H.
  Q_A  in-event direction MI  : sample = onsets, y = sign(r_fwd), X = v5 features at onset (PIT).
  Q_B  event identifiability  : sample = onsets ∪ vol-matched controls (|r_fwd| < train median, trailing RV_240 tercile matched), y = is_event;
                                readings: all 139 cols / no-vol (88 cols); lead-time L ∈ {1,15,60,240} min (X at onset − L).
  Q_C  dilution ratio         : pooled (all bars subsample) MI + Spearman IC vs onset-only IC.
Controls: P1_flat (linear planted label on non-vol cols), P3_plant (+0.5σ on MS_Return_5 at event rows, no-vol reading).
Readout = wg8 HGB + temperature; mi_lb + AUC; label-permutation null. Secondary: U9 4h W1 segments with wg10 S0 features."""
from __future__ import annotations
import argparse, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from wc1_common import (load_v5, is_vol_col, time_folds, readout_mi, REP, DEV_END_MIN, md, load_segments, seg_fold_masks, hgb, mi_lb)
from sklearn.metrics import roc_auc_score, log_loss

GRIDS = [(24, 0.90), (24, 0.95), (168, 0.90), (168, 0.95)]
LEADS = [1, 15, 60, 240]

def onsets_from(mask, Hm):
    idx = np.where(mask)[0]; out = []; last = -10 ** 9
    for i in idx:
        if i - last >= Hm: out.append(i); last = i
    return np.asarray(out, int)

def vol_matched_controls(cand, ev, rv_terc, rng):
    out = []
    for t in (0, 1, 2):
        need = int((rv_terc[ev] == t).sum()); pool = cand[rv_terc[cand] == t]
        if need and len(pool): out.append(rng.choice(pool, min(need, len(pool)), replace=False))
    return np.sort(np.concatenate(out)) if out else np.asarray([], int)

def read(Xtr, ytr, Xva, yva, n_null, rng, fast=False):
    mi, auc = readout_mi(Xtr, ytr, Xva, yva)
    nulls = []
    for _ in range(n_null):
        m, _ = readout_mi(Xtr, rng.permutation(ytr), Xva, rng.permutation(yva), fast=True); nulls.append(m)
    nulls = np.array(nulls, float)
    return dict(mi=mi, auc=auc, null95=float(np.nanquantile(nulls, 0.95)) if n_null else np.nan, null_mean=float(np.nanmean(nulls)) if n_null else np.nan)

def main(n_null=20, seed=0):
    t0 = time.time(); rng = np.random.default_rng(seed)
    arr, names, ts_all, keep = load_v5(); feats = names[5:]; vol_ix = np.array([is_vol_col(c) for c in feats]); novol = np.where(~vol_ix)[0]
    ts = ts_all[keep]; close = np.asarray(arr[keep, 4]); lc = np.log(close); n = len(lc)
    r1 = np.diff(lc, prepend=lc[0]); rv240 = pd.Series(r1).rolling(240, min_periods=60).std().to_numpy()
    def X_at(rows, cols=None):
        rows = np.asarray(rows); order = np.argsort(rows); out = np.asarray(arr[keep[rows[order]], 5:]); inv = np.empty_like(order); inv[order] = np.arange(len(order))
        out = out[inv]; return out if cols is None else out[:, cols]
    folds = time_folds(ts); rows = []; pooled_pred = {}
    ms5 = feats.index("MS_Return_5")
    for Hh, q in GRIDS:
        Hm = Hh * 60; rf = np.full(n, np.nan); rf[:-Hm] = lc[Hm:] - lc[:-Hm]; a = np.abs(rf); fin = np.isfinite(rf)
        for k, (tr, va, cut, end) in enumerate(folds):
            thr = np.nanquantile(a[tr & fin], q); med = np.nanquantile(a[tr & fin], 0.5); rvq = np.nanquantile(rv240[tr], [1 / 3, 2 / 3])
            rv_terc = np.digitize(np.nan_to_num(rv240, nan=np.nanmedian(rv240)), rvq)
            sets = {}
            for nm, m in (("tr", tr), ("va", va)):
                mm = m & fin & (np.arange(n) >= 240 * 2)
                ev = onsets_from((a >= thr) & mm, Hm); cand = np.where((a < med) & mm)[0]
                # controls must not sit inside an event window: drop candidates within ±H of any event bar
                evbar = (a >= thr) & mm; near = np.convolve(evbar.astype(np.int8), np.ones(2 * Hm + 1, np.int8), "same") > 0
                cand = cand[~near[cand]]
                ct = vol_matched_controls(cand, ev, rv_terc, rng); sets[nm] = (ev, ct)
            (ev_tr, ct_tr), (ev_va, ct_va) = sets["tr"], sets["va"]
            grade = "main" if len(ev_va) >= 150 else "obs"
            base = dict(H=Hh, q=q, fold=k, n_ev_tr=len(ev_tr), n_ev_va=len(ev_va), n_ct_tr=len(ct_tr), n_ct_va=len(ct_va), grade=grade)
            print(f"grid H{Hh} q{q} fold{k}: ev {len(ev_tr)}/{len(ev_va)} ct {len(ct_tr)}/{len(ct_va)} [{grade}]", flush=True)
            if len(ev_tr) < 60 or len(ev_va) < 20: rows.append(dict(**base, quantity="skipped")); continue
            # Q_A direction given onset
            Xtr, Xva = X_at(ev_tr), X_at(ev_va); ytr = (rf[ev_tr] > 0).astype(int); yva = (rf[ev_va] > 0).astype(int)
            rows.append(dict(**base, quantity="Q_A_dir", reading="all", lead=1, **read(Xtr, ytr, Xva, yva, n_null, rng)))
            rows.append(dict(**base, quantity="Q_A_dir", reading="novol", lead=1, **read(Xtr[:, novol], ytr, Xva[:, novol], yva, n_null, rng)))
            # Q_B identifiability, leads
            for L in LEADS:
                str_ = np.r_[ev_tr, ct_tr] - (L - 1); sva = np.r_[ev_va, ct_va] - (L - 1)   # X at onset − (L−1) rows … L=1 = the onset bar itself (close known)
                ytr = np.r_[np.ones(len(ev_tr), int), np.zeros(len(ct_tr), int)]; yva = np.r_[np.ones(len(ev_va), int), np.zeros(len(ct_va), int)]
                Xtr, Xva = X_at(str_), X_at(sva); nn = n_null if L == 1 else max(n_null // 2, 5)
                rows.append(dict(**base, quantity="Q_B_ident", reading="all", lead=L, **read(Xtr, ytr, Xva, yva, nn, rng)))
                r_nv = read(Xtr[:, novol], ytr, Xva[:, novol], yva, nn, rng); rows.append(dict(**base, quantity="Q_B_ident", reading="novol", lead=L, **r_nv))
                if L == 1:
                    # P3_plant: +0.5σ on MS_Return_5 at event rows (no-vol reading)
                    Xp_tr, Xp_va = Xtr[:, novol].copy(), Xva[:, novol].copy(); j = list(novol).index(ms5); sd = np.nanstd(Xp_tr[:, j])
                    Xp_tr[ytr == 1, j] += 0.5 * sd; Xp_va[yva == 1, j] += 0.5 * sd
                    rows.append(dict(**base, quantity="P3_plant", reading="novol", lead=1, **read(Xp_tr, ytr, Xp_va, yva, 5, rng)))
                    # P1_flat: linear planted label on 5 random non-vol cols
                    cols = rng.choice(novol, 5, replace=False); w = rng.normal(size=5)
                    z_tr = np.nan_to_num(Xtr[:, cols]) @ w; z_va = np.nan_to_num(Xva[:, cols]) @ w; s = np.std(z_tr)
                    yf_tr = (z_tr + rng.normal(scale=s, size=len(z_tr)) > np.median(z_tr)).astype(int); yf_va = (z_va + rng.normal(scale=s, size=len(z_va)) > np.median(z_tr)).astype(int)
                    rows.append(dict(**base, quantity="P1_flat", reading="novol", lead=1, **read(Xtr[:, novol], yf_tr, Xva[:, novol], yf_va, 5, rng)))
            # Q_C: pooled (all bars) vs onset-only — IC and MI
            if q == 0.90:
                ptr = np.sort(rng.choice(np.where(tr & fin)[0], min(60000, int((tr & fin).sum())), replace=False)); pva = np.sort(rng.choice(np.where(va & fin)[0], min(30000, int((va & fin).sum())), replace=False))
                Xtr, Xva = X_at(ptr), X_at(pva); ytr = (rf[ptr] > 0).astype(int); yva = (rf[pva] > 0).astype(int)
                rp = read(Xtr, ytr, Xva, yva, 5, rng); rows.append(dict(**base, quantity="Q_C_pooled_dir", reading="all", lead=1, **rp))
                ic_pool = np.array([spearmanr(Xva[:, j], rf[pva]).correlation for j in range(Xva.shape[1])])
                Xev = X_at(ev_va); ic_on = np.array([spearmanr(Xev[:, j], rf[ev_va]).correlation for j in range(Xev.shape[1])]) if len(ev_va) >= 20 else np.full(Xva.shape[1], np.nan)
                rows.append(dict(**base, quantity="Q_C_ic", reading="pooled", lead=1, mi=np.nan, auc=np.nan, null95=np.nan, null_mean=np.nan,
                                 ic_max=float(np.nanmax(np.abs(ic_pool))), ic_p95=float(np.nanquantile(np.abs(ic_pool), 0.95)), ic_top=feats[int(np.nanargmax(np.abs(ic_pool)))]))
                rows.append(dict(**base, quantity="Q_C_ic", reading="onset", lead=1, mi=np.nan, auc=np.nan, null95=np.nan, null_mean=np.nan,
                                 ic_max=float(np.nanmax(np.abs(ic_on))), ic_p95=float(np.nanquantile(np.abs(ic_on), 0.95)), ic_top=feats[int(np.nanargmax(np.abs(ic_on)))], p_event=float(((a >= thr) & va & fin).mean())))
            print(f"  done fold {k} {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows); res.to_csv(REP / "wc1_p2_rows.tsv", sep="\t", index=False, float_format="%.4f")
    # ───── secondary: U9 4h W1 segments × wg10 S0 features ─────
    sec = secondary(rng, n_null); sec.to_csv(REP / "wc1_p2_secondary.tsv", sep="\t", index=False, float_format="%.4f")
    write_report(res, sec, t0)

def secondary(rng, n_null):
    from tools.well_gen.wg10_common import build_paths, S0_FEATS
    from tools.well_gen.wg9_common import load_ohlc
    seg = load_segments(); S0 = build_paths(seg)["S0"]; ok = np.isfinite(S0).all(1); rows = []
    # 168h forward from 4h series per sym
    f168 = np.full(len(seg), np.nan)
    for s, g in seg.groupby("sym"):
        c = np.log(load_ohlc(s).C); f = (c.shift(-42) - c).reindex(g.ts).to_numpy(); f168[g.index] = f
    seg["f24"] = np.log1p(seg.seg_fwd); seg["f168"] = f168
    rv = seg.sigma_t.to_numpy()
    for Hh in (24, 168):
        rf = seg[f"f{Hh}"].to_numpy(); a = np.abs(rf); fin = np.isfinite(rf) & ok
        for q in (0.90, 0.95):
            for k, (tr, va, cut, end) in enumerate(seg_fold_masks(seg)):
                thr = np.nanquantile(a[tr & fin], q); med = np.nanquantile(a[tr & fin], 0.5); rvq = np.nanquantile(rv[tr & fin], [1 / 3, 2 / 3]); terc = np.digitize(rv, rvq)
                sets = {}
                for nm, m in (("tr", tr), ("va", va)):
                    ev = []; 
                    for s, g in seg[m & fin & (a >= thr)].groupby("sym"):
                        last = pd.Timestamp("1970-01-01")
                        for i, t in zip(g.index, g.ts):
                            if t - last >= pd.Timedelta(hours=Hh): ev.append(i); last = t
                    ev = np.asarray(ev, int); cand = np.where(m & fin & (a < med))[0]; ct = vol_matched_controls(cand, ev, terc, rng); sets[nm] = (ev, ct)
                (ev_tr, ct_tr), (ev_va, ct_va) = sets["tr"], sets["va"]
                base = dict(H=Hh, q=q, fold=k, n_ev_tr=len(ev_tr), n_ev_va=len(ev_va), n_ct_va=len(ct_va), grade="main" if len(ev_va) >= 150 else "obs")
                if len(ev_tr) < 60 or len(ev_va) < 20: continue
                rows.append(dict(**base, quantity="Q_A_dir", **read(S0[ev_tr], (rf[ev_tr] > 0).astype(int), S0[ev_va], (rf[ev_va] > 0).astype(int), n_null, rng)))
                Xtr = S0[np.r_[ev_tr, ct_tr]]; Xva = S0[np.r_[ev_va, ct_va]]; ytr = np.r_[np.ones(len(ev_tr), int), np.zeros(len(ct_tr), int)]; yva = np.r_[np.ones(len(ev_va), int), np.zeros(len(ct_va), int)]
                rows.append(dict(**base, quantity="Q_B_ident_all", **read(Xtr, ytr, Xva, yva, n_null, rng)))
                nv = [i for i, f in enumerate(S0_FEATS) if f not in ("rv_ratio", "range42", "vol_size", "sigma_ratio")]; nv = [i for i in nv if i < S0.shape[1]]
                rows.append(dict(**base, quantity="Q_B_ident_novol", **read(Xtr[:, nv], ytr, Xva[:, nv], yva, n_null, rng)))
    return pd.DataFrame(rows)

def write_report(res, sec, t0):
    L = ["# well_clock1 P2 — oracle-conditional 三分解（BTC 1-min v5 主、U9 4h S0 副）", "",
         "事件 = 事後 |log C(t+H)/C(t)| ≥ fold-train q 分位；onset 去重 ≥ H；對照 = |r_fwd| < 中位、不落事件窗 ±H、trailing RV_240 三分位 vol-matched。讀出 = HGB + temperature；mi_lb（nats）+ AUC；label-permutation null。grade main = valid onsets ≥ 150。", ""]
    main_ = res[res.quantity.isin(["Q_A_dir", "Q_B_ident"])]
    for qn, title in (("Q_A_dir", "Q_A 事件內方向（已知 onset，能否讀出方向）"), ("Q_B_ident", "Q_B 事件可辨識（onset vs vol-matched 對照）")):
        sub = main_[main_.quantity == qn]
        for rd in ("all", "novol"):
            s2 = sub[sub.reading == rd]
            if qn == "Q_B_ident":
                piv = s2.pivot_table(index=["H", "q", "fold", "grade", "n_ev_va"], columns="lead", values="mi").reset_index()
                piv2 = s2.pivot_table(index=["H", "q", "fold"], columns="lead", values="null95").reset_index()
                L += [f"## {title} — reading = {rd}（欄 = lead 分鐘，值 = mi_lb）", "", md(piv), "", "null95 對照：", "", md(piv2), ""]
            else:
                L += [f"## {title} — reading = {rd}", "", md(s2[["H", "q", "fold", "grade", "n_ev_va", "mi", "auc", "null95", "null_mean"]].reset_index(drop=True)), ""]
    ctl = res[res.quantity.isin(["P1_flat", "P3_plant"])]
    L += ["## 控制（no-vol 讀法）", "", md(ctl[["H", "q", "fold", "quantity", "mi", "auc", "null95"]].reset_index(drop=True)), ""]
    qc = res[res.quantity.str.startswith("Q_C")]
    L += ["## Q_C 稀釋比（q = 0.90）", "", md(qc[["H", "fold", "quantity", "reading", "mi", "auc", "null95", "ic_max", "ic_p95", "ic_top", "p_event"]].reset_index(drop=True)), ""]
    L += ["## 副讀數：U9 4h W1 段 × wg10 S0（18 維）", "", md(sec.reset_index(drop=True)) if len(sec) else "(none)", ""]
    # verdict helpers
    def passes(df):
        d = df.dropna(subset=["mi"]); return int(((d.mi > d.null95) & (d.mi > 0.002)).sum()), len(d)
    qa = main_[(main_.quantity == "Q_A_dir") & (main_.reading == "all")]; qb_nv = main_[(main_.quantity == "Q_B_ident") & (main_.reading == "novol") & (main_.lead == 1)]
    qb_all = main_[(main_.quantity == "Q_B_ident") & (main_.reading == "all") & (main_.lead == 1)]; qb15 = main_[(main_.quantity == "Q_B_ident") & (main_.reading == "novol") & (main_.lead >= 15)]
    pa, na = passes(qa); pb, nb = passes(qb_nv); pba, nba = passes(qb_all); p15, n15 = passes(qb15)
    mainb = qb_nv[qb_nv.grade == "main"]
    L += ["## 判定", "", f"- Q_A（all）過 Go 格數 {pa}/{na}（P-2 預測 0）", f"- Q_B all 過 Go {pba}/{nba}（P-3 預測：多數過，vol 聚集）；**Q_B novol lead 1 過 Go {pb}/{nb}**，main 格 mi = {', '.join(f'{v:+.4f}' for v in mainb.mi)}（P-3 預測 ≤ +0.01）",
          f"- Q_B novol lead ≥ 15 min 過 Go {p15}/{n15}（P-3 預測 0）", f"- P3_plant mi = {', '.join(f'{v:+.3f}' for v in ctl[ctl.quantity == 'P3_plant'].mi)}（須 ≥ +0.05）", "",
          f"**出水條件 P-6（Q_B novol ≥ 2 折 > +0.02 且 lead ≥ 15）：{'成立' if ((qb15.mi > 0.02) & (qb15.mi > qb15.null95)).sum() >= 2 else '不成立'}**", "", f"耗時 {time.time() - t0:.0f}s"]
    (REP / "wc1_p2_oracle.md").write_text("\n".join(L) + "\n"); print("\n".join(L[-9:]))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n_null", type=int, default=20); a = ap.parse_args(); main(a.n_null)
