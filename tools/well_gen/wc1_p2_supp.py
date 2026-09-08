"""well_clock1 P2/P3 supplement.
(a) Q_A onset-boundary check (BTC 1-min, H24, q ∈ {0.90, 0.95}): first-bar onset (as P2) vs random in-run bar vs first-bar with X at onset − 240 min
    vs pseudo-onsets = first bars of runs of *moderate* |r_fwd| (train quantile 0.50–0.70 band). If the pseudo-onset AUC is as high, the Q_A pass is the
    run-start selection mechanism (the bar before an onset had |r_fwd| < thr ⇒ the recent path is mechanically tied to the event direction), not tradable information.
(b) P3b: Q_B (no-vol, vol-matched) on the T1 vol-clock epoch grid (onsets snapped to the next epoch, controls from epoch bars).
(c) P3 T0 intraday-phase spread: daily rebalance at 00/04/08/12/16/20 UTC (wall variant) → is the T4 mean shift a phase-luck effect?"""
from __future__ import annotations
import time
import numpy as np, pandas as pd
from wc1_common import (UNIVERSE9, load_v5, is_vol_col, time_folds, REP, md, load_1min, sharpe, sharpe_ex2021)
from wc1_p2_oracle import onsets_from, vol_matched_controls, read
from wc1_p3_clock import trailing_theta, epochs_cum_var, calibrate_k, strategy_on_epochs, portfolio_daily, run_sym

def rand_in_run(mask, Hm, rng):
    idx = np.where(mask)[0]
    if not len(idx): return np.asarray([], int)
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1); out = []; last = -10 ** 9
    for r in runs:
        i = int(rng.choice(r))
        if i - last >= Hm: out.append(i); last = i
    return np.asarray(out, int)

def main(n_null=10, seed=1):
    t0 = time.time(); rng = np.random.default_rng(seed)
    arr, names, ts_all, keep = load_v5(); feats = names[5:]; novol = np.where(~np.array([is_vol_col(c) for c in feats]))[0]
    ts = ts_all[keep]; close = np.asarray(arr[keep, 4]); lc = np.log(close); n = len(lc)
    r1 = np.diff(lc, prepend=lc[0]); rv240 = pd.Series(r1).rolling(240, min_periods=60).std().to_numpy()
    def X_at(rows, cols=None):
        rows = np.asarray(rows); order = np.argsort(rows); out = np.asarray(arr[keep[rows[order]], 5:]); inv = np.empty_like(order); inv[order] = np.arange(len(order)); out = out[inv]
        return out if cols is None else out[:, cols]
    folds = time_folds(ts); rows = []
    Hm = 1440; rf = np.full(n, np.nan); rf[:-Hm] = lc[Hm:] - lc[:-Hm]; a = np.abs(rf); fin = np.isfinite(rf)
    # T1 epoch grid (PIT trailing calibration, k from fold-train) for P3b
    th_v = trailing_theta(r1 * r1, ts, "cum")
    for q in (0.90, 0.95):
        for k, (tr, va, cut, end) in enumerate(folds):
            thr = np.nanquantile(a[tr & fin], q); lo_m, hi_m = np.nanquantile(a[tr & fin], [0.50, 0.70]); med = np.nanquantile(a[tr & fin], 0.5)
            rvq = np.nanquantile(rv240[tr], [1 / 3, 2 / 3]); rv_terc = np.digitize(np.nan_to_num(rv240, nan=np.nanmedian(rv240)), rvq)
            S = {}
            for nm, m in (("tr", tr), ("va", va)):
                mm = m & fin & (np.arange(n) >= 480)
                S[nm] = dict(first=onsets_from((a >= thr) & mm, Hm), rand=rand_in_run((a >= thr) & mm, Hm, rng),
                             pseudo=onsets_from((a >= lo_m) & (a < hi_m) & mm, Hm))
            base = dict(H=24, q=q, fold=k, n_va=len(S["va"]["first"]))
            for var in ("first", "rand", "pseudo"):
                e_tr, e_va = S["tr"][var], S["va"][var]
                if len(e_tr) < 60 or len(e_va) < 20: continue
                ytr = (rf[e_tr] > 0).astype(int); yva = (rf[e_va] > 0).astype(int)
                for lead in ((1, 240) if var == "first" else (1,)):
                    Xtr, Xva = X_at(e_tr - (lead - 1)), X_at(e_va - (lead - 1))
                    rows.append(dict(**base, quantity="Q_A", variant=var, lead=lead, n_tr=len(e_tr), n_va_used=len(e_va), **read(Xtr, ytr, Xva, yva, n_null, rng)))
            # (b) P3b — Q_B novol on the T1 epoch grid
            kv = calibrate_k(epochs_cum_var, r1 * r1, th_v, tr); ep = epochs_cum_var(r1 * r1, th_v * kv); is_ep = np.zeros(n, bool); is_ep[ep] = True
            evbar = (a >= thr) & fin; near = np.convolve(evbar.astype(np.int8), np.ones(2 * Hm + 1, np.int8), "same") > 0
            S2 = {}
            for nm, m in (("tr", tr), ("va", va)):
                mm = m & fin & (np.arange(n) >= 480)
                on = onsets_from((a >= thr) & mm, Hm); snap = ep[np.searchsorted(ep, on)] if len(on) else on; snap = snap[snap < n]
                cand = np.where((a < med) & mm & is_ep)[0]; cand = cand[~near[cand]]
                S2[nm] = (snap, vol_matched_controls(cand, snap, rv_terc, rng))
            (e_tr, c_tr), (e_va, c_va) = S2["tr"], S2["va"]
            if len(e_tr) >= 60 and len(e_va) >= 20:
                Xtr = X_at(np.r_[e_tr, c_tr], novol); Xva = X_at(np.r_[e_va, c_va], novol)
                ytr = np.r_[np.ones(len(e_tr), int), np.zeros(len(c_tr), int)]; yva = np.r_[np.ones(len(e_va), int), np.zeros(len(c_va), int)]
                rows.append(dict(**base, quantity="P3b_Q_B_novol_epoch", variant="T1", lead=1, n_tr=len(e_tr), n_va_used=len(e_va), **read(Xtr, ytr, Xva, yva, n_null, rng)))
            print(f"q{q} fold{k} {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows); res.to_csv(REP / "wc1_p2_supp.tsv", sep="\t", index=False, float_format="%.4f")
    # (c) T0 phase spread (wall variant), all U9
    ph_rows = []; per = {}
    for s in UNIVERSE9:
        full, _ = load_1min(s, cols=("Close", "Volume")); idx = full.index; c = full.Close.to_numpy()
        from wc1_common import price_fn, H4
        P = price_fn(s); c4 = full.Close.resample("4h").last().dropna(); s4 = np.log(c4).diff().ewm(span=180, min_periods=60).std()
        s4i = s4.reindex(pd.date_range(s4.index[0], s4.index[-1] + H4, freq="min")).ffill()
        def sig4h(t): return s4i.reindex(pd.DatetimeIndex(t).floor("min")).to_numpy()
        for ph in (0, 4, 8, 12, 16, 20):
            ep = np.where((idx.minute == 0) & (idx.hour % 4 == ph % 4))[0]
            # rotate so that rebalance (every 6th epoch) lands on hour `ph`
            first = np.where(idx[ep].hour == ph)[0][0]; ep = ep[first:]
            for k, (tr, va, cut, end) in enumerate(time_folds(idx)):
                df = strategy_on_epochs(s, ep, idx, c, variant="wall", train_mask=tr, P=P, sig4h=sig4h)
                per[(s, ph, k)] = df[(df.t_open >= cut) & (df.t_open < end)]
    for ph in (0, 4, 8, 12, 16, 20):
        dp = portfolio_daily({s: pd.concat([per[(s, ph, k)] for k in range(3)]) for s in UNIVERSE9})
        ph_rows.append(dict(rebalance_hour_utc=ph, sharpe_mf=sharpe(dp), ex2021=sharpe_ex2021(dp), ann_pct=float(dp.mean() * 365 * 100)))
    phs = pd.DataFrame(ph_rows); phs.to_csv(REP / "wc1_p3_phase_spread.tsv", sep="\t", index=False, float_format="%.4f")
    L = ["# well_clock1 P2/P3 補充", "", "## (a) Q_A onset 邊界檢驗（BTC 1-min，H = 24h）", "",
         "variant first = P2 的 run 首根；rand = run 內隨機 bar；pseudo = 中等 |r_fwd|（train 0.50–0.70 分位帶）run 首根；lead 240 = X 取 onset − 240 min。", "",
         md(res[res.quantity == "Q_A"][["q", "fold", "variant", "lead", "n_tr", "n_va_used", "mi", "auc", "null95"]].reset_index(drop=True)), "",
         "## (b) P3b — Q_B（去 vol、vol-matched）於 T1 vol 時鐘 epoch 樣本", "", md(res[res.quantity.str.startswith("P3b")][["q", "fold", "n_tr", "n_va_used", "mi", "auc", "null95"]].reset_index(drop=True)), "",
         "## (c) P3 T0 日內換倉相位離散（wall 變體，U9，valid 聯集）", "", md(phs), "", f"T0 相位極差 = {phs.sharpe_mf.max() - phs.sharpe_mf.min():.3f}（對照 P3 T4 隨機時鐘 mean +0.29 / p95 +0.48 vs T0@00 UTC）", "", f"耗時 {time.time() - t0:.0f}s"]
    (REP / "wc1_p2_supp.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__": main()
