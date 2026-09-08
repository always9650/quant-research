"""well_clock1 P2 supplement 2 — Q_A mechanism: one-sided pseudo-onsets (runs above the train q=0.50 / 0.70 quantile, same first-bar rule),
lead decay {1, 15, 60, 240}, and the pre-onset path signature (mean signed return over the last 1/5/30/240 min × event direction)."""
from __future__ import annotations
import time
import numpy as np, pandas as pd
from wc1_common import load_v5, time_folds, REP, md
from wc1_p2_oracle import onsets_from, read

def main(n_null=10, seed=2):
    t0 = time.time(); rng = np.random.default_rng(seed)
    arr, names, ts_all, keep = load_v5(); ts = ts_all[keep]; close = np.asarray(arr[keep, 4]); lc = np.log(close); n = len(lc)
    def X_at(rows):
        rows = np.asarray(rows); order = np.argsort(rows); out = np.asarray(arr[keep[rows[order]], 5:]); inv = np.empty_like(order); inv[order] = np.arange(len(order)); return out[inv]
    Hm = 1440; rf = np.full(n, np.nan); rf[:-Hm] = lc[Hm:] - lc[:-Hm]; a = np.abs(rf); fin = np.isfinite(rf); rows = []; path = []
    for q in (0.50, 0.70, 0.90):
        for k, (tr, va, cut, end) in enumerate(time_folds(ts)):
            thr = np.nanquantile(a[tr & fin], q); S = {}
            for nm, m in (("tr", tr), ("va", va)):
                S[nm] = onsets_from((a >= thr) & m & fin & (np.arange(n) >= 480), Hm)
            e_tr, e_va = S["tr"], S["va"]
            if len(e_tr) < 60 or len(e_va) < 20: continue
            ytr = (rf[e_tr] > 0).astype(int); yva = (rf[e_va] > 0).astype(int)
            for lead in (1, 15, 60, 240):
                r = read(X_at(e_tr - (lead - 1)), ytr, X_at(e_va - (lead - 1)), yva, n_null, rng)
                rows.append(dict(q=q, fold=k, lead=lead, n_tr=len(e_tr), n_va=len(e_va), **r))
            # pre-onset signed path: mean over valid onsets of sign(r_fwd) × (lc[t] − lc[t−w]) in bps
            for w in (1, 5, 30, 240, 1440):
                s = np.sign(rf[e_va]) * (lc[e_va] - lc[e_va - w]) * 1e4
                path.append(dict(q=q, fold=k, window_min=w, mean_bps=float(s.mean()), se_bps=float(s.std() / np.sqrt(len(s))), frac_neg=float((s < 0).mean())))
            print(f"q{q} fold{k} {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows); res.to_csv(REP / "wc1_p2_supp2.tsv", sep="\t", index=False, float_format="%.4f")
    pth = pd.DataFrame(path); pth.to_csv(REP / "wc1_p2_supp2_path.tsv", sep="\t", index=False, float_format="%.4f")
    piv = res.pivot_table(index=["q", "fold", "n_va"], columns="lead", values="auc").reset_index()
    piv2 = res.pivot_table(index=["q", "fold"], columns="lead", values="mi").reset_index()
    ppv = pth.pivot_table(index=["q", "fold"], columns="window_min", values="mean_bps").reset_index()
    L = ["# well_clock1 P2 補充 2 — Q_A 機制（單邊 pseudo-onset × lead 衰減 × onset 前路徑）", "",
         "onset 規則與 P2 相同（|r_fwd,24h| ≥ train q 分位的 run 首根、去重 ≥ 24h），q = 0.50 / 0.70 為單邊低門檻對照；X 取 onset − (lead − 1) 列。", "",
         "## AUC（欄 = lead 分鐘）", "", md(piv), "", "## mi_lb", "", md(piv2), "",
         "## onset 前有號路徑：mean of sign(r_fwd) × (lc[t] − lc[t − w])，bps（負 = 進入 onset 前逆向移動）", "", md(ppv), "", f"耗時 {time.time() - t0:.0f}s"]
    (REP / "wc1_p2_supp2.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__": main()
