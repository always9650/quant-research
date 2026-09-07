"""well_gen9 Phase 0 — path / label PIT audit (dev-only, zero fit).
Checks: (1) U9 4h OHLC coverage, gaps > 8h, segment→bar mapping; (2) segment accounting identity (seg_fwd recomputed
from the same Close series); (3) σ_d and label base rates (overall / year / symbol), first-touch bar histogram;
(4) High/Low vs Close-only barrier; (5) look-ahead guards: prev_hit == previous segment's own sl_hit (same sign),
backward path feats correlate less with the label than their one-segment-ahead (future) copy; (6) fold sizes.
Writes autoresearch/well_gen9/reports/p0/{audit.json, base_rates.tsv, folds.tsv}.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg9_common import *                                                      # noqa

def run(a):
    t0 = time.time(); log = lambda s: print(s, flush=True)
    P = load_daily(); seg = load_segments_path(); out = OUTD / "reports" / "p0"; out.mkdir(parents=True, exist_ok=True)
    au = {}
    # (1) coverage / gaps / mapping
    cov = []
    for s in UNIVERSE9:
        px = load_ohlc(s); dev = px[px.index <= SEG_DEV_END]; dt = dev.index.to_series().diff().dt.total_seconds().div(3600)
        g = seg[seg.sym == s]; pos = set(px.index)
        cov.append(dict(sym=s, bars_dev=len(dev), first=str(dev.index.min().date()), gaps_gt8h=int((dt > 8).sum()), max_gap_h=float(dt.max()),
                        n_seg=len(g), seg_in_bars=float(g.ts.isin(pos).mean()), hlc_ok=float(((px.H >= px.C) & (px.L <= px.C) & (px.H >= px.O) & (px.L <= px.O)).mean()),
                        **{f"def_{lab}": float(np.isfinite(g[lab]).mean()) for lab in LABELS}, def_path=float(np.isfinite(g[PATH_FEATS]).all(1).mean())))
    cov = pd.DataFrame(cov); cov.to_csv(out / "coverage.tsv", sep="\t", index=False); log(cov.to_string())
    # (2) accounting identity
    mx = 0.0
    for s, g in seg.groupby("sym"):
        px = load_ohlc(s); C = px.C; idx = {t: i for i, t in enumerate(px.index)}
        ii = np.array([idx[t] for t in g.ts]); ok = ii + H_BARS < len(C)
        mx = max(mx, float(np.nanmax(np.abs(C.to_numpy()[ii[ok] + H_BARS] / C.to_numpy()[ii[ok]] - 1.0 - g.seg_fwd.to_numpy()[ok]))))
    au["seg_fwd_max_abs_diff"] = mx; log(f"seg_fwd identity max|diff| = {mx:.2e}")
    # (3) σ_d, base rates
    d = seg[(seg.sig1 != 0)]
    au["sigma_d_q"] = {q: float(d.sigma_d.quantile(q)) for q in (.05, .25, .5, .75, .95)}
    au["sigma_d_x_k1.5_pct_q"] = {q: float((1.5 * d.sigma_d).quantile(q) * 100) for q in (.05, .5, .95)}
    br = []
    for lab in LABELS:
        v = d[lab]; fin = np.isfinite(v)
        row = dict(label=lab, n=int(fin.sum()), rate=float(v[fin].mean()), **{f"y{y}": float(v[fin & (d.ts.dt.year == y)].mean()) for y in sorted(d.ts.dt.year.unique())})
        row.update({f"s_{s}": float(v[fin & (d.sym == s)].mean()) for s in UNIVERSE9}); br.append(row)
    br = pd.DataFrame(br); br.to_csv(out / "base_rates.tsv", sep="\t", index=False); log(br.to_string())
    hb = d["hit_bar_1.5_24"]; au["hit_bar_hist_1.5_24"] = {int(k): int(v) for k, v in hb[np.isfinite(hb)].value_counts().sort_index().items()}
    # (4) High/Low vs Close-only barrier, and hit rate vs realised segment sign
    close_hit = []
    for s, g in seg[seg.sig1 != 0].groupby("sym"):
        px = load_ohlc(s); C = px.C.to_numpy(); idx = {t: i for i, t in enumerate(px.index)}
        for t, sg, sd, gi in zip(g.ts, g.sig1, g.sigma_d, g.index):
            i = idx[t]
            if i + H_BARS >= len(C) or not np.isfinite(seg.at[gi, PRIMARY]): close_hit.append(np.nan); continue
            path = C[i + 1:i + H_BARS + 1] / C[i] - 1.0; adv = (-path.min()) if sg > 0 else path.max()
            close_hit.append(float(adv >= 1.5 * sd))
    ch = pd.Series(close_hit, index=seg[seg.sig1 != 0].index); hl = seg.loc[ch.index, PRIMARY]
    fin = np.isfinite(ch) & np.isfinite(hl)
    au["barrier_close_only_rate"] = float(ch[fin].mean()); au["barrier_hl_rate"] = float(hl[fin].mean()); au["hl_but_not_close"] = float(((hl == 1) & (ch == 0))[fin].mean())
    gross = (d.sig1 * d.seg_fwd); fin = np.isfinite(d[PRIMARY])
    au["hit_rate_given_gross_neg"] = float(d[PRIMARY][fin & (gross < 0)].mean()); au["hit_rate_given_gross_pos"] = float(d[PRIMARY][fin & (gross >= 0)].mean())
    au["mean_net_mf_bps_hit"] = float(d.net_mf[fin & (d[PRIMARY] == 1)].mean() * 1e4); au["mean_net_mf_bps_nohit"] = float(d.net_mf[fin & (d[PRIMARY] == 0)].mean() * 1e4)
    cc = d[[PRIMARY, "mae24", "mfe24", "vol_size", "mom_strength", "flip_age", "net_mf"] + PATH_FEATS].copy(); cc["abs_fwd_sd"] = (d.seg_fwd.abs() / d.sigma_d); cc["sig_fwd_sd"] = gross / d.sigma_d
    au["corr_spearman"] = cc.corr(method="spearman").round(3).loc[[PRIMARY, "mae24"], ["vol_size", "mom_strength", "abs_fwd_sd", "sig_fwd_sd", "net_mf", "mae_p24", "mae_p72", "hl_ratio", "prev_hit", "weekend"]].to_dict()
    # (5) look-ahead guards
    e = seg[seg.sig1 != 0].sort_values(["sym", "ts"]).copy()
    nxt = e.groupby("sym")[["mae_p24", "hl_ratio"]].shift(-1)           # next segment's backward feats = this segment's forward window
    same = e.groupby("sym").sig1.shift(-1) == e.sig1
    m = np.isfinite(e.mae24) & np.isfinite(nxt.mae_p24) & same
    au["lookahead_guard"] = dict(corr_mae24_vs_backward_mae_p24=float(e.mae24[m].corr(e.mae_p24[m], method="spearman")),
                                 corr_mae24_vs_next_seg_mae_p24_future_copy=float(e.mae24[m].corr(nxt.mae_p24[m], method="spearman")),
                                 n=int(m.sum()))
    prev_lab = e.groupby("sym")[PRIMARY].shift(1); same_prev = e.groupby("sym").sig1.shift(1) == e.sig1
    mm = np.isfinite(prev_lab) & np.isfinite(e.prev_hit) & same_prev
    au["prev_hit_equals_prev_segment_label"] = float((prev_lab[mm] == e.prev_hit[mm]).mean()); au["prev_hit_n"] = int(mm.sum())
    # (6) folds
    folds = seg_folds_h(P, seg); fr = []
    for k, (tr, va, cut, end) in enumerate(folds):
        row = dict(fold=k, cut=str(cut.date()), end=str(end.date()), n_tr=len(tr), n_va=len(va))
        for lab in LABELS: row[f"tr_{lab}"] = int(np.isfinite(seg[lab].to_numpy()[tr]).sum()); row[f"va_{lab}"] = int(np.isfinite(seg[lab].to_numpy()[va]).sum())
        row["va_path_ok"] = int(np.isfinite(seg[PATH_FEATS].to_numpy()[va]).all(1).sum()); fr.append(row)
    fr = pd.DataFrame(fr); fr.to_csv(out / "folds.tsv", sep="\t", index=False); log(fr.to_string())
    au["n_seg_total"] = int(len(seg)); au["n_seg_sig"] = int((seg.sig1 != 0).sum()); au["minutes"] = (time.time() - t0) / 60
    json.dump(au, open(out / "audit.json", "w"), indent=1, default=str); log(json.dumps(au, indent=1, default=str))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); run(ap.parse_args())
