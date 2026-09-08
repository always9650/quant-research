"""well_clock1 P0 — audit: 1-min↔4h alignment, funding alignment, v5 cache PIT/columns, event base rates, clock calibration."""
from __future__ import annotations
import numpy as np, pandas as pd, time
from wc1_common import *                                                                  # noqa: F401,F403
from wc1_common import (UNIVERSE9, load_1min, price_fn, load_segments, seg_fold_masks, funding_sum, load_v5, is_vol_col,
                        time_folds, REP, OUTD, H4, H24, DEV_END_MIN, md)

def main():
    t0 = time.time(); lines = ["# well_clock1 P0 — 審計報告", "", f"dev ≤ {DEV_END_MIN}；零 frozen 讀取。", ""]
    seg = load_segments(); lines += [f"W1 dev 段數 {len(seg)}（{seg.sym.nunique()} 幣，ts {seg.ts.min()} → {seg.ts.max()}）", ""]
    # 1. alignment
    rows = []
    from tools.well_gen.wg9_common import load_ohlc
    for s in UNIVERSE9:
        P = price_fn(s); _, st = load_1min(s); g = seg[seg.sym == s]
        c4 = load_ohlc(s)["C"].reindex(g.ts).to_numpy(); c1 = P(g.dec_time)
        ok = np.isfinite(c1) & np.isfinite(c4); rel = np.abs(c1[ok] - c4[ok]) / c4[ok]
        rows.append(dict(sym=s, n_seg=len(g), eq_1e9=float((rel < 1e-9).mean()), eq_1e6=float((rel < 1e-6).mean()), max_rel=float(rel.max()),
                         n_missing_min=st["n_missing"], longest_gap_min=st["longest_gap_min"], grid_start=st["start"][:10]))
    al = pd.DataFrame(rows); al.to_csv(REP / "wc1_p0_alignment.tsv", sep="\t", index=False)
    lines += ["## 1. 1-min ↔ 4h Close 對齊（4h Close(ts) vs P(ts+4h)）", "", md(al), ""]
    # 2. funding
    fr = []
    for s in UNIVERSE9:
        g = seg[seg.sym == s]; f2 = funding_sum(s, g.dec_time, g.dec_time + H24); d = np.abs(f2 - g.fund_sum.to_numpy())
        fr.append(dict(sym=s, eq=float((d < 1e-12).mean()), max_abs_diff=float(d.max())))
    fr = pd.DataFrame(fr); lines += ["## 2. funding 事件重算 vs 段表 fund_sum", "", md(fr), ""]
    # 3. v5
    arr, names, ts, keep = load_v5(); feats = names[5:]; vol = [c for c in feats if is_vol_col(c)]
    sub = np.asarray(arr[keep[-50000:], 5:]); nan_tail = int(np.isnan(sub).sum())
    # PIT spot check: MS_Return_5 = log return over 5 bars of Close (percentile-rank normalised in v5 → check monotone relation only)
    close = np.asarray(arr[keep[-50000:], 4]); r5 = np.log(close[5:] / close[:-5]); ms5 = sub[5:, feats.index("MS_Return_5")]
    from scipy.stats import spearmanr; rho_pit = spearmanr(r5, ms5).correlation
    r5_fwd = np.log(close[10:] / close[5:-5]); rho_fwd = spearmanr(r5_fwd, ms5[:-5]).correlation
    lines += ["## 3. v5 cache", "", f"- rows {len(ts)}、dev rows {len(keep)}（{ts[keep[0]]} → {ts[keep[-1]]}）；特徵欄 {len(feats)}；尾端 50k 列 NaN 數 {nan_tail}",
              f"- PIT 抽查 MS_Return_5：與同步 5-bar log return Spearman {rho_pit:+.3f}；與**未來** 5-bar return {rho_fwd:+.3f}（應 ≈ 0）",
              f"- vol 家族欄（去 vol 讀法移除，{len(vol)} 欄）：{', '.join(vol)}", f"- 保留欄 {len(feats) - len(vol)}（含 ATRNormReturn_* 有號動量，不視為 vol）", ""]
    # 4. event base rates (BTC 1-min, per fold, H × q)
    closeall = np.asarray(arr[keep, 4]); tsd = ts[keep]; lr = np.log(closeall); ev_rows = []
    folds = time_folds(tsd)
    for Hh in (24, 168):
        Hm = Hh * 60; rf = np.full(len(lr), np.nan); rf[:-Hm] = lr[Hm:] - lr[:-Hm]; a = np.abs(rf)
        for q in (0.90, 0.95):
            for k, (tr, va, cut, end) in enumerate(folds):
                thr = np.nanquantile(a[tr], q)
                for nm, m in (("train", tr), ("valid", va)):
                    e = (a >= thr) & m & np.isfinite(rf); idx = np.where(e)[0]
                    on = []; last = -10**9
                    for i in idx:
                        if i - last >= Hm: on.append(i); last = i
                    ev_rows.append(dict(H=Hh, q=q, fold=k, split=nm, thr=float(thr), n_event_bars=int(e.sum()), n_onsets=len(on)))
    ev = pd.DataFrame(ev_rows); ev.to_csv(REP / "wc1_p0_events.tsv", sep="\t", index=False)
    lines += ["## 4. 事件基率（BTC 1-min，onset 去重 ≥ H）", "", md(ev.pivot_table(index=["H", "q", "fold"], columns="split", values="n_onsets")), "",
              "floor：valid onsets ≥ 150 才作主讀數，否則觀察格。", ""]
    # 5. clock calibration on BTC (T1 vol, T2 dollar, T3 cusum) per fold-train → valid mean spacing
    full, _ = load_1min("BTCUSDT", cols=("Close", "Volume")); c = full.Close.to_numpy(); v = full.Volume.to_numpy(); idx = full.index
    r = np.diff(np.log(c), prepend=np.log(c[0])); r2 = r * r; dv = c * v; folds = time_folds(idx); cl = []
    from wc1_p3_clock import epochs_cum, epochs_cusum, calibrate_theta
    for k, (tr, va, cut, end) in enumerate(folds):
        for name, series, fn in (("T1_vol", r2, epochs_cum), ("T2_dollar", dv, epochs_cum), ("T3_cusum", r, epochs_cusum)):
            th = calibrate_theta(fn, series, tr, target=240); ep = fn(series, th); ev_ = ep[(ep >= np.where(va)[0].min()) & (ep <= np.where(va)[0].max())]
            cl.append(dict(clock=name, fold=k, theta=th, train_spacing=float(np.diff(fn(series, th)[np.isin(fn(series, th), np.where(tr)[0])]).mean()) if len(ep) > 2 else np.nan,
                           valid_spacing_min=float(np.diff(ev_).mean()) if len(ev_) > 2 else np.nan, n_valid_epochs=len(ev_)))
    cl = pd.DataFrame(cl); cl.to_csv(REP / "wc1_p0_clocks.tsv", sep="\t", index=False)
    lines += ["## 5. 時鐘校準（BTC；θ 於 fold-train 使平均間距 240 min）", "", md(cl), ""]
    verdict = ["## 判定", "",
               f"- 對齊：eq_1e6 最低 {al.eq_1e6.min():.4f}（門檻 0.99 {'PASS' if al.eq_1e6.min() >= 0.99 else 'FAIL'}）",
               f"- funding：eq 最低 {fr["eq"].min():.4f}（{'PASS' if fr["eq"].min() >= 0.99 else 'FAIL'}）",
               f"- v5：尾端 NaN {nan_tail}、未來相關 {rho_fwd:+.3f}（{'PASS' if nan_tail == 0 and abs(rho_fwd) < 0.05 else 'CHECK'}）",
               f"- 時鐘：valid 間距在 240 ± 25 % 內的格數 {int(((cl.valid_spacing_min > 180) & (cl.valid_spacing_min < 300)).sum())}/{len(cl)}",
               f"", f"耗時 {time.time() - t0:.0f}s"]
    (REP / "wc1_p0_audit.md").write_text("\n".join(lines + [""] + verdict) + "\n"); print("\n".join(verdict))

if __name__ == "__main__": main()
