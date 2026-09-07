"""well_gen8 Phase 0 — segment label construction + daily-row mapping audit → autoresearch/well_gen8/reports/wg8_p0_audit.md
Checks: (1) y_net accounting == wg7 P2 basket / wf1_run.arm_net accounting segment by segment; (2) fold boundaries + purge vs label
horizon; (3) daily-row mapping is never ahead of the segment decision time; (4) K2 (wg7 OOS probs) coverage per fold; (5) label / strata stats.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg8_common import *                                                     # noqa
from tools.well_gen.wf1_run import arm_net

REP = OUTD / "reports" / "wg8_p0_audit.md"; L = []
def w(s=""): L.append(s); print(s, flush=True)

def main():
    P = load_daily(); days = P["days"]; seg = load_segments(); n = len(seg)
    w("# P0 — 段 label 建構與對映審計（well_gen8）\n")
    w(f"W1 dev 段表（`wf1_run.build_segments_full`，ts + 24h ≤ {SEG_DEV_END.date()}）：段數 {n}，{seg.ts.min().date()} → {seg.ts.max().date()}，symbols {seg.sym.nunique()}，sig1=0 段 {(seg.sig1==0).sum()}，funding 覆蓋 {(seg.fund_cnt>0).mean():.3f}（每段 (ts+4h, ts+28h] 內 8h 事件均值 {seg.fund_cnt.mean():.2f}）。")
    w(f"日線 panel `panel_7d_s1`：dev 列 {int((days<=DEV_END).sum())}（≤ {DEV_END.date()}）。\n")
    # 1. accounting consistency
    w("## 1. Label 會計一致性（逐段）\n")
    mf_daily, _ = basket(seg, seg.sig1.to_numpy().astype(float), MAKER, funding=True)
    chk = seg.groupby("day").net_mf.mean(); d1 = float(np.abs(mf_daily.reindex(chk.index) - chk).max())
    net_wf1, _ = arm_net(seg, use_size=False, use_agree=False, use_keep=False)
    d2 = float(np.abs(net_wf1.to_numpy() - seg.net_maker.to_numpy()).max())
    w("| 檢查 | 值 | 判定 |"); w("|---|---|---|")
    w(f"| y_net 用 net_mf vs wg7 P2 `basket(sig1, MAKER, funding)` 日籃逐日最大差 | {d1:.2e} | {'PASS' if d1 < 1e-12 else 'FAIL'} |")
    w(f"| net_maker vs `wf1_run.arm_net(sig-only)` 逐段最大差 | {d2:.2e} | {'PASS' if d2 < 1e-12 else 'FAIL'} |")
    w(f"| funding 符號慣例 | 多頭付 fund_sum>0（net_mf = net_maker − sig1·fund_sum） | 同 wg7 P2 / wf1_funding_supp |")
    ok = seg.sig1 != 0
    w(f"| y_net 基率 P(y=1) | {seg.y_net[ok].mean():.3f}（n={int(ok.sum())}） | — |")
    w(f"| y_wg2（gross − 翻倉 maker > 0，wg2 keep label）基率 | {seg.y_wg2[ok].mean():.3f} | — |")
    w(f"| y_net ≠ y_wg2 段比例（funding 翻轉符號） | {(seg.y_net[ok] != seg.y_wg2[ok]).mean():.4f} | 三點區隔 #1 之量級 |")
    w(f"| 段 net_mf 分佈 bps：p10 / p50 / p90 | {seg.net_mf[ok].quantile(.1)*1e4:+.0f} / {seg.net_mf[ok].quantile(.5)*1e4:+.0f} / {seg.net_mf[ok].quantile(.9)*1e4:+.0f} | — |")
    w(f"| funding 每段 bps：mean / p10 / p90（sig1 方向） | {(seg.sig1*seg.fund_sum)[ok].mean()*1e4:+.2f} / {(seg.sig1*seg.fund_sum)[ok].quantile(.1)*1e4:+.2f} / {(seg.sig1*seg.fund_sum)[ok].quantile(.9)*1e4:+.2f} | — |")
    # 2. folds
    w("\n## 2. 折界（日線 WF K=3 expanding 同 wg7 cut；段 train = ts+24h ≤ cut − 1 日）\n")
    folds = seg_folds(P, seg); w("| fold | cut | end | n_train | n_valid | max(train ts+24h) | purge 檢查 | y_net train/valid 基率 | y_mag 三分位切點（train，bps） |"); w("|---|---|---|---|---|---|---|---|---|")
    for k, (tr, va, cut, end) in enumerate(folds):
        mx = (seg.ts.iloc[tr] + pd.Timedelta(hours=24)).max(); q = np.nanquantile(seg.mag.to_numpy()[tr], [1/3, 2/3])
        ytr, yva = seg.y_net.to_numpy()[tr], seg.y_net.to_numpy()[va]
        w(f"| {k} | {cut.date()} | {end.date()} | {len(tr)} | {len(va)} | {mx} | {'PASS' if mx <= cut - pd.Timedelta(days=PURGE_DAYS) else 'FAIL'} | {ytr[ytr>=0].mean():.3f} / {yva[yva>=0].mean():.3f} | {q[0]*1e4:+.0f} / {q[1]*1e4:+.0f} |")
    w(f"\n段視界 24h ≤ purge {PURGE_DAYS} 日 → train label 不含 valid 窗資訊；valid 段聯集 = {sum(len(f[1]) for f in folds)} 段（{seg.ts.iloc[folds[0][1]].min().date()} → {seg.ts.iloc[folds[-1][1]].max().date()}）。")
    # 3. mapping
    w("\n## 3. 日線列對映（決策時刻 = ts + 4h；列 D 需 D+1 00:00 ≤ 決策時刻）\n")
    di, ai = map_daily_rows(seg, days); mapped = di >= 0
    Dp1 = pd.DatetimeIndex(days).tz_localize(None)[di[mapped]] + pd.Timedelta(days=1); stale = (seg.dec_time[mapped].to_numpy() - Dp1.to_numpy()) / np.timedelta64(1, "h")
    Xd = daily_feats(P, di, ai); fin = np.isfinite(Xd).all(1)
    w("| 檢查 | 值 | 判定 |"); w("|---|---|---|")
    w(f"| 對映到日線列的段比例 | {mapped.mean():.4f} | — |")
    w(f"| 對映列 14 特徵全有限比例 | {fin.mean():.4f}（未對映/NaN 段在 K1/K2 讀出時 label 設 −1） | — |")
    w(f"| 前視檢查 min(決策時刻 − (D+1 00:00)) 小時 | {stale.min():+.2f} | {'PASS' if stale.min() >= 0 else 'FAIL'} |")
    w(f"| 陳舊度小時 p0 / p50 / max | {stale.min():.1f} / {np.median(stale):.1f} / {stale.max():.1f} | ≤ 24h 即最後已完成日線 |")
    hrs = seg.ts.dt.hour.value_counts().sort_index().to_dict(); w(f"| 段 bar-open 小時分佈 | {hrs} | 決策時刻 = 小時 + 4 |")
    # K2 coverage
    w("\n## 4. K2 二階量（wg7 A 臂 OOS 機率）覆蓋\n")
    pr = wg7_oos_probs(P, log=lambda s: None); ok2 = np.zeros(n, bool); ok2[mapped] = np.isfinite(pr[di[mapped], ai[mapped]]).all(1)
    w("| fold | train 段有 OOS 機率 | valid 段有 OOS 機率 | K2 可讀出 |"); w("|---|---|---|---|")
    for k, (tr, va, cut, end) in enumerate(folds):
        a, b = int(ok2[tr].sum()), int(ok2[va].sum()); w(f"| {k} | {a} / {len(tr)} | {b} / {len(va)} | {'yes' if a >= 200 and b >= 80 else 'no（train 無 OOS 機率）'} |")
    w("\nwg7 機率只在日線 valid 折（2020-12-27 起）為 OOS；fold 0 的 train 窗全在 wg7 fold-0 train 內 → **K2 只在 fold 1、2 可讀出**，比較時 K1 另以同列子集重讀（K1r）以確保 K2 邊際是同母體。")
    # 5. strata & label stats
    w("\n## 5. 分層與 label 統計（valid 聯集）\n")
    va_all = np.concatenate([f[1] for f in folds]); S = seg.iloc[va_all]
    fin_m = fomc_window_mask(pd.DatetimeIndex(S.day), P["cal"])
    w(f"- fomc_window（D−E ∈ {{−1,0}}，段日 = ts.floor('D')）：in 段 {int(fin_m.sum())}（{fin_m.mean():.3f}），y_net 基率 in / out = {S.y_net[fin_m & (S.sig1!=0)].mean():.3f} / {S.y_net[~fin_m & (S.sig1!=0)].mean():.3f}；in 段平均 net_mf {S.net_mf[fin_m].mean()*1e4:+.1f} bps vs out {S.net_mf[~fin_m].mean()*1e4:+.1f} bps")
    for k, (tr, va, cut, end) in enumerate(folds):
        q = np.nanquantile(seg.abs_r168.to_numpy()[tr], [1/3, 2/3]); t = np.digitize(seg.abs_r168.to_numpy()[va], q); yv = seg.y_net.to_numpy()[va]; nm = seg.net_mf.to_numpy()[va]
        w(f"- fold {k} |r_168h| 三分位切點（train）{q[0]:.3f} / {q[1]:.3f}；valid 各層 y_net 基率 " + " / ".join(f"{yv[(t==j)&(yv>=0)].mean():.3f}" for j in range(3)) + "；各層平均 net_mf bps " + " / ".join(f"{nm[t==j].mean()*1e4:+.1f}" for j in range(3)))
    w("\n預測 P-5 前提檢查：低 |r_168h| 層 y_net 基率若最低、平均損益最薄，則棄權訊號 ≈「趨勢弱」。")
    # per-year balance
    yr = S.assign(y=S.y_net).query("y >= 0").groupby(S.ts.dt.year[S.y_net >= 0]).y.agg(["mean", "size"])
    w("\n| 年 | y_net 基率 | n |"); w("|---|---|---|")
    for y, r in yr.iterrows(): w(f"| {y} | {r['mean']:.3f} | {int(r['size'])} |")
    w("\n## 6. 紀律\n- 零 RL、零 frozen 讀取（段 ts+24h ≤ 2024-12-11；日線 ≤ 2024-12-10）；label 視界 24h ≤ purge 1 日；日線列對映永遠取決策時刻前最後已完成列；K2 二階量只用 wg7 valid 折 OOS 機率。")
    REP.parent.mkdir(parents=True, exist_ok=True); REP.write_text("\n".join(L) + "\n")

if __name__ == "__main__": main()
