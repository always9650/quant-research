"""well_gen7 Phase 0 — data + scheduled-flag PIT audit → autoresearch/well_gen7/reports/wg7_p0_audit.md"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg7_common import *                                                     # noqa
import pretrain as PT
from probe_three_arm import wf_folds
from probe_ssl import corpus_index, day_ends

REP = OUTD / "reports" / "wg7_p0_audit.md"; L = []
def w(s=""): L.append(s); print(s)

def main():
    P = load_daily(); days = P["days"]; dev = days <= DEV_END; nd = int(dev.sum()); cal = P["cal"]
    w("# P0 — 資料與排程旗標 PIT 審計（well_gen7）\n")
    w(f"日線 panel `panel_7d_s1`：days={len(days)}（{days[0].date()} → {days[-1].date()}），dev rows（≤ {DEV_END.date()}）= {nd}；post-dev rows 不讀。")
    w("W1 段表：`wf1_run.build_segments_full` 截 ts + 24h ≤ 2024-12-11（σ* 只用 dev 中位）。\n")
    # 1. calendars
    w("## 1. 排程旗標 PIT 審計（全部為事前公佈日曆）\n")
    w("| 旗標 | 來源 | 原始 n | dev 內 n | 首 / 末 | 週末數 | > dev 剔除 | 事前可知性 |")
    w("|---|---|---|---|---|---|---|---|")
    src = {"fomc": "Datas/FOMC_events.csv（scheduled）", "cpi": "BLS archive 檔名 dates_cpi_bls.txt", "nfp": "BLS archive dates_nfp_bls.txt",
           "speech": "Fed Board 演講存檔 dates_fed_board_speeches.txt", "powell": "同上（Powell 子集）", "expiry": "每月最後週五（確定性）"}
    pit = {"fomc": "會期於前一年公佈", "cpi": "BLS 年度發布日程前一年公佈", "nfp": "同 BLS", "speech": "Fed 官網通常提前數日公告（弱 PIT，作對照）",
           "powell": "同上", "expiry": "日曆確定性"}
    for k, v in cal.items():
        wk = sum(d.weekday() >= 5 for d in v); w(f"| {k} | {src[k]} | {P['cal_raw_counts'][k]} | {len(v)} | {v[0].date()} / {v[-1].date()} | {wk} | {P['cal_raw_counts'][k]-len(v)} | {pit[k]} |")
    w("\n判讀：FOMC / CPI / NFP / expiry 週末數 0 通過；Fed 演講 12 日落週末（週六研討會，存檔屬實、非解析錯誤）——演講旗標本就是弱 PIT 對照臂，保留並記錄。FOMC 2024-12-18 起與 2025 會期剔除（> dev），unscheduled 會議 2 場不列。")
    w("CPI surprise（actual − consensus）：本環境無 PIT consensus 存檔（ForexFactory 歷史 JSON / Trading Economics 需付費 key），**不使用**，A+ 只含日曆旗標——依預登記記錄。\n")
    # flags matrix
    F = P["flags"][dev]
    w("## 2. 旗標特徵矩陣（dev 列）\n"); w("| feature | mean | n_rows>0 |"); w("|---|---|---|")
    for i, nm in enumerate(FLAG_NAMES): w(f"| {nm} | {F[:, i].mean():.3f} | {int((F[:, i] > 0).sum())} |")
    fin = P["fomc_in"][dev]; w(f"\nfomc_window（D−E ∈ {{−1, 0}}）dev 日數 = {int(fin.sum())}（{fin.mean():.3f} of days）→ 分層 in 的資產列 ≈ {int(fin.sum()) * NC}。\n")
    # 2b. flag causality: flag at D only depends on calendar → check no feature uses D+1 info: trivially true; check overlap of stratum with folds
    folds = wf_folds(nd, 3, 5); dev_idx = np.where(dev)[0]
    w("## 3. WF 折界（同 xasset / ssl，K=3 expanding，purge 5）與各折 fomc_window 列數\n")
    w("| fold | train | valid | cut（決策點）| 快取 encoder | valid fomc_in days |"); w("|---|---|---|---|---|---|")
    for k, (tr, va) in enumerate(folds):
        cut = int((days[dev_idx[tr[-1]]] + pd.Timedelta(days=1)).timestamp())
        enc = PT.DAT / f"enc_S1_main_T{PT.T_DEFAULT}_cut{cut}.pt"
        w(f"| {k} | {days[dev_idx[tr[0]]].date()}→{days[dev_idx[tr[-1]]].date()} | {days[dev_idx[va[0]]].date()}→{days[dev_idx[va[-1]]].date()} | {pd.Timestamp(cut, unit='s', tz='UTC')} | {'✓ ' + enc.name if enc.exists() else '✗ 需重訓'} | {int(P['fomc_in'][dev_idx[va]].sum())} |")
    # 4. labels
    w("\n## 4. Label 統計（dev）\n")
    vs = P["vs5"][dev]; w(f"- vs5 = log(RV_fwd5/RV_60)：有效比例 {np.isfinite(vs).mean():.3f}，mean {np.nanmean(vs):+.3f}，sd {np.nanstd(vs):.3f}，p10/p50/p90 {np.nanpercentile(vs,10):+.2f}/{np.nanpercentile(vs,50):+.2f}/{np.nanpercentile(vs,90):+.2f}（負偏 = 5 日 RV 對 60 日 RV 的 Jensen 效應，三分位在 fold-train 內定）")
    for h in ("rev24", "rev72"):
        y = P[h][dev]; w(f"- {h}：有效 {np.isfinite(y).mean():.3f}，P(flip)={np.nanmean(y):.3f}")
    # autocorrelation / persistence of vs5 tercile within asset (why vol clustering is 'known')
    v = P["vs5"]; lag = np.nanmean([np.corrcoef(v[dev][:-5, a][np.isfinite(v[dev][:-5, a]) & np.isfinite(v[dev][5:, a])], v[dev][5:, a][np.isfinite(v[dev][:-5, a]) & np.isfinite(v[dev][5:, a])])[0, 1] for a in range(NC)])
    w(f"- vs5 5 日自相關（跨資產均值）= {lag:+.3f}（非重疊）")
    # 4b. no-lookahead sanity: corr(vs5[D], |ret1[D+k]|) positive for k=1..5, ~0 for k=0 and k=6
    ri = PRICE_FEATS.index("ret1"); w("\n無前視 sanity：corr(vs5[D], |ret1[D+k]|) 應在 k=1..5 為正、k=0/6 近 0 或弱正（vol 聚集）\n")
    w("| sym | k=0 | k=1 | k=5 | k=6 |"); w("|---|---|---|---|---|")
    for s in ("BTCUSDT", "ETHUSDT"):
        a = CRYPTO.index(s); x = np.abs(P["X"][:, a, ri]); vv = P["vs5"][:, a]
        def c(k):
            aa = vv[:len(vv) - k] if k else vv; bb = x[k:] if k else x; m = np.isfinite(aa) & np.isfinite(bb) & dev[:len(aa)]; return np.corrcoef(aa[m], bb[m])[0, 1]
        w(f"| {s} | {c(0):+.3f} | {c(1):+.3f} | {c(5):+.3f} | {c(6):+.3f} |")
    # 4c. rev: cross-check with 4h W1 signal on the segment table
    seg = load_w1_segments(); w(f"\n## 5. W1 段表（dev）\n- 段數 {len(seg)}，{seg.ts.min().date()} → {seg.ts.max().date()}，symbols {seg.sym.nunique()}，funding 覆蓋 {(seg.fund_cnt>0).mean():.3f}")
    daily = seg.assign(net=seg.sig1 * seg.seg_fwd - (seg.sig1 - seg.groupby('sym').sig1.shift(1).fillna(0)).abs() * 2e-4).groupby("day").net.mean()
    w(f"- W1 sign-only maker 日 Sharpe（dev）= {daily.mean()/daily.std()*np.sqrt(365):.3f}（記錄件 1.06 用 dev 截斷序列自 L168 起算的段相位；本井沿用 wf1_run 正典段表（自 L720 起、σ* dev 中位），相位不同致 0.98 vs 1.06，P2 一律以本段表為基準）")
    # rev on daily grid vs on 4h grid: agreement of sign(r7 daily) with seg sig1 at 00:00 rebalances
    s7 = pd.DataFrame(P["sign7"], index=pd.DatetimeIndex(days).tz_localize(None), columns=CRYPTO)
    m = seg[seg.ts.dt.hour == 20].copy(); m["s_daily"] = [s7.at[t.floor("D"), s] if t.floor("D") in s7.index else np.nan for t, s in zip(m.ts, m.sym)]
    ok = m.dropna(subset=["s_daily"]); w(f"- 段相位（bar open 時）分佈：{seg.ts.dt.hour.value_counts().sort_index().to_dict()}；20:00 段（訊號於 00:00 收盤成立）sign(r168h, 4h) vs 日線 sign(r7)（row D）一致率 = {(ok.sig1 == ok.s_daily).mean():.3f}（n={len(ok)}）")
    w("- P2 對映規則：段決策時刻 = ts + 4h；使用最後一個 D+1 00:00 ≤ 決策時刻 的日線列機率（最多 20h 陳舊，PIT 安全）")
    # 6. S arm corpus coverage
    C = PT.load_corpus(); look = corpus_index(C); E = day_ends(C, look, days, PT.T_DEFAULT)
    w(f"\n## 6. S 臂（ssl S1 凍結嵌入）語料覆蓋\n- 語料 cut {C['cut']}；dev 日×資產有 60-bar 視窗的比例 = {(E[dev] >= 0).mean():.3f}")
    w("\n## 7. 紀律\n- 零 RL、零 frozen 讀取；label 視界（vs5=5 日、rev72=3 日）≤ purge 5；旗標全為日曆偏移量；surprise 未用（記錄）。")
    REP.parent.mkdir(parents=True, exist_ok=True); REP.write_text("\n".join(L) + "\n")

if __name__ == "__main__": main()
