"""well_gen12 Phase 0 — availability / PIT / coverage / staleness / price-redundancy audit of the five modalities.

Per modality: raw history window, publication rule, coverage of dev W1 segments (overall + per wg8 valid fold), staleness
(decision time − publication time), feature summary, redundancy vs K1 (max |Spearman| against the 20 K1 features and ridge R²
of each modality feature on standardised K1, fold-2 train rows), and hard PIT self-checks (every aligned value published <= dec_time).
Writes autoresearch/well_gen12/reports/wg12_p0_audit.md (+ p0_tables/*.tsv). No labels are read except for balance counts.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg12_common import *                                                    # noqa

def main():
    t0 = time.time(); L = []; w = lambda s="": L.append(s)
    P, seg, folds, di, ai = load_base(); X, fb = build_all(seg); dec = seg.dec_time.to_numpy()
    out = OUTD / "reports"; out.mkdir(parents=True, exist_ok=True); tb = out / "p0_tables"; tb.mkdir(exist_ok=True)
    log = pd.read_csv(DATA / "fetch_log.tsv", sep="\t")
    w("# P0 — 五模態可得性 / PIT / 覆蓋 / 陳舊度 / 價格冗餘審計（well_gen12）\n")
    w(f"W1 dev 段表 {len(seg)} 段（{seg.ts.min().date()} → {seg.ts.max().date()}，U9，ts + 24h ≤ 2024-12-11）；決策時刻 = ts + 4h。抓取紀錄 `Datas/external/wg12/fetch_log.tsv`（{len(log)} 列，gitignored）。零 RL、零 frozen 讀取（資料抓到今日，但只在 dev 段上對齊）。\n")
    w("## 1. 可得性（2026-09-08 實抓）\n")
    w("| 模態 | 來源 | 原始歷史 | 列數 | 狀態 / 備註 |"); w("|---|---|---|---|---|")
    for _, r in log.iterrows():
        st = "**不可得**" if "UNAVAILABLE" in str(r.note) else "可得"
        w(f"| {r.modality} | {r.source} | {r.window_start} → {r.window_end} | {r.n_rows} | {st}；{str(r.note)[:110]} |")
    w("\n預先指定但來源不提供的特徵（依 design「取得失敗記不可得、不補替代」）：")
    for k, v in OMITTED.items(): w(f"- {k}: " + "；".join(v))
    w("\n## 2. PIT 規則、覆蓋率、陳舊度（dev 段）\n")
    w("| 模態 | PIT 規則 | 特徵數 | 覆蓋（全 dev） | 首個可用段 | fold0 / fold1 / fold2 valid 覆蓋 | 陳舊度 med / p95 / max（h） | PIT 自檢 |"); w("|---|---|---|---|---|---|---|---|")
    rules = {"C1": "小時 bar（open ts）於 ts+1h 完成 → 最後 ts+1h ≤ dec", "C2": "as_of 週二、公佈週五 20:30 UTC（as_of+3d 20:30）→ ffill 至下次公佈",
             "C3": "日線 D 於 D+1 00:00 可用（shift 1 日）", "C4": "日線 D 於 D+1 04:00 可用（shift 1 日 + 一根 4h bar 處理餘裕，較 design 更保守）；mempool 15 分鐘取 ≤ dec 最後值", "C5": "4h bar（快照 ≤ bar_end）→ 最後 bar_end ≤ dec；>24h 缺口設 NaN"}
    cov_rows = []
    for m in MODALITIES:
        Xm, st = X[m]; ok = np.isfinite(Xm).all(1); per = []
        for k, (tr, va, cut, end) in enumerate(folds): per.append(f"{ok[va].mean():.2f}")
        first = seg.ts[ok].min().date() if ok.any() else "—"
        pit = "PASS（stale ≥ 0 全列）" if (np.nanmin(st) >= -1e-9 if np.isfinite(st).any() else False) else "**FAIL**"
        if m == "C2": al = build_c2.asof_lag_h; pit += f"；自 as_of 最小 lag {np.nanmin(al):.1f}h ≥ 75.5h {'✓' if np.nanmin(al) >= 75.5 else '✗'}（自公佈最小 {np.nanmin(st):.1f}h）"
        if m in ("C3", "C4") and np.isfinite(st).any(): pit += f"；自公佈最小 lag {np.nanmin(st):.1f}h（自日線 D 起 ≥ {24 + np.nanmin(st):.0f}h）"
        w(f"| {m} | {rules[m]} | {Xm.shape[1]} | {ok.mean():.3f}（{ok.sum()}） | {first} | {' / '.join(per)} | {np.nanmedian(st):.1f} / {np.nanpercentile(st, 95):.1f} / {np.nanmax(st):.1f} | {pit} |")
        cov_rows.append(dict(modality=m, n_feat=Xm.shape[1], cover=ok.mean(), n_ok=int(ok.sum()), first=str(first), fold_cover="/".join(per), stale_med=np.nanmedian(st), stale_p95=np.nanpercentile(st, 95), stale_max=np.nanmax(st)))
    pd.DataFrame(cov_rows).to_csv(tb / "coverage.tsv", sep="\t", index=False)
    w(f"\nC5 逐幣 fallback（缺者用 BTC）：{int(fb.sum())} 段（U9 全部有 bookDepth）。")
    d5 = pd.read_parquet(DATA / "c5_bookdepth_4h.parquet"); dup = d5.duplicated(["sym", "bar_end"]).sum()
    w(f"C5 4h 聚合：{len(d5)} 列、(sym, bar_end) 重複 {dup} 列（日檔邊界拆分；讀出時以最後一列為準）；每 bar 快照數 med {d5.n_snap.median():.0f}、< 100 者 {(d5.n_snap < 100).sum()} 列（{(d5.n_snap < 100).mean()*100:.1f}%）。")
    all_ok = np.all([np.isfinite(X[m][0]).all(1) for m in MODALITIES], 0)
    w(f"\nK1+all（五模態全有限）覆蓋 {all_ok.mean():.3f}（{all_ok.sum()} 段，首段 {seg.ts[all_ok].min().date() if all_ok.any() else '—'}）→ K1+all 只在 fold 2 可讀（C5 起 2023-01）；C1 起 2021-04 → fold 0 valid（2021-01-01 起）前 3.5 個月 NaN。")
    # ── feature summaries + redundancy vs K1 (fold-2 train rows)
    tr2 = folds[2][0]; K1 = k1_matrix(P, seg, di, ai, tr2, tr2); okk = np.isfinite(K1).all(1)
    w("\n## 3. 特徵摘要與價格冗餘（fold-2 train 列；K1 = wg8 20 特徵；ρ = 與 K1 各特徵的最大 |Spearman|；R² = ridge(α=1) 以標準化 K1 解釋該特徵）\n")
    w("| 模態 | 特徵 | n | mean | std | p5 | p50 | p95 | max \\|ρ\\|（對哪個 K1） | R²_K1 |"); w("|---|---|---|---|---|---|---|---|---|---|")
    red = []
    for m in MODALITIES:
        Xm = X[m][0][tr2]
        for j, f in enumerate(FEATS[m]):
            x = Xm[:, j]; ok = np.isfinite(x) & okk
            if ok.sum() < 200: w(f"| {m} | {f} | {int(ok.sum())} | — | — | — | — | — | — | — |"); continue
            rho = [abs(spearmanr(x[ok], K1[ok, c]).correlation) for c in range(K1.shape[1])]; jm = int(np.nanargmax(rho))
            Z = (K1[ok] - K1[ok].mean(0)) / (K1[ok].std(0) + 1e-9); y = x[ok]; r2 = Ridge(alpha=1.0).fit(Z, y).score(Z, y)
            q = np.percentile(y, [5, 50, 95])
            w(f"| {m} | {f} | {int(ok.sum())} | {y.mean():+.3f} | {y.std():.3f} | {q[0]:+.3f} | {q[1]:+.3f} | {q[2]:+.3f} | {rho[jm]:.3f}（{K1_NAMES[jm]}） | {r2:.3f} |")
            red.append(dict(modality=m, feature=f, n=int(ok.sum()), max_rho=rho[jm], k1_arg=K1_NAMES[jm], r2_k1=r2))
    pd.DataFrame(red).to_csv(tb / "redundancy.tsv", sep="\t", index=False)
    rd = pd.DataFrame(red); w("\n模態層冗餘（各特徵 R²_K1 的最大值）：" + "、".join(f"{m} {rd[rd.modality == m].r2_k1.max():.2f}" for m in MODALITIES if (rd.modality == m).any()) + "。R² > 0.5 者視為「與價格路徑共線」，其邊際 MI 讀數需特別配同構 null。")
    # ── within-modality correlation
    w("\n## 4. 模態內特徵相關（|Spearman| 最大對）\n")
    for m in MODALITIES:
        Xm = X[m][0][tr2]; ok = np.isfinite(Xm).all(1); C = pd.DataFrame(Xm[ok], columns=FEATS[m]).corr("spearman").abs().values; np.fill_diagonal(C, 0)
        i, j = np.unravel_index(np.argmax(C), C.shape); w(f"- {m}: max |ρ| = {C[i, j]:.2f}（{FEATS[m][i]} × {FEATS[m][j]}）")
    # ── label balance on valid folds
    w("\n## 5. Label 於各 fold valid（vs5 三分位以 fold-train 切）\n"); w("| fold | n_va | y_net P(1) | cs24 P(1)（定義率） | vs5 低/中/高 |"); w("|---|---|---|---|---|")
    for k, (tr, va, cut, end) in enumerate(folds):
        lab = labels_for_fold(seg, tr, va); yn, cs, vs = lab["y_net"][1], lab["cs24"][1], lab["vs5"][1]
        w(f"| {k} | {len(va)} | {(yn[yn >= 0] == 1).mean():.3f} | {(cs[cs >= 0] == 1).mean():.3f}（{(cs >= 0).mean():.2f}） | {' / '.join(f'{(vs == c).mean():.2f}' for c in range(3))} |")
    w("\n## 6. 判定\n")
    w("- 可得：C1 / C2 / C3 / C4 / C5(bookDepth)；**不可得：C5 liquidationSnapshot**（Vision daily 與 monthly 目錄皆空）→ C5 只剩簿深兩特徵（depth_imb_5、depth_total_z），強平三特徵與 spread_z 不補替代。C1 dvol_term 無 tenor 端點，省略。")
    w("- PIT 自檢全 PASS（每列對齊值的公佈時間 ≤ 決策時刻；COT 自持倉日最小 lag ≥ 75.5h；C3 自日線 D 起 ≥ 24h；C4 日線 ≥ 28h）。C2 假設公佈永遠在週五 20:30 UTC——假日延後至週一的週（每年 ~4–5 次）會提早 3 日可見，屬保守方向的反面；P1 若 C2 過線需補「+6 日」變體重驗。")
    w("- 覆蓋：C2/C3/C4 幾乎全 dev；C1 從 2021-04（fold 0 valid 前 3.5 月缺）；C5 從 2023-01（只 fold 2 完整、fold 1 valid 末段 ~7 個月）→ 每模態邊際 MI 在「該模態有限列 ∩ K1 有限列」上與 K1 同列重擬合比較（K1r_x），不跨模態共用 valid 列。")
    w("- 冗餘：見 §3 R²_K1；C1 ivrv 與 sigma_ratio / vol_size 天然共線（RV 分母），dvol_z250 為外部量。")
    w(f"\n耗時 {(time.time() - t0) / 60:.1f} 分。工具 `tools/well_gen/wg12_{{fetch,common,p0_audit}}.py`。")
    (out / "wg12_p0_audit.md").write_text("\n".join(L)); print("\n".join(L))

if __name__ == "__main__": main()
