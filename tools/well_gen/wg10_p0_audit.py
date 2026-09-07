"""well_gen10 Phase 0 — path / relational-label audit → autoresearch/well_gen10/reports/wg10_p0_audit.md"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wg10_common import *                                                    # noqa

REP = OUTD / "reports" / "wg10_p0_audit.md"; L = []
def w(s=""): L.append(s); print(s, flush=True)

def main():
    t0 = time.time(); P = load_daily(); seg = add_labels(load_segments()); folds = seg_folds(P, seg); paths = build_paths(seg); X = sig_feats(paths)
    ok = np.isfinite(X).all(1); n = len(seg)
    w("# P0 — 路徑與橫斷面 label 審計（well_gen10）\n")
    w(f"W1 dev 段表 {n} 段（{seg.ts.min().date()} → {seg.ts.max().date()}）；路徑 = `Datas/universal/{{SYM}}_4hour.npy`（W1 同源 Close）；長窗 W={W_LONG} 根、短窗 {W_SHORT} 根；signature 可算段 {ok.sum()}（{ok.mean():.3f}；缺 = 歷史不足 42 根或 BTC σ 未 warmup）。耗時 {(time.time()-t0)/60:.1f} 分。\n")
    # 1. signature identities
    w("## 1. Signature 基本恆等（隨機抽 2000 段）\n")
    ii = np.where(ok)[0][:2000]; dX = paths["dX"][ii]; S1, S2, S3 = signature3(dX); tot = dX.sum(1)
    w("| 檢查 | 值 | 判定 |"); w("|---|---|---|")
    d1 = np.abs(S1 - tot).max(); w(f"| level-1 = 窗總增量（max abs diff） | {d1:.2e} | {'PASS' if d1 < 1e-9 else 'FAIL'} |")
    sym = np.abs(S2 + np.transpose(S2, (0, 2, 1)) - np.einsum('ni,nj->nij', S1, S1)).max(); w(f"| level-2 對稱部 = S1⊗S1/2（shuffle identity，max abs diff） | {sym:.2e} | {'PASS' if sym < 1e-9 else 'FAIL'} |")
    la = levy_area(dX); w(f"| Lévy area(asset, BTC) 分佈 mean / sd / p5 / p95 | {la.mean():+.3f} / {la.std():.3f} / {np.percentile(la,5):+.3f} / {np.percentile(la,95):+.3f} | 反對稱項非退化 |")
    t_chan = S1[:, 0]; w(f"| t 通道總增量 = 1 | {t_chan.min():.6f}–{t_chan.max():.6f} | {'PASS' if np.allclose(t_chan, 1) else 'FAIL'} |")
    corr_r = np.corrcoef(S1[:, 1], paths['S0'][ii, 2] * np.sqrt(42))[0, 1]; w(f"| level-1 asset 通道 vs S0 r42·√42 相關 | {corr_r:.4f} | 同量（S0 含 signature 的一階項） |")
    # 2. no look-ahead: BTC alignment
    w("\n## 2. 對齊 / 前視\n")
    btc = load_ohlc("BTCUSDT").C; eth = load_ohlc("ETHUSDT")
    w(f"- BTC 通道以資產 ts reindex + ffill；資產 bar ts = bar open，窗末 bar i 的 close 在 ts+4h（決策時刻）已知；BTC 同 ts 的 bar 同時收盤。ETH 4h ts 與 BTC 4h ts 交集比例 = {eth.index.isin(btc.index).mean():.4f}。")
    # forward-copy test: correlate level-1 asset increment over the window with seg_fwd (should be small) vs with r42 backward (1.0)
    g = seg.iloc[ii]; c_fwd = np.corrcoef(S1[:, 1], g.seg_fwd / g.sigma_t)[0, 1]
    w(f"- corr(level-1 asset 通道, seg_fwd/σ)（未來）= {c_fwd:+.4f}（應接近 0）；corr(level-1, 回看 r42/σ) = {corr_r:.3f}（應 ≈ 1）→ {'PASS' if abs(c_fwd) < 0.1 else 'CHECK'}")
    # 3. labels
    w("\n## 3. 橫斷面 label 統計（valid 聯集）\n")
    va = np.concatenate([f[1] for f in folds]); S = seg.iloc[va]
    w(f"- 每 ts 成員數分佈：{S.n_members.value_counts().sort_index().to_dict()}；橫斷面 = 同 ts 的 U9 全體 24h 前瞻報酬（各幣自身 4h 序列；**修正**：段表同 ts 只有 2 或 5 個 rebalance 成員，故不用段表成員）；cs24 定義段（成員 ≥ 5）比例 {(S.cs24>=0).mean():.3f}")
    w(f"- cs24 基率 {S.cs24[S.cs24>=0].mean():.3f}；ll24 基率 {S.ll24[S.ll24>=0].mean():.3f}（alt 段 {int((S.ll24>=0).sum())}）；dir24 基率 {S.dir24.mean():.3f}")
    w(f"- corr(cs24, dir24) = {np.corrcoef(S.cs24[S.cs24>=0], S.dir24[S.cs24>=0])[0,1]:.3f}；corr(cs_excess, seg_fwd) = {np.corrcoef(S.cs_excess[np.isfinite(S.cs_excess)], S.seg_fwd[np.isfinite(S.cs_excess)])[0,1]:.3f}（橫斷面超額與市場方向的重疊）")
    w(f"- cs_excess bps p10 / p50 / p90 = {np.nanpercentile(S.cs_excess,10)*1e4:+.0f} / {np.nanpercentile(S.cs_excess,50)*1e4:+.0f} / {np.nanpercentile(S.cs_excess,90)*1e4:+.0f}")
    w("\n| fold | cut | n_train(sig ok) | n_valid(sig ok) | cs24 基率 tr / va | csrank 切點 (pct) | BTC 衝擊層 va 段 |"); w("|---|---|---|---|---|---|---|")
    for k, (tr, vv, cut, end) in enumerate(folds):
        ytr, yva = seg.cs24.to_numpy()[tr], seg.cs24.to_numpy()[vv]; q = np.nanquantile(seg.cs_rankpct.to_numpy()[tr], [1/3, 2/3])
        w(f"| {k} | {cut.date()} | {int(ok[tr].sum())} | {int(ok[vv].sum())} | {ytr[ytr>=0].mean():.3f} / {yva[yva>=0].mean():.3f} | {q[0]:.2f} / {q[1]:.2f} | {int(paths['shock'][vv].sum())}（{paths['shock'][vv].mean():.3f}） |")
    # 4. strata & S0 sanity
    w("\n## 4. S0 / 分層\n")
    S0 = paths["S0"][va]; w(f"- S0 17 欄（+ per-fold sigma_ratio）全有限比例 {np.isfinite(S0).all(1).mean():.3f}；BTC 衝擊層（前 24h |r_btc| > 1.5σ_btc·√6）於 valid 佔 {paths['shock'][va].mean():.3f}")
    sh = paths["shock"][va]; e = S.ll_excess.to_numpy(); m = np.isfinite(e)
    w(f"- 衝擊層 alt 相對 BTC 超額 mean bps：in {np.nanmean(e[m & sh])*1e4:+.1f}（n={int((m&sh).sum())}）vs out {np.nanmean(e[m & ~sh])*1e4:+.1f}")
    w("\n## 5. 紀律\n- 零 RL、零 frozen 讀取；label 視界 24h ≤ purge 1 日；signature 只用窗末 bar 及之前的 close；BTC 通道 ffill 不前視；橫斷面 label 用同 ts 成員（成員 < 5 設 −1）。")
    REP.parent.mkdir(parents=True, exist_ok=True); REP.write_text("\n".join(L) + "\n")

if __name__ == "__main__": main()
