"""well_carry1 P0 — data audit: perp coverage, spot/perp alignment + basis distribution, funding PIT + coverage,
segment-level spot vs perp seg_fwd reconciliation. Writes reports/wcr1_p0_audit.md (+ tsv)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wcr1_common import (load_segments, load_perp, load_funding, load_close, UNIVERSE9, REP, DEV_END,   # noqa: E402
                                        NEUTRAL, KS, md)


def main():
    REP.mkdir(parents=True, exist_ok=True)
    seg = load_segments()
    rows = []
    for s in UNIVERSE9:
        P = load_perp(s); S = load_close(s, "4hour"); F = load_funding(s)
        P = P[P.index < DEV_END]; S = S[S.index < DEV_END]
        common = P.index.intersection(S.index)
        basis = (P.reindex(common) / S.reindex(common) - 1.0).dropna()
        g = seg[seg.sym == s]
        both = g.dropna(subset=["seg_fwd_perp"])
        Fd = F[F.index < DEV_END]
        rows.append(dict(sym=s, perp_start=str(P.index.min())[:10], perp_end=str(P.index.max())[:10], perp_bars=len(P),
                         spot_bars=len(S), common=len(common), align_pct=round(100 * len(common) / max(1, len(P)), 1),
                         basis_p1_bps=round(basis.quantile(0.01) * 1e4, 1), basis_p50_bps=round(basis.median() * 1e4, 1),
                         basis_p99_bps=round(basis.quantile(0.99) * 1e4, 1), basis_abs_gt1pct=int((basis.abs() > 0.01).sum()),
                         n_seg=len(g), n_seg_perp=len(both), corr_spot_perp=round(float(np.corrcoef(both.seg_fwd, both.seg_fwd_perp)[0, 1]), 4),
                         seg_diff_p99_bps=round(float((both.seg_fwd_perp - both.seg_fwd).abs().quantile(0.99) * 1e4), 1),
                         fund_n=len(Fd), fund_start=str(Fd.index.min())[:10], fund_mean_bps=round(Fd.mean() * 1e4, 2),
                         fund_at_default_pct=round(100 * float((np.abs(Fd - NEUTRAL) < 1e-7).mean()), 1),
                         fund_pos_pct=round(100 * float((Fd > NEUTRAL + 1e-7).mean()), 1),
                         seg_fund_cnt3_pct=round(100 * float((g.fund_cnt == 3).mean()), 1)))
    R = pd.DataFrame(rows)
    R.to_csv(REP / "wcr1_p0_audit.tsv", sep="\t", index=False)
    # PIT construction check: fbar uses settlements <= ts+3h; verify by recomputing one symbol with an explicit loop on a sample
    s = "BTCUSDT"; F = load_funding(s); g = seg[seg.sym == s].iloc[::250]
    viol = 0
    for _, r in g.iterrows():
        used = F[F.index <= r.dec].iloc[-3:]
        if len(used) == 3 and not np.isclose(used.mean(), r.fbar3):
            viol += 1
        if len(used) and used.index.max() >= r.ts + pd.Timedelta(hours=4):
            viol += 1
    lines = ["# well_carry1 P0 — 資料審計（永續 / 現貨 / funding）", "",
             f"W1 dev 段 {len(seg)}；有永續 seg_fwd 的段 {int(seg.seg_fwd_perp.notna().sum())}（永續 Vision 月檔自 2020-01 起，BTC/ETH 2019-09～12 無檔）。"
             f"funding 訊號 PIT：f̄_k 只用結算時間 ≤ ts+3h 的結算；抽樣重算 {len(g)} 段，違反 {viol} 件。", "",
             md(R, nd=2), "",
             "讀法：`basis` = 永續/現貨 − 1（4h 收盤，dev 期）；`corr_spot_perp` = 段 24h 報酬現貨 vs 永續相關；`fund_at_default_pct` = 費率恰為預設 0.01% 的比例；`fund_pos_pct` = 費率 > 預設的比例。"]
    (REP / "wcr1_p0_audit.md").write_text("\n".join(lines))
    print(R[["sym", "perp_start", "align_pct", "basis_p50_bps", "basis_p99_bps", "corr_spot_perp", "fund_mean_bps", "fund_at_default_pct", "fund_pos_pct"]].to_string(index=False))
    print("PIT violations:", viol)


if __name__ == "__main__":
    main()
