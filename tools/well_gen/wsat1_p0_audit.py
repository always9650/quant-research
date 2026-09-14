"""well_sat1 P0 — 1-min <-> 4h segment reconciliation, TF completeness, ATR coverage (spec design.md).

Checks (per symbol):
  1. seg_fwd recon: 4h seg_fwd (close[reb+6]/close[reb]-1) vs 1-min closes under two open-time conventions:
       A: start close = 1-min bar with open s0-1 (close at s0), end = open s0+1439   [expected]
       B: start = open s0, end = open s0+1440
     match = |recon - seg_fwd| < 1e-9 (identical source ticks) ; also report |diff| p50/p99.
  2. per TF: segments with all n bars present + finite ATR0 (kept / total).
Writes reports/wsat1_p0_audit.md + reports/wsat1_p0_recon.tsv
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wsat1_common import (load_1min, load_segments, tf_bars, segment_matrix,   # noqa: E402
                                         TFS, REP, UNIVERSE9, SEG_MIN, md)


def main():
    REP.mkdir(parents=True, exist_ok=True)
    seg = load_segments()
    rows, tfrows = [], []
    for sym in UNIVERSE9:
        g = seg[seg.sym == sym]
        p = load_1min(sym)
        m = p["m"]; c = p["c"]
        s0 = g.s0.to_numpy()
        out = {"sym": sym, "n_seg": len(g), "min_ts": str(g.ts.min()), "max_ts": str(g.ts.max()),
               "1min_first": str(pd.Timestamp(int(m[0]) * 60, unit="s")), "1min_last": str(pd.Timestamp(int(m[-1]) * 60, unit="s"))}
        for tag, a, b in (("A", -1, SEG_MIN - 1), ("B", 0, SEG_MIN)):
            ia = np.searchsorted(m, s0 + a); ib = np.searchsorted(m, s0 + b)
            oka = (ia < len(m)) & (m[np.minimum(ia, len(m) - 1)] == s0 + a)
            okb = (ib < len(m)) & (m[np.minimum(ib, len(m) - 1)] == s0 + b)
            ok = oka & okb
            rec = np.full(len(g), np.nan)
            rec[ok] = c[ib[ok]] / c[ia[ok]] - 1.0
            diff = np.abs(rec - g.seg_fwd.to_numpy())
            out[f"conv{tag}_avail"] = int(ok.sum())
            out[f"conv{tag}_match"] = int((diff[ok] < 1e-9).sum())
            out[f"conv{tag}_p50"] = float(np.nanmedian(diff[ok])) if ok.any() else np.nan
            out[f"conv{tag}_p99"] = float(np.nanpercentile(diff[ok], 99)) if ok.any() else np.nan
        rows.append(out)
        for tf in TFS:
            bars = tf_bars(p, tf)
            C, atr0, keep = segment_matrix(g, bars, tf)
            tfrows.append({"sym": sym, "tf": tf, "n_seg": len(g), "kept": int(keep.sum()),
                           "atr0_rel_med_bps": float(np.nanmedian(atr0[keep] / C[keep, 0]) * 1e4) if keep.any() else np.nan})
        print(sym, {k: out[k] for k in ("n_seg", "convA_match", "convB_match")}, flush=True)
    R = pd.DataFrame(rows); T = pd.DataFrame(tfrows)
    R.to_csv(REP / "wsat1_p0_recon.tsv", sep="\t", index=False)
    T.to_csv(REP / "wsat1_p0_tf.tsv", sep="\t", index=False)
    piv = T.pivot(index="sym", columns="tf", values="kept")
    atr = T.pivot(index="sym", columns="tf", values="atr0_rel_med_bps").round(1)
    lines = ["# well_sat1 P0 — 1-min ↔ 4h 段對帳、TF 完整性、ATR 覆蓋", "",
             f"W1 dev 段 {len(seg)}（ts + 24h ≤ 2024-12-11）。慣例 A = 段起點收盤 = open s0−1 的 1-min bar（收在 s0）、段終 = open s0+1439；慣例 B = open s0 / s0+1440。", "",
             md(R), "", "## 各 TF 可用段數（全 n 根 bar 齊 + ATR0 有限）", "", md(piv, index=True), "",
             "## ATR0 / C0 中位（bps）", "", md(atr, index=True), ""]
    tot = R.n_seg.sum(); a = R.convA_match.sum(); b = R.convB_match.sum()
    lines.append(f"**結論**：慣例 A 逐 bit 對帳 {a}/{tot}，慣例 B {b}/{tot} → 採用 {'A' if a >= b else 'B'}（1-min Date = open time，4h close 落在 open s0−1 的 1-min bar）。")
    (REP / "wsat1_p0_audit.md").write_text("\n".join(lines))
    print("\n".join(lines[-1:]))


if __name__ == "__main__":
    main()
