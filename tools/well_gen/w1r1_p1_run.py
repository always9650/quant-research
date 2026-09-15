"""w1_resid1 — P0 coverage / PIT audit of C6 and P1 gate run on the wg12 harness (C6 + N0 noise anchor + P1_flat / P3_plant controls).
Monkeypatches wg12_p1_gate module globals (MODALITIES / build_all / OUTD) so the wg12 code runs verbatim on the new modality."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import wg12_p1_gate as G                       # noqa: E402
from w1r1_c6 import build_c6, FEATS_C6         # noqa: E402

OUTD = ROOT / "autoresearch" / "w1_resid1"; REP = OUTD / "reports"


def p0_audit(seg, X, stale):
    fin = np.isfinite(X).all(1)
    lines = ["# w1_resid1 P0 — C6 覆蓋 / PIT 審計", "",
             f"W1 dev 段 {len(seg)}；C6 八欄全有限 {int(fin.sum())}（{100*fin.mean():.1f}%）；staleness（決策時刻距最後可用 1-min 收盤，小時）p50 {np.nanmedian(stale):.3f} / p99 {np.nanpercentile(stale, 99):.2f}。",
             "PIT：特徵只用收盤時間 ≤ dec_time 的 1-min bar（searchsorted side=right 於 close_min）；dr_* 已乘 W1 方向 v。", "",
             "| feature | n_finite | p1 | p50 | p99 | corr(y_net) |", "|---|---|---|---|---|---|"]
    y = seg.y_net.to_numpy()
    for j, f in enumerate(FEATS_C6):
        x = X[:, j]; m = np.isfinite(x) & (y >= 0)
        cr = np.corrcoef(x[m], y[m])[0, 1] if m.sum() > 100 else np.nan
        lines.append(f"| {f} | {int(np.isfinite(x).sum())} | {np.nanpercentile(x, 1):+.3f} | {np.nanmedian(x):+.3f} | {np.nanpercentile(x, 99):+.3f} | {cr:+.4f} |")
    per = pd.Series(fin, index=seg.sym.to_numpy()).groupby(level=0).mean()
    lines += ["", "逐幣覆蓋：" + " ".join(f"{s}:{v:.2f}" for s, v in per.items())]
    REP.mkdir(parents=True, exist_ok=True); (REP / "w1r1_p0_audit.md").write_text("\n".join(lines)); print("\n".join(lines[:3]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--null", type=int, default=20); ap.add_argument("--shift", type=int, default=20)
    ap.add_argument("--tag", default="main"); ap.add_argument("--folds", type=int, nargs="*", default=None); ap.add_argument("--no-posctrl", action="store_true")
    a = ap.parse_args()
    G.MODALITIES = ["C6"]; G.FEATS = {"C6": FEATS_C6}; G.OUTD = OUTD
    G.build_all = lambda seg: ({"C6": build_c6(seg)}, np.zeros(len(seg), bool))
    P, seg, folds, di, ai = G.load_base(); X, stale = build_c6(seg); p0_audit(seg, X, stale)
    args = argparse.Namespace(mods=["C6", "N0"], labels=["y_net", "cs24", "vs5"], null=a.null, shift=a.shift, folds=a.folds, posctrl=not a.no_posctrl, tag=a.tag)
    G.run(args)


if __name__ == "__main__":
    main()
