"""well_sat1 P1 supplement — per-year / per-symbol excess (report layer) for three representative cells:
PB 60min k=1 (cut-on-pullback signal carrier), PB 15min k=1, BO 60min k=1 (mirror). Same instrument as wsat1_p1_overlay."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wsat1_common import load_1min, load_segments, tf_bars, segment_matrix, REP, UNIVERSE9, md   # noqa: E402
from tools.well_gen.wsat1_p1_overlay import additive_path, shuffle_rows, run_arm, N_SURR, SIZE                  # noqa: E402

CELLS = [("PB", 60, 1.0), ("PB", 15, 1.0), ("BO", 60, 1.0)]


def main():
    seg = load_segments(); rng = np.random.default_rng(7)
    paths = {s: load_1min(s) for s in UNIVERSE9}
    out = ["# well_sat1 P1 supp — 代表格逐年 / 逐幣 excess（gross，bps/段；+ = 該臂加碼優於替身；PB− / BO− 取負號）", ""]
    for fam, tf, k in CELLS:
        Cs, atrs, segidx = [], [], []
        for sym in UNIVERSE9:
            g = seg[seg.sym == sym]; C, atr0, keep = segment_matrix(g, tf_bars(paths[sym], tf), tf)
            Cs.append(C[keep]); atrs.append(atr0[keep]); segidx.append(g.index.to_numpy()[keep])
        C = np.concatenate(Cs); atr0 = np.concatenate(atrs); si = np.concatenate(segidx); S = seg.loc[si]
        v = S.sig1.to_numpy(); R = v[:, None] * (C[:, 1:] / C[:, :-1] - 1.0); thr = k * atr0 / C[:, 0]
        _, g, _ = run_arm(fam, additive_path(R), R, thr)
        gs = np.mean([run_arm(fam, additive_path(Rs), Rs, thr)[1] for Rs in (shuffle_rows(R, rng, 1) for _ in range(N_SURR))], axis=0)
        e = (g - gs) * SIZE * 1e4
        df = pd.DataFrame({"year": S.year.to_numpy(), "sym": S.sym.to_numpy(), "e": e, "g": g * SIZE * 1e4})
        yr = df.groupby("year").agg(n=("e", "size"), excess=("e", "mean"), dgross=("g", "mean")).reset_index()
        sy = df.groupby("sym").agg(n=("e", "size"), excess=("e", "mean"), dgross=("g", "mean")).reset_index()
        out += [f"## {fam}+ tf={tf} k={k}（pooled excess {e.mean():+.2f}）", "", "逐年", "", md(yr, nd=2), "", "逐幣", "", md(sy, nd=2), ""]
        print(fam, tf, k, "pooled", round(e.mean(), 2), "years>0 for PB-:", int((yr.excess < 0).sum()), "/", len(yr))
    (REP / "wsat1_p1_supp.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
