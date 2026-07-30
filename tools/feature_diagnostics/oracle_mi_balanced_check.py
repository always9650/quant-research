"""Re-read the mcts_oracle closure's per-feature oracle-MI under the
imbalance_icmi method (imb001 §5): mi_nat vs mi_bal with matched
circular-shift nulls + one-vs-rest AUC, v3-94 features vs the DP oracle
best_target_flat label (1MIN, valid split, D30 and D240).

Alignment: parquet ts -> v3 npy Date column (epoch seconds), close cross-
checked; sentinel rows (best_target = -1, insufficient lookahead tail) dropped.

Finding (2026-07-29, frozen in imb001 §5): oracle label prior 51/24/24 (mild,
D30 == D240), max mi_nat 0.0033 vs max mi_bal 0.0031, rank rho 0.978, top10
overlap 8/10, one-vs-rest AUC <= 0.53 -> the closure's structural-NoGo verdict
(root cause A) is invariant to any class-prior weighting.

Usage (repo root):
    uv run python tools/feature_diagnostics/oracle_mi_balanced_check.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NPY = os.path.join("Datas", "BTCUSDT_1min_v3.npy")
TXT = os.path.join("Datas", "BTCUSDT_1min_v3.txt")
SIG_DIR = os.path.join("autoresearch", "btcusdt_1min_mcts_oracle",
                       "oracle_signals")
NB = 16
NULLS = 20


def mi_table(C: np.ndarray) -> float:
    p = C / C.sum()
    px = p.sum(1, keepdims=True)
    py = p.sum(0, keepdims=True)
    nz = p > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(nz, p * np.log(p / (px * py)), 0.0)
    return float(t.sum())


def auc(rank_x: np.ndarray, yb: np.ndarray) -> float:
    npos = int(yb.sum())
    nneg = len(yb) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((rank_x[yb].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main():
    names = [c.strip() for c in open(TXT)][5:]
    arr = np.load(NPY, mmap_mode="r")
    dates = np.asarray(arr[:, 0], dtype=np.float64)

    for D in ["D30", "D240"]:
        pq = pd.read_parquet(os.path.join(
            SIG_DIR, f"BTCUSDT_1min_{D}_valid.parquet"))
        ts = pq["ts"].astype("int64").to_numpy() / 1e9
        rows = np.searchsorted(dates, ts)
        ok = (rows < len(dates)) & \
            (dates[np.clip(rows, 0, len(dates) - 1)] == ts)
        rows, pq = rows[ok], pq[ok]
        assert np.allclose(np.asarray(arr[rows, 4], dtype=np.float64),
                           pq["close"].to_numpy(), rtol=1e-6), "close mismatch"
        y = pq["best_target_flat"].to_numpy()      # 0=SHORT 1=FLAT 2=LONG
        keep = y >= 0                              # -1 sentinel tail rows
        y, rows = y[keep], rows[keep]
        n = len(y)
        pi = np.array([(y == k).sum() for k in (0, 1, 2)], float) / n
        w_class = (1 / 3) / pi
        print(f"\n=== {D} valid n={n} prior(S/F/L)={pi.round(3)} "
              f"H(y)={-(pi * np.log(pi)).sum():.3f} ===")
        X = np.asarray(arr[rows, 5:], dtype=np.float64)
        offs = [int((j + 1) * n / (NULLS + 1)) + 17 for j in range(NULLS)]
        out = []
        for fi, name in enumerate(names):
            xv = X[:, fi]
            fin = np.isfinite(xv)
            xv, yv = xv[fin], y[fin]
            edges = np.unique(np.quantile(xv, np.linspace(0, 1, NB + 1)[1:-1]))
            if len(edges) < 3:
                continue
            bx = np.searchsorted(edges, xv)
            nb = len(edges) + 1
            C = (np.bincount(bx * 3 + yv, minlength=nb * 3)
                 .reshape(nb, 3).astype(float))
            nat, bal = mi_table(C), mi_table(C * w_class[None, :])
            nn, bn = [], []
            for o in offs:
                yn = np.roll(yv, o)
                Cn = (np.bincount(bx * 3 + yn, minlength=nb * 3)
                      .reshape(nb, 3).astype(float))
                nn.append(mi_table(Cn))
                cn = Cn.sum(0)
                wn = np.where(cn > 0, (Cn.sum() / 3) / cn, 0)
                bn.append(mi_table(Cn * wn[None, :]))
            rx = rankdata(xv)
            out.append((name, nat, bal, float(np.quantile(nn, .95)),
                        float(np.quantile(bn, .95)),
                        auc(rx, yv == 2), auc(rx, yv == 0)))
        df = pd.DataFrame(out, columns=["feature", "mi_nat", "mi_bal",
                                        "nat_p95", "bal_p95",
                                        "auc_L", "auc_S"])
        rho = spearmanr(df.mi_nat, df.mi_bal).statistic
        t1 = set(df.nlargest(10, "mi_nat").feature)
        t2 = set(df.nlargest(10, "mi_bal").feature)
        print(f"rank rho={rho:.4f} top10 overlap={len(t1 & t2)}/10 | "
              f"max mi_nat={df.mi_nat.max():.4f} "
              f"max mi_bal={df.mi_bal.max():.4f} | excess>0: "
              f"nat {(df.mi_nat > df.nat_p95).mean():.2f} "
              f"bal {(df.mi_bal > df.bal_p95).mean():.2f}")
        print(df.nlargest(10, "mi_bal").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
