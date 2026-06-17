"""cross_asset_alloc B1 對抗驗證 — Path B tilt 正向訊號的穩健性（跨窗 × 跨 seed）。

cae_009 顯示 τ=1.5-3.0 的 tilt 贏 equal-weight Δ+0.10~0.13。但單窗單 seed + 掃 4 個 τ（多重比較）。
本工具跨 W∈{30,36,42,48} × GBDT seed∈{0,1,2} 重跑，看 Δ(τ) 是否穩定為正、是否過 noise floor。

判讀：若 Δ 跨 12 個 (W,seed) config mean−std 仍 > 0 且 mean > noise floor(0.10) → Path B tilt 真實穩健。
      若 Δ mean±std 跨 0 或 < floor → 是抽樣運氣，Path B 亦 NoGo。

執行：uv run python tools/universal_probe/alloc_b1_robust.py [--pv v3]
輸出：autoresearch/cross_asset_alloc/cae_alloc_010_b1_robust.tsv + console
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.alloc_a1_supervised import sharpe  # noqa: E402
from tools.universal_probe.alloc_b1_supervised import (  # noqa: E402
    softmax_weights, portfolio_from_weights, XS,
)

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
V = 6
WINDOWS = [30, 36, 42, 48]
SEEDS = [0, 1, 2]
TAUS = [3.0, 1.5, 0.75]


def run_config(s, feats, close, ret, is_crypto, reb_dates, Wn, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    folds = []
    i = Wn
    while i + V <= len(reb_dates):
        tr_d = reb_dates[i - Wn:i]; va_d = reb_dates[i:i + V]
        tr = s[s.date.isin(tr_d)]; va = s[s.date.isin(va_d)]
        if len(tr) >= 50 and len(va) >= 10:
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
            m.fit(tr[feats], tr.fwd_radj)
            folds.append((va_d, va.assign(score=m.predict(va[feats]))))
        i += V
    if not folds:
        return None
    lo = pd.Timestamp(folds[0][0][0]) + pd.Timedelta(days=1)
    hi = pd.Timestamp(folds[-1][0][-1])

    def build(tau):
        wd = {}
        for va_d, va in folds:
            for t in sorted(va.date.unique()):
                g = va[va.date == t]; sc = g.score.to_numpy()
                z = (sc - sc.mean()) / (sc.std() + 1e-9) if len(sc) > 1 else np.zeros(len(sc))
                wd[t] = list(zip(g.sym, g.dir, softmax_weights(z, tau)))
        return sharpe(portfolio_from_weights(wd, close, ret, is_crypto, lo, hi))

    S_eq = build(np.inf)
    return {tau: build(tau) - S_eq for tau in TAUS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="v3")
    args = ap.parse_args()
    with open(OUT / f"_a1_samples_{args.pv}.pkl", "rb") as f:
        d = pickle.load(f)
    samples, feat_cols = d["samples"], d["feat_cols"]
    close, ret, is_crypto = d["close"], d["ret"], d["is_crypto"]
    feats = feat_cols + XS
    s = samples[samples.fwd_radj.notna()].copy()
    reb_dates = sorted(s.date.unique())
    print(f"=== B1 對抗驗證（{args.pv}）{len(WINDOWS)}窗 × {len(SEEDS)}seed = {len(WINDOWS)*len(SEEDS)} configs ===")
    print("cae_009 單點：τ=1.5 Δ+0.128 / τ=3 Δ+0.102。看跨 config 是否穩定。\n")

    deltas = {tau: [] for tau in TAUS}
    for Wn in WINDOWS:
        for seed in SEEDS:
            r = run_config(s, feats, close, ret, is_crypto, reb_dates, Wn, seed)
            if r:
                for tau in TAUS:
                    deltas[tau].append(r[tau])
            print(f"  W={Wn} seed={seed} | " + " ".join(f"τ{tau}:Δ{r[tau]:+.3f}" for tau in TAUS))

    print("\n=== 彙總 Δ vs equal（跨 12 config）===")
    rows = []
    for tau in TAUS:
        arr = np.array(deltas[tau])
        m, st = arr.mean(), arr.std()
        pos = (arr > 0).mean() * 100
        floor = (arr > 0.10).mean() * 100
        robust = "ROBUST" if (m - st) > 0 and m > 0.10 else ("weak+" if m > 0 else "NoGo")
        print(f"τ={tau:<4} | Δ mean={m:+.3f} ± {st:.3f} | %Δ>0={pos:.0f}% | %Δ>floor={floor:.0f}% | [{robust}]")
        rows.append({"tau": tau, "delta_mean": round(m, 3), "delta_std": round(st, 3),
                     "pct_pos": round(pos, 0), "pct_above_floor": round(floor, 0), "verdict": robust})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_010_b1_robust_{args.pv}.tsv", sep="\t", index=False)
    print(f"\n寫入 cae_alloc_010_b1_robust_{args.pv}.tsv")


if __name__ == "__main__":
    main()
