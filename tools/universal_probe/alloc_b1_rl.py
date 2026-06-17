"""cross_asset_alloc Stage B1（RL 臂）— Path B 組合權重，policy gradient，walk-forward。

補齊 sup∥RL 對照：cae_009/010 用 GBDT 預測→softmax-tilt；本臂用 full-feedback policy gradient
（cae_004/008 同學習器）的輸出直接當權重。

關鍵：policy gradient 目標 J=Σ π_i r_i **本即加權組合期望報酬**——Path A 把 π argmax 硬選 top-k，
Path B 直接把 π（經 z-score→softmax(z/τ)）當連續權重。同訓練、不同部署。

協定（與 cae_009 部署管線完全相同，僅 score 來源換 GBDT→policy net）：
  - walk-forward W∈{48,60}（長窗，cae_010 證較強）/ V=6；每 fold 多 seed 訓 policy net。
  - 部署：w_i ∝ softmax(z_i/τ)，z = 候選集內 net 輸出 z-score；τ 掃 {3.0,1.5,0.75}；τ=∞ 即 equal。
  - 串接 OOS Sharpe（seed mean±std）vs equal-weight。

判讀：RL tilt 是否同樣 robust 贏 equal、與 supervised（cae_009/010 Δ+0.2~0.34）一致？

執行：uv run python tools/universal_probe/alloc_b1_rl.py [--pv v3] [--seeds 3] [--epochs 200]
輸出：autoresearch/cross_asset_alloc/cae_alloc_011_b1_rl.tsv + console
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
from tools.universal_probe.alloc_a1_rl_proxy import train_policy  # noqa: E402
from tools.universal_probe.alloc_b1_supervised import softmax_weights, portfolio_from_weights, XS  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
V = 6
WINDOWS = [48, 60]
TAUS = [3.0, 1.5, 0.75]


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="v3")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    with open(OUT / f"_a1_samples_{args.pv}.pkl", "rb") as f:
        d = pickle.load(f)
    samples, feat_cols = d["samples"], d["feat_cols"]
    close, ret, is_crypto = d["close"], d["ret"], d["is_crypto"]
    feats = feat_cols + XS
    s = samples[samples.fwd_radj.notna()].copy()
    reb_dates = sorted(s.date.unique())
    print(f"=== B1 RL 臂（{args.pv}）policy gradient → 連續權重 walk-forward seeds={args.seeds} ===")
    print("對照 supervised（cae_010）：長窗 τ=1.5 Δ+0.23~0.34、fold勝率64-73%。\n")

    rows = []
    for Wn in WINDOWS:
        folds = []
        i = Wn
        while i + V <= len(reb_dates):
            tr_d = reb_dates[i - Wn:i]; va_d = reb_dates[i:i + V]
            tr = s[s.date.isin(tr_d)]; va = s[s.date.isin(va_d)]
            if len(tr) >= 50 and len(va) >= 10:
                folds.append((va_d, tr, va))
            i += V
        lo = pd.Timestamp(folds[0][0][0]) + pd.Timedelta(days=1)
        hi = pd.Timestamp(folds[-1][0][-1])
        # equal baseline
        eqd = {}
        for va_d, tr, va in folds:
            for t in sorted(va.date.unique()):
                g = va[va.date == t]
                eqd[t] = list(zip(g.sym, g.dir, np.full(len(g), 1.0 / len(g))))
        S_eq = sharpe(portfolio_from_weights(eqd, close, ret, is_crypto, lo, hi))

        # 每 (fold, seed) 訓 net，存 valid 原始分數
        per_seed = [dict() for _ in range(args.seeds)]
        for fi, (va_d, tr, va) in enumerate(folds):
            mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
            trX = (tr[feats] - mu) / sd
            vaX = (va[feats] - mu) / sd
            groups = []
            for t, idx in tr.groupby("date").groups.items():
                ii = list(idx)
                groups.append((torch.tensor(trX.loc[ii].to_numpy(), dtype=torch.float32),
                               torch.tensor(tr.loc[ii, "fwd_radj"].to_numpy(), dtype=torch.float32)))
            for seed in range(args.seeds):
                net = train_policy(groups, len(feats), seed, args.epochs, args.hidden, args.beta, args.lr)
                with torch.no_grad():
                    sc = net(torch.tensor(vaX.to_numpy(), dtype=torch.float32)).squeeze(-1).numpy()
                per_seed[seed][fi] = va.assign(score=sc)

        for tau in TAUS:
            seed_d = []
            for seed in range(args.seeds):
                wd = {}
                for fi, (va_d, tr, va) in enumerate(folds):
                    vad = per_seed[seed][fi]
                    for t in sorted(vad.date.unique()):
                        g = vad[vad.date == t]; scv = g.score.to_numpy()
                        z = (scv - scv.mean()) / (scv.std() + 1e-9) if len(scv) > 1 else np.zeros(len(scv))
                        wd[t] = list(zip(g.sym, g.dir, softmax_weights(z, tau)))
                S = sharpe(portfolio_from_weights(wd, close, ret, is_crypto, lo, hi))
                seed_d.append(S - S_eq)
            dm, ds = np.mean(seed_d), np.std(seed_d)
            verdict = "ROBUST" if (dm - ds) > 0 and dm > 0.10 else ("weak+" if dm > 0 else "NoGo")
            print(f"W={Wn} τ={tau:<4} | Δ vs equal = {dm:+.3f} ± {ds:.3f} (equal={S_eq:.3f}) [{verdict}] | "
                  f"seeds Δ={np.round(seed_d,2)}")
            rows.append({"window_reb": Wn, "tau": tau, "delta_mean": round(dm, 3),
                         "delta_std": round(ds, 3), "equal_sharpe": round(S_eq, 3), "verdict": verdict})
        print()

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_011_b1_rl_{args.pv}.tsv", sep="\t", index=False)
    print(f"寫入 cae_alloc_011_b1_rl_{args.pv}.tsv")


if __name__ == "__main__":
    main()
