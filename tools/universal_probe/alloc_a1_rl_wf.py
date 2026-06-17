"""cross_asset_alloc A1 重做 — RL proxy 在 walk-forward 下重評（補齊 sup∥RL × single/WF 2×2 矩陣）。

用戶指示強制重做 Path A：以 walk-forward 為主協定，把 RL 臂也在 WF 下跑（cae_004 只跑單切割）。

設計（與 cae_007 supervised-WF gate 同骨架，學習器換成 cae_004 的 full-feedback policy gradient）：
  - rolling train=W rebalance → valid=V=6（OOS）→ 滑 V。每 fold 用 policy gradient 訓練（多 seed）→
    valid 各 rebalance 選 top-k → 串接連續 OOS 報酬。
  - 對照 equal-weight-all（同串接區段）。報整體 OOS Sharpe（seed 平均）+ 逐 fold 勝率。
  - W=48（cae_006 證長窗較穩）、k∈{1,3,5}、seeds=3。每 (fold,seed) 訓一次 net，各 k 共用其分數。

判讀：RL-WF 串接 OOS Sharpe 是否 robust > equal-weight？跨 k 一致？vs supervised-WF（cae_007）？

執行：uv run python tools/universal_probe/alloc_a1_rl_wf.py [--pv v3] [--seeds 3] [--epochs 200]
輸出：autoresearch/cross_asset_alloc/cae_alloc_008_rl_wf.tsv + console
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.alloc_a1_supervised import sharpe, portfolio_from_picks  # noqa: E402
from tools.universal_probe.alloc_a1_rl_proxy import train_policy  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
XS = ["rank_mom", "rank_absmom", "rank_vol"]
W = 48
V = 6
KS = [1, 3, 5]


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
    print(f"=== A1 RL proxy walk-forward 重做（{args.pv}）W={W} V={V} seeds={args.seeds} ===")
    print("對照：supervised-WF gate（cae_007）W48 k1/3 FAIL、k5 +1.234>0.994 PASS(但config-dep)；equal≈0.994\n")

    # 預收各 fold 的 (train_samples, valid_samples)
    folds = []
    i = W
    while i + V <= len(reb_dates):
        tr_d = reb_dates[i - W:i]; va_d = reb_dates[i:i + V]
        tr = s[s.date.isin(tr_d)]; va = s[s.date.isin(va_d)]
        if len(tr) >= 50 and len(va) >= 10:
            folds.append((va_d, tr, va))
        i += V

    # equal-weight 串接基準
    lo_all = pd.Timestamp(folds[0][0][0]) + pd.Timedelta(days=1)
    hi_all = pd.Timestamp(folds[-1][0][-1])
    eq_picks = {}
    for va_d, tr, va in folds:
        for t in sorted(va.date.unique()):
            g = va[va.date == t]
            eq_picks[t] = list(zip(g.sym, g.dir))
    S_eq = sharpe(portfolio_from_picks(eq_picks, close, ret, is_crypto, lo_all, hi_all))

    # 每 (fold, seed) 訓一次 policy，產 valid 分數
    # scores[seed][date] -> per-sym score（用來各 k 選股）
    per_seed_va = [dict() for _ in range(args.seeds)]   # seed -> {date: va_df with score}
    for fi, (va_d, tr, va) in enumerate(folds):
        mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
        trX = (tr[feats] - mu) / sd
        vaX = (va[feats] - mu) / sd
        groups_tr = []
        for t, idx in tr.groupby("date").groups.items():
            ii = list(idx)
            groups_tr.append((torch.tensor(trX.loc[ii].to_numpy(), dtype=torch.float32),
                              torch.tensor(tr.loc[ii, "fwd_radj"].to_numpy(), dtype=torch.float32)))
        for seed in range(args.seeds):
            net = train_policy(groups_tr, len(feats), seed, args.epochs, args.hidden, args.beta, args.lr)
            with torch.no_grad():
                sc = net(torch.tensor(vaX.to_numpy(), dtype=torch.float32)).squeeze(-1).numpy()
            per_seed_va[seed][fi] = va.assign(score=sc)

    rows = []
    for k in KS:
        seed_S, seed_wr = [], []
        for seed in range(args.seeds):
            m_picks = {}
            fold_win = []
            for fi, (va_d, tr, va) in enumerate(folds):
                vad = per_seed_va[seed][fi]
                fp = {}
                for t in sorted(vad.date.unique()):
                    g = vad[vad.date == t].sort_values("score", ascending=False).head(k)
                    fp[t] = list(zip(g.sym, g.dir)); m_picks[t] = fp[t]
                flo = pd.Timestamp(va_d[0]) + pd.Timedelta(days=1); fhi = pd.Timestamp(va_d[-1])
                ef = {t: eq_picks[t] for t in fp}
                sm = sharpe(portfolio_from_picks(fp, close, ret, is_crypto, flo, fhi))
                se = sharpe(portfolio_from_picks(ef, close, ret, is_crypto, flo, fhi))
                if not (np.isnan(sm) or np.isnan(se)):
                    fold_win.append(sm > se)
            S_m = sharpe(portfolio_from_picks(m_picks, close, ret, is_crypto, lo_all, hi_all))
            seed_S.append(S_m); seed_wr.append(np.mean(fold_win) * 100 if fold_win else np.nan)
        Sm_m, Sm_s = np.nanmean(seed_S), np.nanstd(seed_S)
        wr = np.nanmean(seed_wr)
        verdict = "PASS" if Sm_m > S_eq else "FAIL"
        print(f"W={W} k={k} | RL OOS Sharpe={Sm_m:+.3f}±{Sm_s:.3f} vs equal={S_eq:+.3f}  [{verdict}] | "
              f"fold勝率={wr:.0f}% | seeds={np.round(seed_S,2)}")
        rows.append({"window_reb": W, "k": k, "rl_oos_sharpe_mean": round(Sm_m, 3),
                     "rl_oos_sharpe_std": round(Sm_s, 3), "equal_sharpe": round(S_eq, 3),
                     "beats_equal": bool(Sm_m > S_eq), "fold_winrate_pct": round(wr, 0)})

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_008_rl_wf_{args.pv}.tsv", sep="\t", index=False)
    print(f"\n寫入 cae_alloc_008_rl_wf_{args.pv}.tsv")


if __name__ == "__main__":
    main()
