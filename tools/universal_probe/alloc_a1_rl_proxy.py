"""cross_asset_alloc Stage A1（RL proxy 臂）— 不動 env 的輕量序列決策對照。

用戶裁示：不復活未驗證的 multi-target 訓練管線，改用離線 RL proxy 補 sup∥RL 對照。

設計（與 cae_001/002 **完全相同**的池/特徵/方向/reward/portfolio gate，唯一差別 = 學習範式）：
  - supervised（cae_002）：GBDT 對每標的「預測」下期風險調整報酬 → argmax 選股（pointwise regression）。
  - RL proxy（本臂）   ：policy 直接「最佳化 reward」——softmax over 候選集的 full-feedback policy
    gradient（J = Σ_i π_i (r_i − baseline) + β·entropy），不預測 r，直接學選股策略。
  → 隔離「RL 直接優化 reward」vs「supervised 預測再選」是否有差。

contextual bandit 框架（k=1 單倉輪動，H 日持有→各 rebalance 決策近似獨立，無長程 state）：
  - 每 rebalance = 一次決策；觀測候選集 109 V3 特徵（+3 橫斷面排名）；動作 = 選 1 標的；
    reward = 該標的方向化前瞻 H 日風險調整報酬（= cae_001 的 fwd_radj，TSMOM 方向：equity long_only / crypto long_short）。
  - full-feedback（離線可見所有候選 counterfactual reward）→ 直接最大化期望 reward + entropy 探索 + per-group baseline。
  - 多 seed（RL 對 seed 敏感）→ 報 valid Sharpe mean±std，過 noise floor 才算贏。

執行：uv run python tools/universal_probe/alloc_a1_rl_proxy.py [--pv v3] [--seeds 5] [--epochs 300]
輸出：autoresearch/cross_asset_alloc/cae_alloc_004_rl_proxy.tsv + console
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.alloc_stage0 import SPLITS, START  # noqa: E402
from tools.universal_probe.alloc_a1_supervised import (  # noqa: E402
    build_panel, sharpe, portfolio_from_picks, TOPK,
)
from tools.universal_probe.alloc_a1_features import (  # noqa: E402
    build_feature_panels, make_feature_samples,
)

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
CACHE = OUT / "_a1_samples_{pv}.pkl"
XS = ["rank_mom", "rank_absmom", "rank_vol"]


def get_samples(pv: str):
    cache = Path(str(CACHE).format(pv=pv))
    if cache.exists():
        with open(cache, "rb") as f:
            d = pickle.load(f)
        return d["samples"], d["feat_cols"]
    close, ret, is_crypto = build_panel()
    close = close[close.index >= START]
    ret = ret[ret.index >= START]
    panels, feat_cols = build_feature_panels(pv, close.index)
    samples = make_feature_samples(close, ret, is_crypto, panels, feat_cols)
    samples = samples.replace([np.inf, -np.inf], np.nan)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump({"samples": samples, "feat_cols": feat_cols,
                     "close": close, "ret": ret, "is_crypto": is_crypto}, f)
    return samples, feat_cols


def load_panel_cache(pv: str):
    with open(Path(str(CACHE).format(pv=pv)), "rb") as f:
        d = pickle.load(f)
    return d["close"], d["ret"], d["is_crypto"]


def train_policy(groups_tr, F, seed, epochs, hidden, beta, lr):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(F, hidden), nn.ReLU(), nn.Dropout(0.1),
                        nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.zeros(())
        ng = 0
        for X, r in groups_tr:
            logits = net(X).squeeze(-1)
            logp = torch.log_softmax(logits, dim=0)
            pi = torch.softmax(logits, dim=0)
            b = r.mean()
            J = (pi * (r - b)).sum()                 # full-feedback 期望 reward（減 baseline）
            ent = -(pi * logp).sum()                 # entropy 探索
            loss = loss - J - beta * ent
            ng += 1
        (loss / ng).backward()
        opt.step()
    return net


def main():
    import torch
    from scipy.stats import spearmanr
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", default="v3")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    samples, feat_cols = get_samples(args.pv)
    close, ret, is_crypto = load_panel_cache(args.pv)
    feats = feat_cols + XS
    s_lab = samples[samples.fwd_radj.notna()].copy()
    print(f"=== A1 RL proxy（{args.pv}）samples={len(s_lab)} rebalances={s_lab.date.nunique()} "
          f"nfeat={len(feats)} seeds={args.seeds} ===")

    rows = []
    for sk, (tr_end, va_end) in SPLITS.items():
        tr_end, va_end = pd.Timestamp(tr_end), pd.Timestamp(va_end)
        tr = s_lab[s_lab.date <= tr_end].copy()
        va = s_lab[(s_lab.date > tr_end) & (s_lab.date <= va_end)].copy()
        # 標準化（train 統計，防洩漏）
        mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
        trX = (tr[feats] - mu) / sd
        vaX = (va[feats] - mu) / sd
        # 分組（每 rebalance 一組）
        def make_groups(df, X):
            g = []
            for t, idx in df.groupby("date").groups.items():
                ii = list(idx)
                Xt = torch.tensor(X.loc[ii].to_numpy(), dtype=torch.float32)
                rt = torch.tensor(df.loc[ii, "fwd_radj"].to_numpy(), dtype=torch.float32)
                g.append((Xt, rt))
            return g
        groups_tr = make_groups(tr, trX)

        seed_sh = {k: [] for k in TOPK}
        ic_trs, ic_vas = [], []
        for seed in range(args.seeds):
            net = train_policy(groups_tr, len(feats), seed, args.epochs, args.hidden, args.beta, args.lr)
            with torch.no_grad():
                tr_score = net(torch.tensor(trX.to_numpy(), dtype=torch.float32)).squeeze(-1).numpy()
                va_score = net(torch.tensor(vaX.to_numpy(), dtype=torch.float32)).squeeze(-1).numpy()
            ic_trs.append(spearmanr(tr_score, tr.fwd_radj).correlation)
            ic_vas.append(spearmanr(va_score, va.fwd_radj).correlation)
            va = va.assign(score=va_score)
            for k in TOPK:
                picks = {}
                for t in sorted(va.date.unique()):
                    gg = va[va.date == t].sort_values("score", ascending=False).head(k)
                    picks[t] = list(zip(gg.sym, gg.dir))
                S = sharpe(portfolio_from_picks(picks, close, ret, is_crypto,
                                                tr_end + pd.Timedelta(days=1), va_end))
                seed_sh[k].append(S)
        ic_tr_m, ic_va_m = np.nanmean(ic_trs), np.nanmean(ic_vas)
        print(f"\n┌─ Split {sk}  train_grp={len(groups_tr)}  policy IC: train={ic_tr_m:+.4f} valid={ic_va_m:+.4f}")
        for k in TOPK:
            arr = np.array(seed_sh[k]); m, st = np.nanmean(arr), np.nanstd(arr)
            print(f"│  k={k} RL valid Sharpe = {m:+.3f} ± {st:.3f}  (seeds: {np.round(arr,2)})")
            rows.append({"split": sk, "k": k, "rl_sharpe_mean": round(m, 3),
                         "rl_sharpe_std": round(st, 3), "policy_ic_train": round(ic_tr_m, 4),
                         "policy_ic_valid": round(ic_va_m, 4)})

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_004_rl_proxy_{args.pv}.tsv", sep="\t", index=False)
    print(f"\n寫入 cae_alloc_004_rl_proxy_{args.pv}.tsv")
    print("對照：equal-weight 主 gate（cae_001）A=+0.497 / B=+1.000；"
          "supervised GBDT(cae_001) A best k5=+0.529 / B best k3=+1.004。")
    print("判讀：RL valid Sharpe mean±std 是否顯著 > equal-weight 且 ≥ supervised？policy IC 過擬合特徵 vs GBDT？")


if __name__ == "__main__":
    main()
