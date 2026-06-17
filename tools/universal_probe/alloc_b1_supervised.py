"""cross_asset_alloc Stage B1（supervised 臂）— Path B 組合權重，walk-forward 主協定。

Path A（cae_001-008）= 硬選股 top-k（放棄分散）→ 四格 2×2 矩陣全 NoGo。
Path B = 連續權重（保留全池分散），只在 equal-weight 附近做 risk-aware tilt。

核心設計：權重 w_i ∝ softmax(z_i / τ)，z_i = 該 rebalance 候選集內 GBDT 分數的 z-score。
  - τ → ∞：w 均勻 = **equal-weight**（gate 本身）。
  - τ → 0：w 集中 = Path A top-1。
  → 掃 τ 等於問：「從 equal-weight 出發往模型預測 tilt，有沒有任何幅度贏 equal-weight？」
    若最佳 τ=∞，equal-weight 不可超越；若中間 τ 顯著贏，Path B 有結構性 edge。

協定（與 cae_007/008 同 walk-forward 骨架）：
  - rolling W=48 train → V=6 valid（OOS）→ 滑 V。每 fold GBDT(112 特徵) 預測 fwd_radj → 候選集 z-score。
  - 方向 TSMOM（equity long_only / crypto long_short）；成本 crypto 2bps / equity 10bps（含 turnover）。
  - 串接連續 OOS equity curve，報整體 Sharpe + 逐 fold 勝 equal 率。τ 掃 {∞(equal), 3, 1.5, 0.75, 0.35}。

執行：uv run python tools/universal_probe/alloc_b1_supervised.py [--pv v3]
輸出：autoresearch/cross_asset_alloc/cae_alloc_009_b1_supervised.tsv + console
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.universal_probe.alloc_a1_supervised import sharpe, MAKER_BPS, EQUITY_BPS  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
XS = ["rank_mom", "rank_absmom", "rank_vol"]
W, V = 48, 6
TAUS = [np.inf, 3.0, 1.5, 0.75, 0.35]


def softmax_weights(z, tau):
    if not np.isfinite(tau):
        return np.full(len(z), 1.0 / len(z))
    a = z / tau
    a -= a.max()
    e = np.exp(a)
    return e / e.sum()


def portfolio_from_weights(wdict, close, ret, is_crypto, lo, hi):
    """wdict: {reb_date: list[(sym, dir, w)]}。連續權重組合 net 日報酬（含 turnover 成本）。"""
    idx = close.index
    pos = pd.DataFrame(0.0, index=idx, columns=close.columns)
    reb = sorted(wdict.keys())
    for i, t in enumerate(reb):
        t_next = reb[i + 1] if i + 1 < len(reb) else idx[-1]
        block = (idx > t) & (idx <= t_next)
        for s, dr, w in wdict[t]:
            pos.loc[block, s] = dr * w
    gross = (pos * ret).sum(axis=1)
    cost = pd.Series(0.0, index=idx)
    prev = pd.Series(0.0, index=close.columns)
    for t in reb:
        nb = idx[idx > t]
        if len(nb) == 0:
            continue
        cur = pos.loc[nb[0]]
        dpos = (cur - prev).abs()
        for s in close.columns:
            if dpos[s] > 0:
                cost.loc[nb[0]] += dpos[s] * (MAKER_BPS if is_crypto[s] else EQUITY_BPS) / 1e4
        prev = cur
    net = (gross - cost)
    return net[(net.index >= lo) & (net.index <= hi)]


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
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
    print(f"=== B1 supervised 組合權重 walk-forward（{args.pv}）W={W} V={V} ===")
    print("設計：w∝softmax(z/τ)；τ=∞ 即 equal-weight。掃 τ 看是否任何 tilt 贏 equal。\n")

    # 預訓每 fold，存 valid 分數
    folds = []
    i = W
    while i + V <= len(reb_dates):
        tr_d = reb_dates[i - W:i]; va_d = reb_dates[i:i + V]
        tr = s[s.date.isin(tr_d)]; va = s[s.date.isin(va_d)]
        if len(tr) >= 50 and len(va) >= 10:
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=0)
            m.fit(tr[feats], tr.fwd_radj)
            folds.append((va_d, va.assign(score=m.predict(va[feats]))))
        i += V
    lo_all = pd.Timestamp(folds[0][0][0]) + pd.Timedelta(days=1)
    hi_all = pd.Timestamp(folds[-1][0][-1])

    rows = []
    S_eq_ref = None
    for tau in TAUS:
        wdict = {}
        fold_specs = []
        for va_d, va in folds:
            for t in sorted(va.date.unique()):
                g = va[va.date == t]
                sc = g.score.to_numpy()
                z = (sc - sc.mean()) / (sc.std() + 1e-9) if len(sc) > 1 else np.zeros(len(sc))
                w = softmax_weights(z, tau)
                wdict[t] = list(zip(g.sym, g.dir, w))
            fold_specs.append((va_d, va))
        series = portfolio_from_weights(wdict, close, ret, is_crypto, lo_all, hi_all)
        S = sharpe(series)
        if not np.isfinite(tau):
            S_eq_ref = S
        # 逐 fold 勝率（vs τ=∞ 同 fold）
        fold_win = []
        for va_d, va in fold_specs:
            flo = pd.Timestamp(va_d[0]) + pd.Timedelta(days=1); fhi = pd.Timestamp(va_d[-1])
            wf = {t: wdict[t] for t in sorted(va.date.unique())}
            ef = {t: [(sy, dr, 1.0 / len(va[va.date == t])) for sy, dr in zip(va[va.date == t].sym, va[va.date == t].dir)]
                  for t in sorted(va.date.unique())}
            sm = sharpe(portfolio_from_weights(wf, close, ret, is_crypto, flo, fhi))
            se = sharpe(portfolio_from_weights(ef, close, ret, is_crypto, flo, fhi))
            if not (np.isnan(sm) or np.isnan(se)):
                fold_win.append(sm > se)
        wr = np.mean(fold_win) * 100 if fold_win else np.nan
        tau_s = "∞(equal)" if not np.isfinite(tau) else f"{tau:.2f}"
        delta = "" if S_eq_ref is None else f" Δ={S - S_eq_ref:+.3f}"
        verdict = "" if not np.isfinite(tau) else (" PASS" if S > S_eq_ref else " FAIL")
        print(f"τ={tau_s:>9} | OOS Sharpe={S:+.3f}{delta}{verdict} | fold勝equal率={wr:.0f}%")
        rows.append({"tau": tau_s, "oos_sharpe": round(S, 3),
                     "delta_vs_equal": None if S_eq_ref is None or not np.isfinite(tau) else round(S - S_eq_ref, 3),
                     "fold_winrate_pct": round(wr, 0), "beats_equal": None if not np.isfinite(tau) else bool(S > S_eq_ref)})

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_009_b1_supervised_{args.pv}.tsv", sep="\t", index=False)
    print(f"\n寫入 cae_alloc_009_b1_supervised_{args.pv}.tsv")
    print("判讀：若所有 τ<∞ 的 Δ≤0 或 <noise floor(0.10) → equal-weight 不可超越，Path B supervised NoGo。")


if __name__ == "__main__":
    main()
