"""cross_asset_alloc A1 閉環 — walk-forward 下的「實際 gate」：組合 Sharpe vs equal-weight。

cae_006 用 IC 做 walk-forward；本工具用**實際 portfolio gate**（top-k 輪動 Sharpe vs equal-weight）
在 walk-forward 下重評，回答「Path A 的 gate 結論是否為單切割 artifact、是否需重做」。

設計（快取樣本，秒級）：
  - rolling train=W rebalance → valid=V=6（OOS）→ 滑 V。每 fold GBDT(112 特徵) fit → valid 各 rebalance 選 top-k。
  - 把所有 fold 的 valid 區段 daily 報酬**串成一條連續 OOS 序列**（真 walk-forward equity curve），
    model top-k vs equal-weight-all 各一條 → 整體 OOS Sharpe + 逐 fold model 勝 equal 比率。
  - sweep W∈{36,48}（cae_006 證長窗較穩），k∈{1,3,5}。

判讀：model 串接 OOS Sharpe 是否 > equal-weight？逐 fold 勝率 > 50%？皆否 → A1 NoGo 在 WF 下成立、無需重做。

執行：uv run python tools/universal_probe/alloc_a1_wf_gate.py [--pv v3]
輸出：autoresearch/cross_asset_alloc/cae_alloc_007_wf_gate.tsv + console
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

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
XS = ["rank_mom", "rank_absmom", "rank_vol"]
WINDOWS = [36, 48]
KS = [1, 3, 5]
V = 6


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
    print(f"=== A1 walk-forward GATE（{args.pv}）rebalances={len(reb_dates)} V={V} ===")
    print("對照：單切割 gate（cae_001/004）model 最好只追平 equal-weight。\n")

    rows = []
    for W in WINDOWS:
        # 預訓每 fold 一次，快取各 k 的 picks 與 equal picks
        fold_specs = []
        i = W
        while i + V <= len(reb_dates):
            tr_d = reb_dates[i - W:i]; va_d = reb_dates[i:i + V]
            tr = s[s.date.isin(tr_d)]; va = s[s.date.isin(va_d)]
            if len(tr) >= 50 and len(va) >= 10:
                m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                                  min_samples_leaf=40, l2_regularization=1.0, random_state=0)
                m.fit(tr[feats], tr.fwd_radj)
                va = va.assign(score=m.predict(va[feats]))
                fold_specs.append((va_d, va))
            i += V
        lo_all = pd.Timestamp(fold_specs[0][0][0]) + pd.Timedelta(days=1)
        hi_all = pd.Timestamp(fold_specs[-1][0][-1])

        # equal-weight 串接（全 fold valid 區段）
        eq_picks = {}
        for va_d, va in fold_specs:
            for t in sorted(va.date.unique()):
                g = va[va.date == t]
                eq_picks[t] = list(zip(g.sym, g.dir))
        eq_series = portfolio_from_picks(eq_picks, close, ret, is_crypto, lo_all, hi_all)
        S_eq = sharpe(eq_series)

        for k in KS:
            m_picks = {}
            fold_win = []
            for va_d, va in fold_specs:
                fp = {}
                for t in sorted(va.date.unique()):
                    g = va[va.date == t].sort_values("score", ascending=False).head(k)
                    fp[t] = list(zip(g.sym, g.dir))
                    m_picks[t] = fp[t]
                # 逐 fold model vs equal
                flo = pd.Timestamp(va_d[0]) + pd.Timedelta(days=1); fhi = pd.Timestamp(va_d[-1])
                ef = {t: eq_picks[t] for t in fp}
                sm = sharpe(portfolio_from_picks(fp, close, ret, is_crypto, flo, fhi))
                se = sharpe(portfolio_from_picks(ef, close, ret, is_crypto, flo, fhi))
                if not (np.isnan(sm) or np.isnan(se)):
                    fold_win.append(sm > se)
            m_series = portfolio_from_picks(m_picks, close, ret, is_crypto, lo_all, hi_all)
            S_m = sharpe(m_series)
            winrate = float(np.mean(fold_win) * 100) if fold_win else np.nan
            verdict = "PASS" if S_m > S_eq else "FAIL"
            print(f"W={W} k={k} | OOS model Sharpe={S_m:+.3f} vs equal={S_eq:+.3f}  [{verdict}] | "
                  f"逐fold model勝equal={winrate:.0f}% (n={len(fold_win)})")
            rows.append({"window_reb": W, "k": k, "oos_model_sharpe": round(S_m, 3),
                         "oos_equal_sharpe": round(S_eq, 3), "model_beats_equal": S_m > S_eq,
                         "fold_winrate_pct": round(winrate, 0)})
        print()

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_007_wf_gate_{args.pv}.tsv", sep="\t", index=False)
    print(f"寫入 cae_alloc_007_wf_gate_{args.pv}.tsv")


if __name__ == "__main__":
    main()
