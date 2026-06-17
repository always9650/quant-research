"""cross_asset_alloc Stage B1 — FROZEN TEST（加冕）：Path B supervised tilt 在 test split 只評一次。

紀律（_common.md §7.1）：前序 walk-forward(cae_006-011) 滾過全期，2024+ 有被當 OOS fold → τ/窗選擇
有輕微 test 污染。本工具**預先鎖定贏家設定**（不再看 test 調），在 test 期 2024-01+ 做最終一次性 OOS。

預註冊主設定（鎖定）：
  - 學習器 = GBDT(HistGBR, max_depth3/iter200/lr0.05/leaf40/l2=1)；目標 fwd_radj。
  - 配置 = softmax-tilt **τ=1.5**（cae_009 最佳 Sharpe）；長窗 **W=48** rebalance。
  - 主 gate = equal-weight；次要參考 = vol-parity（1/σ_trailing）。
  - 執行 = rolling walk-forward 穿過 test 期，每 fold 只用其前 W 窗訓練（嚴格無未來），V=6，串接 2024+ OOS。
  - 次要敏感度（同表附呈，非主判定）：τ=3.0、W=60。

判定（單次、不可回頭調）：
  - Δ(tilt − equal) > 0 且 > noise floor 0.10 且 fold 勝率 >50% → **GO 加冕**。
  - 否則 → walk-forward 為過擬合，Path B 亦 NoGo。

執行：uv run python tools/universal_probe/alloc_b1_frozen.py [--pv v3]
輸出：autoresearch/cross_asset_alloc/cae_alloc_012_frozen_test.tsv + console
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
from tools.universal_probe.alloc_b1_supervised import softmax_weights, portfolio_from_weights, XS  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "autoresearch" / "cross_asset_alloc"
V = 6
TEST_START = pd.Timestamp("2024-01-01")   # Stage 0 split A test 邊界（凍結）
BPY = 252
PRIMARY = {"W": 48, "tau": 1.5}
SECONDARY = [{"W": 48, "tau": 3.0}, {"W": 60, "tau": 1.5}, {"W": 60, "tau": 3.0}]


def ann_pct(series):
    return float(series.mean() * BPY * 100)


def run(s, feats, close, ret, is_crypto, reb_dates, W, tau, vol_parity=False):
    from sklearn.ensemble import HistGradientBoostingRegressor
    # test fold：valid block 起點 >= TEST_START
    test_reb_idx = [i for i, t in enumerate(reb_dates) if pd.Timestamp(t) >= TEST_START]
    if not test_reb_idx:
        return None
    start = test_reb_idx[0]
    folds = []
    i = start
    while i + V <= len(reb_dates):
        tr_d = reb_dates[i - W:i]; va_d = reb_dates[i:i + V]
        tr = s[s.date.isin(tr_d)]; va = s[s.date.isin(va_d)]
        if len(tr) >= 50 and len(va) >= 10:
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=0)
            m.fit(tr[feats], tr.fwd_radj)
            folds.append((va_d, va.assign(score=m.predict(va[feats]))))
        i += V
    if not folds:
        return None
    lo = pd.Timestamp(folds[0][0][0]) + pd.Timedelta(days=1)
    hi = pd.Timestamp(folds[-1][0][-1])

    def build(weight_fn):
        wd = {}
        for va_d, va in folds:
            for t in sorted(va.date.unique()):
                g = va[va.date == t]
                wd[t] = weight_fn(g)
        return portfolio_from_weights(wd, close, ret, is_crypto, lo, hi)

    def eq_fn(g):
        return list(zip(g.sym, g.dir, np.full(len(g), 1.0 / len(g))))

    def tilt_fn(g):
        sc = g.score.to_numpy()
        z = (sc - sc.mean()) / (sc.std() + 1e-9) if len(sc) > 1 else np.zeros(len(sc))
        return list(zip(g.sym, g.dir, softmax_weights(z, tau)))

    eq_s = build(eq_fn)
    tl_s = build(tilt_fn)
    # 逐 fold 勝率
    win = []
    for va_d, va in folds:
        flo = pd.Timestamp(va_d[0]) + pd.Timedelta(days=1); fhi = pd.Timestamp(va_d[-1])
        ef = {t: eq_fn(va[va.date == t]) for t in sorted(va.date.unique())}
        tf = {t: tilt_fn(va[va.date == t]) for t in sorted(va.date.unique())}
        se = sharpe(portfolio_from_weights(ef, close, ret, is_crypto, flo, fhi))
        sm = sharpe(portfolio_from_weights(tf, close, ret, is_crypto, flo, fhi))
        if not (np.isnan(se) or np.isnan(sm)):
            win.append(sm > se)
    return {
        "n_folds": len(folds), "span": f"{lo.date()}→{hi.date()}",
        "tilt_sharpe": sharpe(tl_s), "equal_sharpe": sharpe(eq_s),
        "delta": sharpe(tl_s) - sharpe(eq_s),
        "tilt_ann": ann_pct(tl_s), "equal_ann": ann_pct(eq_s),
        "fold_winrate": np.mean(win) * 100 if win else np.nan,
    }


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

    print("=" * 78)
    print(f"  FROZEN TEST — Path B supervised tilt（test ≥ {TEST_START.date()}，單次評估）")
    print(f"  預註冊主設定：W={PRIMARY['W']} τ={PRIMARY['tau']}（鎖定，不可回頭調）")
    print("=" * 78)

    rows = []
    r = run(s, feats, close, ret, is_crypto, reb_dates, PRIMARY["W"], PRIMARY["tau"])
    go = r["delta"] > 0.10 and r["fold_winrate"] > 50
    print(f"\n★ PRIMARY  W={PRIMARY['W']} τ={PRIMARY['tau']}  [{r['span']}, {r['n_folds']} folds]")
    print(f"    tilt  Sharpe = {r['tilt_sharpe']:+.3f}  (ann {r['tilt_ann']:+.1f}%)")
    print(f"    equal Sharpe = {r['equal_sharpe']:+.3f}  (ann {r['equal_ann']:+.1f}%)")
    print(f"    Δ = {r['delta']:+.3f}   fold 勝率 = {r['fold_winrate']:.0f}%")
    print(f"    判定：{'★★ GO 加冕 ★★' if go else 'NoGo（walk-forward 過擬合）'} "
          f"(門檻 Δ>0.10 且 勝率>50%)")
    rows.append({"config": "PRIMARY", "W": PRIMARY["W"], "tau": PRIMARY["tau"], **r, "GO": bool(go)})

    print("\n— 次要敏感度（附呈，非主判定）—")
    for cfg in SECONDARY:
        r2 = run(s, feats, close, ret, is_crypto, reb_dates, cfg["W"], cfg["tau"])
        print(f"    W={cfg['W']} τ={cfg['tau']} | tilt={r2['tilt_sharpe']:+.3f} equal={r2['equal_sharpe']:+.3f} "
              f"Δ={r2['delta']:+.3f} 勝率={r2['fold_winrate']:.0f}% ({r2['n_folds']}f)")
        rows.append({"config": "secondary", "W": cfg["W"], "tau": cfg["tau"], **r2, "GO": None})

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"cae_alloc_012_frozen_test_{args.pv}.tsv", sep="\t", index=False)
    print(f"\n寫入 cae_alloc_012_frozen_test_{args.pv}.tsv")


if __name__ == "__main__":
    main()
